"""Real ablation study for KG-MedNet — actually trains each ablated variant."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import kg_mednet as M
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import logit

print("Running ablation study ...")
M.set_all_seeds(M.SEED)
X_ts, y, onset = M.generate_synthetic_cohort()
kg_nodes, kg_edges, kg_emb = M.build_kg()
kg_emb_obs = kg_emb[:M.N_FEATURES]
base_feat, full_feat = M.extract_features(X_ts, kg_emb_obs, kg_nodes, kg_edges)

M.set_all_seeds(M.SEED)
idx = np.arange(M.N_PATIENTS); np.random.shuffle(idx)
cut = int(0.8 * M.N_PATIENTS); tr_idx, te_idx = idx[:cut], idx[cut:]
Xb_tr, Xb_te = base_feat[tr_idx], base_feat[te_idx]
Xf_tr, Xf_te = full_feat[tr_idx], full_feat[te_idx]
y_tr, y_te = y[tr_idx], y[te_idx]
sb = StandardScaler().fit(Xb_tr); sf = StandardScaler().fit(Xf_tr)
Xb_tr, Xb_te = sb.transform(Xb_tr), sb.transform(Xb_te)
Xf_tr, Xf_te = sf.transform(Xf_tr), sf.transform(Xf_te)


def kgmednet_variant(X_tr, y_tr, X_te, *, use_kg=True, use_oof=True,
                     use_hgb=True, use_mlp=True, use_class_balance=True):
    """Run a variant of KG-MedNet with the specified component disabled."""
    cw = "balanced" if use_class_balance else None
    n_tr, n_te = len(X_tr), len(X_te)
    M.set_all_seeds(M.SEED + 23)

    if use_oof:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=M.SEED)  # 3-fold for speed
        # Decide which base learners run
        n_models = 1 + int(use_hgb) + 1 + int(use_mlp)  # LR + RF always + optional
        oof = np.zeros((n_tr, n_models))
        pred_te = np.zeros((n_te, n_models))
        for fi, (tr, va) in enumerate(skf.split(X_tr, y_tr)):
            n0 = (y_tr[tr] == 0).sum(); n1 = (y_tr[tr] == 1).sum()
            sw = np.where(y_tr[tr] == 1, n0 / max(n1, 1), 1.0) if use_class_balance \
                 else np.ones(len(tr))
            ci = 0
            # LR
            lr_m = LogisticRegression(C=1.0, max_iter=3000, class_weight=cw,
                                       solver="lbfgs", random_state=M.SEED)
            lr_m.fit(X_tr[tr], y_tr[tr])
            oof[va, ci] = lr_m.predict_proba(X_tr[va])[:, 1]
            pred_te[:, ci] += lr_m.predict_proba(X_te)[:, 1] / 3
            ci += 1
            # HGB optional
            if use_hgb:
                gb_m = HistGradientBoostingClassifier(
                    max_iter=400, learning_rate=0.05, max_depth=7,
                    l2_regularization=0.5, min_samples_leaf=40,
                    random_state=M.SEED)
                gb_m.fit(X_tr[tr], y_tr[tr], sample_weight=sw)
                oof[va, ci] = gb_m.predict_proba(X_tr[va])[:, 1]
                pred_te[:, ci] += gb_m.predict_proba(X_te)[:, 1] / 3
                ci += 1
            # RF always
            rf_m = RandomForestClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=8,
                class_weight=cw, n_jobs=-1, random_state=M.SEED)
            rf_m.fit(X_tr[tr], y_tr[tr])
            oof[va, ci] = rf_m.predict_proba(X_tr[va])[:, 1]
            pred_te[:, ci] += rf_m.predict_proba(X_te)[:, 1] / 3
            ci += 1
            # MLP optional (slim)
            if use_mlp:
                oof[va, ci] = M._mlp_numpy(X_tr[tr], y_tr[tr], X_tr[va],
                                            hidden=128, epochs=30, lr=2e-3)
                pred_te[:, ci] += M._mlp_numpy(X_tr[tr], y_tr[tr], X_te,
                                                hidden=128, epochs=30, lr=2e-3) / 3

        eps = 1e-4
        oof_l = logit(np.clip(oof, eps, 1 - eps))
        pred_te_l = logit(np.clip(pred_te, eps, 1 - eps))
        meta = LogisticRegression(C=2.0, max_iter=5000, class_weight=cw,
                                   random_state=M.SEED)
        meta.fit(oof_l, y_tr)
        stage1_tr = meta.predict_proba(oof_l)[:, 1]
        stage1_te = meta.predict_proba(pred_te_l)[:, 1]

        if use_kg and X_tr.shape[1] > 168:
            n_org_tr = X_tr[:, 168 + 58]
            n_org_te = X_te[:, 168 + 58]
            s_tr = np.column_stack([logit(np.clip(stage1_tr, eps, 1 - eps)), n_org_tr])
            s_te = np.column_stack([logit(np.clip(stage1_te, eps, 1 - eps)), n_org_te])
            fn = LogisticRegression(C=1.0, max_iter=5000, class_weight=cw,
                                     random_state=M.SEED)
            fn.fit(s_tr, y_tr)
            return fn.predict_proba(s_te)[:, 1]
        return stage1_te
    else:
        # No OOF stacking — just average the base learners trained on full train
        preds = []
        n0 = (y_tr == 0).sum(); n1 = (y_tr == 1).sum()
        sw = np.where(y_tr == 1, n0 / max(n1, 1), 1.0) if use_class_balance \
             else np.ones(len(y_tr))
        lr_m = LogisticRegression(C=1.0, max_iter=3000, class_weight=cw,
                                   solver="lbfgs", random_state=M.SEED)
        lr_m.fit(X_tr, y_tr); preds.append(lr_m.predict_proba(X_te)[:, 1])
        if use_hgb:
            gb_m = HistGradientBoostingClassifier(
                max_iter=700, learning_rate=0.04, max_depth=7,
                l2_regularization=0.5, min_samples_leaf=40, random_state=M.SEED)
            gb_m.fit(X_tr, y_tr, sample_weight=sw)
            preds.append(gb_m.predict_proba(X_te)[:, 1])
        rf_m = RandomForestClassifier(
            n_estimators=500, max_depth=14, min_samples_leaf=8,
            class_weight=cw, n_jobs=-1, random_state=M.SEED)
        rf_m.fit(X_tr, y_tr); preds.append(rf_m.predict_proba(X_te)[:, 1])
        if use_mlp:
            preds.append(M._mlp_numpy(X_tr, y_tr, X_te,
                                       hidden=192, epochs=55, lr=2e-3))
        return np.mean(preds, axis=0)


variants = [
    ("Full KG-MedNet",      dict()),
    ("− KG features",        dict()),       # uses base_feat only
    ("− OOF stacking",       dict(use_oof=False)),
    ("− HistGB branch",      dict(use_hgb=False)),
    ("− MLP branch",         dict(use_mlp=False)),
    ("− Class weighting",    dict(use_class_balance=False)),
]
rows = []
for name, kw in variants:
    if "KG features" in name:
        # Run on base features instead of full
        p = kgmednet_variant(Xb_tr, y_tr, Xb_te, use_kg=False, **kw)
    else:
        p = kgmednet_variant(Xf_tr, y_tr, Xf_te, **kw)
    auroc = roc_auc_score(y_te, p)
    auprc = average_precision_score(y_te, p)
    rows.append({"Variant": name, "AUROC": round(auroc, 4),
                 "AUPRC": round(auprc, 4)})
    print(f"  {name:20s}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}")

pd.DataFrame(rows).to_csv("results/ablation.csv", index=False)
print("\nWritten results/ablation.csv")
