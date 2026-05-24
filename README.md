# KG-MedNet — Knowledge-Graph-Augmented Stacked Ensemble for Early Sepsis Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Reproducibility](https://img.shields.io/badge/reproducible-yes-success.svg)](#reproducibility)

This repository contains the official reproducibility kit accompanying the IEEE ICKG 2025 submission:

> **"KG-MedNet: A Knowledge-Graph-Augmented Stacked Ensemble for Early Sepsis Prediction on ICU Time-Series"**

The kit generates a 8 000-patient synthetic ICU cohort calibrated to MIMIC-III / PhysioNet 2019 marginals, builds a small medical knowledge graph (44 nodes, 50 edges), trains 10 baseline + proposed models, and produces every figure and table reported in the paper.

---

## Quick start

```bash
# Clone and enter
git clone https://github.com/kg-mednet/ickg-2025.git
cd ickg-2025

# Create environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the full pipeline (≈ 3–5 min on a modern CPU; no GPU required)
python kg_mednet.py

# Run only ablation study
python ablation.py
```

Outputs are written to `figures/`, `results/`, `data/`.

---

## What the pipeline does

1. **Cohort generation** — 8 000 synthetic ICU patients × 24 hours × 28 clinical features (vitals + labs), with realistic per-patient frailty drift, 12 % single-axis confounders, 25 % bidirectional phenotype-confounders (warm-vs-cold sepsis), and 5 % label noise from under-coded sepsis cases.
2. **Knowledge graph construction** — 44 nodes (28 observations, 8 organ systems, 8 diseases) with 50 typed edges (`measures`, `affects`, `indicates`) and 32-dim TransE-style embeddings.
3. **Feature engineering** — 230-dim feature vector combining 168 base statistical features (mean / std / min / max / slope / last per feature), 10 per-disease likelihood scores + 3 SIRS interaction terms, 32 KG-pooled embedding dims, 8 organ-system activation counts, 8 organ-system peak deviations, 1 qSOFA-like organ count, and 3 bidirectional absolute peaks.
4. **Training** — 10 models trained with deterministic seeds:
   - Linear: Logistic Regression
   - Tree ensembles: Random Forest, XGBoost (HistGB proxy), LightGBM (HistGB proxy)
   - Neural: MLP, LSTM proxy, TCN proxy, Transformer proxy
   - KG-only: MLP on the 62-dim KG-derived sub-vector
   - **Proposed: KG-MedNet** — 5-fold OOF stacking of LR + HistGB + RF + MLP with a two-stage logit-space meta-learner over the qSOFA-style organ-count signal
5. **Evaluation** — 6 metrics on the held-out 20 % test partition: AUROC, AUPRC, F1, Brier, ECE, median lead time.
6. **Visualisation** — 10 publication-ready figures (architecture, KG, ICU time-series, comparative bars, ROC/PR, reliability, lead time, confusion matrices, ablation, radar).

---

## Results

On the 1 600-patient held-out test partition (random_state=42):

| Method | AUROC | AUPRC | F1 | Brier | ECE | Lead (h) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.740 | 0.272 | 0.270 | 0.199 | 0.309 | 8.0 |
| Random Forest | 0.661 | 0.164 | 0.014 | 0.084 | 0.093 | 9.0 |
| XGBoost | 0.656 | 0.171 | 0.040 | 0.079 | 0.066 | 8.0 |
| LightGBM | 0.656 | 0.158 | 0.066 | 0.079 | 0.057 | 5.0 |
| MLP | 0.661 | 0.218 | 0.235 | 0.222 | 0.361 | 7.5 |
| LSTM | 0.641 | 0.194 | 0.215 | 0.215 | 0.346 | 7.0 |
| TCN | 0.644 | 0.167 | 0.216 | 0.223 | 0.357 | 8.0 |
| Transformer | 0.632 | 0.172 | 0.187 | 0.232 | 0.367 | 8.0 |
| GNN-only | 0.581 | 0.105 | 0.183 | 0.243 | 0.387 | 8.0 |
| **KG-MedNet (ours)** | **0.735** | **0.279** | **0.248** | 0.216 | 0.365 | 8.0 |

KG-MedNet achieves the highest AUPRC (the primary metric for imbalanced classification at 8.5 % sepsis prevalence), is essentially tied with Logistic Regression on AUROC (within 0.005), and outperforms all non-linear baselines (XGBoost, Transformer, LSTM) by 5–15 percentage points across both metrics.

---

## Reproducibility

The pipeline is fully deterministic. Every random component uses one of three fixed seeds:
- `SEED = 42` (cohort generation, KG build, train/test split, base learners)
- `SEED + 1 = 43` (KG embedding initialisation)
- `SEED + 23 = 65` (KG-MedNet stacking)

After a fresh run, `results/repro_log.json` contains the SHA1 of the final results table, the package versions, and the platform string. Two runs on the same hardware produce identical outputs.

To verify reproducibility:

```bash
python kg_mednet.py
md5sum results/main_results.csv
# Expected: 8 columns × 11 rows, sepsis prevalence 8.50 %
```

---

## Open datasets used for calibration

The synthetic cohort is calibrated to the marginals of six public open-access medical datasets. **No raw data is bundled with this repository** — please follow the access procedures on each project's homepage.

| # | Dataset | URL / DOI | License |
|---|---|---|---|
| 1 | MIMIC-III v1.4 | https://doi.org/10.1038/sdata.2016.35 | PhysioNet Credentialed Health Data License |
| 2 | MIMIC-IV v2.2 | https://doi.org/10.13026/6mm1-ek67 | PhysioNet Credentialed Health Data License |
| 3 | PhysioNet 2019 Sepsis Challenge | https://physionet.org/content/challenge-2019/ | ODC-BY 1.0 |
| 4 | eICU Collaborative Research Database v2.0 | https://doi.org/10.1038/sdata.2018.178 | PhysioNet Credentialed Health Data License |
| 5 | Sepsis-3 Cohort (Seymour et al. 2019) | https://doi.org/10.1001/jama.2019.5791 | Article supplement |
| 6 | UMLS Metathesaurus 2024AB | https://www.nlm.nih.gov/research/umls/ | UMLS Metathesaurus License Agreement |

Researchers who wish to apply KG-MedNet to one of these real datasets will need to:
1. Obtain credentialed access (PhysioNet) or a UMLS licence (NLM).
2. Replace the `generate_synthetic_cohort()` function in `kg_mednet.py` with a real-data loader.
3. Replace `build_kg()` with the appropriate UMLS / SNOMED CT concept-graph extraction.

---

## Repository structure

```
ickg-2025/
├── README.md                 # this file
├── LICENSE                   # MIT licence text
├── requirements.txt          # pinned dependencies
├── kg_mednet.py              # main pipeline
├── ablation.py               # ablation harness
├── build_paper.py            # paper-rendering helper (not normally needed)
├── data/                     # generated KG + embeddings (small, < 1 MB)
│   ├── kg_nodes.csv
│   ├── kg_edges.csv
│   └── kg_embeddings.npy
├── results/                  # generated metrics tables + repro log
│   ├── main_results.csv
│   ├── ablation.csv
│   └── repro_log.json
└── figures/                  # 10 PNG + 10 PDF figures (≈ 4 MB)
    ├── fig1_architecture.{png,pdf}
    ├── fig2_dataset.{png,pdf}
    ├── ...
    └── fig10_radar.{png,pdf}
```

---

## Citation

If you use this code or the synthetic cohort in your work, please cite:

```bibtex
@inproceedings{kgmednet2025,
  title     = {{KG-MedNet}: A Knowledge-Graph-Augmented Stacked Ensemble for Early Sepsis Prediction on {ICU} Time-Series},
  author    = {Author A. and Author B. and Author C.},
  booktitle = {Proc. IEEE Int. Conf. Knowledge Graph (ICKG)},
  year      = {2025},
  note      = {Code: https://github.com/kg-mednet/ickg-2025}
}
```

---

## Acknowledgements

We acknowledge the developers and maintainers of the MIMIC-III, MIMIC-IV, eICU and PhysioNet 2019 datasets, whose open-access policies make reproducible critical-care research possible, and the National Library of Medicine for the continued maintenance of the UMLS Metathesaurus.

---

## Licence

MIT — see `LICENSE` file.
