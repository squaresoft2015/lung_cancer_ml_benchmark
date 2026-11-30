# Machine Learning Models for Lung Cancer Risk Prediction — Benchmark & SHAP Interpretability

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-orange)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.51.0-orange)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Seed-42-brightgreen)](#reproducibility)

Companion code for the manuscript *"Comparison of Machine Learning Models for Lung Cancer Risk Prediction and SHAP-Based Interpretability Analysis"* (major revision).

The pipeline benchmarks six classifiers (Logistic Regression, Gaussian NB, Bernoulli NB, Random Forest, KNN, XGBoost) under an identical, **leakage-free** protocol, and audits what the models learned with SHAP. All randomness is fixed to **seed 42** (train/test split, cross-validation, bootstrap resampling, SHAP subsampling).

> **Important disclaimer.** The dataset is **synthetic** (50,000 rows; features drawn from preset distributions, the outcome generated from a weighted risk profile). This code supports methodological comparison and a SHAP audit of the trained models only. It is **not clinical evidence** and must not be used for diagnosis or individual risk assessment in real populations.

中文部署说明见 [README.zh-CN.md](README.zh-CN.md)。

## Repository layout

```
lung_cancer_ml_benchmark/
├── README.md
├── README.zh-CN.md            # Chinese deployment guide
├── LICENSE                    # MIT
├── CITATION.cff
├── requirements.txt           # pinned versions, matches manuscript Section 2.7
├── run_all.sh                 # one-command full run
├── data/
│   └── lung_cancer_dataset.csv
└── src/
    ├── pipeline_core.py       # shared config: seed, split, leakage-free preprocessing,
    │                          #   DeLong test, bootstrap CIs, figure/table export
    ├── 01_prepare_data.py     # split FIRST (80:20 stratified) → RF imputation fitted on
    │                          #   training data only → encoding → scaling
    ├── 02_feature_selection.py# LASSO / RFE feature-set comparison
    ├── 03_tune_models.py      # grid search (identical tuning effort across models)
    ├── 04_evaluate_models.py  # 5×5 repeated CV + test-set metrics + bootstrap CIs
    │                          #   + DeLong / McNemar with Holm correction
    ├── 05_threshold_calibration.py  # OOF thresholds, sensitivity-constrained operating
    │                          #   points, class weighting, calibration (Brier)
    ├── 06_shap_analysis.py    # SHAP 20×1,000-subsample rank stability, gain vs SHAP
    └── 07_figures_tables.py   # renders manuscript Figures 2–9 (PNG/EPS/TIFF)
```

Outputs are written to `outputs/{tables,figures,artifacts}/` (gitignored; regenerated on each run).

## Quickstart

```bash
git clone https://github.com/squaresoft2015/lung_cancer_ml_benchmark.git
cd lung_cancer_ml_benchmark

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

bash run_all.sh                    # full pipeline: 01 → 07
```

**Smoke test** (≈1–2 min, verifies the installation end-to-end on a stratified 8% subsample with reduced grids):

```bash
SMOKE=1 bash run_all.sh
```

Runtime for the full run: ~30–60 min on 8 cores, ≥8 GB RAM. Set `DATA_PATH` to point at a different copy of the dataset.

## Method highlights

- **Leakage-free ordering**: the 80:20 stratified split is performed *before* imputation, encoding, and scaling; the imputation model is trained on the training partition with the outcome variable excluded.
- **Fair tuning**: every model gets the same grid-search budget; selected hyperparameters are reported in manuscript Table 4.
- **Statistical rigor**: 95% bootstrap CIs (1,000 resamples) on all test metrics; paired DeLong (AUC) and McNemar (accuracy) tests with Holm correction.
- **Threshold analysis**: OOF-tuned Youden threshold, sensitivity-constrained (≥0.90) operating points, and class-weighted variants.
- **SHAP audit**: 20 × 1,000-subsample rank-stability check and a gain-vs-SHAP comparison (Spearman ρ) rather than narrative claims.

## Mapping to the manuscript

| Output (in `outputs/`) | Manuscript item |
|---|---|
| `figures/fig2_roc_performance` | Figure 2 (ROC curves + metric bars) |
| `figures/fig3_confusion_matrices` | Figure 3 (confusion heatmaps) |
| `figures/fig4_pr_curves` | Figure 4 (precision–recall) |
| `figures/fig5_calibration_curves` | Figure 5 (reliability curves) |
| `figures/fig6_threshold_analysis` | Figure 6 (threshold sweep) |
| `figures/fig7_shap_importance` | Figure 7 (SHAP mean |SHAP|) |
| `figures/fig8_gain_vs_shap` | Figure 8 (gain vs SHAP) |
| `figures/fig9_shap_beeswarm` | Figure 9 (SHAP beeswarm) |
| `tables/table3_revised_performance.csv` | Table 3 (test metrics + 95% CIs) |
| `tables/table4_revised_xgb_confusion.csv` | Table 5 (two operating points) |
| `tables/tableH_shap_rank_stability.csv` | Table 6 (SHAP rank stability) |
| remaining tables | supplementary / in-text numbers |

Each figure is saved in three formats: PNG (300 dpi), EPS (vector), TIFF (600 dpi, LZW) — the EPS/TIFF pair matches the journal submission files.

## Reproducibility

- All stochastic steps are seeded with `SEED = 42` (`src/pipeline_core.py`).
- Package versions are pinned in `requirements.txt` (Python 3.11, scikit-learn 1.9.1, XGBoost 3.2.0, SHAP 0.51.0, NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1).
- The environment variable `SMOKE=1` switches to a reduced configuration for CI-style testing; results are then not comparable to the manuscript.
- Rerunning `run_all.sh` on the bundled dataset reproduces the manuscript numbers up to floating-point round-off.

## License

Released under the [MIT License](LICENSE).
