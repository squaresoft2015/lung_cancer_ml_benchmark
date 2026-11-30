# -*- coding: utf-8 -*-
"""Step 7 — Render all manuscript figures (Figures 2-9) from saved artifacts.

Reads the .npz/.parquet/.json/.pkl artifacts written by steps 1-6 and renders
each figure exactly as in the manuscript, saving three formats per figure:
PNG (300 dpi, preview), EPS (vector), TIFF (600 dpi, LZW — journal submission).

Figure numbering follows the revised manuscript:
  Figure 2 ROC + accuracy/AUC bars        (artifacts from step 4)
  Figure 3 confusion matrices             (step 4)
  Figure 4 precision-recall curves        (step 5)
  Figure 5 calibration curves             (step 5)
  Figure 6 threshold analysis             (step 5)
  Figure 7 SHAP importance bar            (step 6)
  Figure 8 gain vs SHAP                   (step 6)
  Figure 9 SHAP beeswarm                  (step 6)
"""
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import roc_curve, confusion_matrix, recall_score, accuracy_score
from scipy.stats import spearmanr
from pipeline_core import (get_xy, savefig, ALL_FEATS, ART_DIR, FIG_DIR, SEED,
                           SHAP_SUBSAMPLE, N_BOOT)

test_sc = pd.read_parquet(ART_DIR / "test_sc.parquet")
z = np.load(ART_DIR / "test_predictions.npz")
yte_raw = z["y_true"]
models = ["Logistic Regression", "Gaussian NB", "Bernoulli NB",
          "Random Forest", "KNN", "XGBoost"]
test_proba = {m: z[f"proba_{m}"] for m in models}
test_pred = {m: z[f"pred_{m}"] for m in models}

# bootstrap CIs (seeded; reproduces manuscript Table 3 to reported precision)
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(SEED)
idx_all = np.arange(len(yte_raw))
ci = {}
for m in models:
    p, pr = test_pred[m], test_proba[m]
    b_a, b_u = [], []
    for _ in range(N_BOOT):
        i = rng.choice(idx_all, len(yte_raw), replace=True)
        b_a.append(accuracy_score(yte_raw[i], p[i]))
        b_u.append(roc_auc_score(yte_raw[i], pr[i]))
    ci[m] = (np.percentile(b_a, 2.5), np.percentile(b_a, 97.5),
             np.percentile(b_u, 2.5), np.percentile(b_u, 97.5))
table3 = pd.read_csv(FIG_DIR.parent / "tables" / "table3_revised_performance.csv")
table3["acc_ci_lo"] = [ci[m][0] for m in table3["model"]]
table3["acc_ci_hi"] = [ci[m][1] for m in table3["model"]]
table3["auc_ci_lo"] = [ci[m][2] for m in table3["model"]]
table3["auc_ci_hi"] = [ci[m][3] for m in table3["model"]]

prz = np.load(ART_DIR / "pr_curves.npz", allow_pickle=True)
pr_curves = {m: (prz[f"{m.replace(' ', '_')}_p"], prz[f"{m.replace(' ', '_')}_r"]) for m in models}
calz = np.load(ART_DIR / "cal_curves.npz", allow_pickle=True)
cal_curves = {m: (calz[f"{m.replace(' ', '_')}_p"], calz[f"{m.replace(' ', '_')}_f"]) for m in models}
cal_curves["XGBoost (calibrated)"] = (calz["XGBoost_(calibrated)_p"], calz["XGBoost_(calibrated)_f"])

thr_y = json.load(open(ART_DIR / "thresholds.json"))["XGBoost"]["youden"]
shz = np.load(ART_DIR / "shap_data.npz", allow_pickle=True)
imp_cmp = pd.read_csv(FIG_DIR.parent / "tables" / "tableH_importance_comparison.csv")
rho = spearmanr(imp_cmp["rank_gain"], imp_cmp["rank_shap"]).statistic
imb = pd.read_csv(FIG_DIR.parent / "tables" / "tableF_imbalance_thresholds.csv")
default_pr_auc = imb[imb.setting == "default thr 0.5"].set_index("model")["pr_auc"]

colors = dict(zip(models, ["#0279EE", "#75A025", "#E9ED4C", "#FF9400", "#8A8378", "#000000"]))

# ---- Figure 2: ROC + accuracy/AUC bars ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
for name in test_proba:
    fpr, tpr, _ = roc_curve(yte_raw, test_proba[name])
    t3m = table3.set_index("model")
    a, lo = t3m.loc[name, "test_auc"], t3m.loc[name, "auc_ci_lo"]
    ax.plot(fpr, tpr, color=colors[name], lw=1.6,
            label=f"{name} (AUC {a:.3f} [{lo:.3f},{t3m.loc[name, 'auc_ci_hi']:.3f}])")
ax.plot([0, 1], [0, 1], "--", color="#BBBBBB", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves, tuned models (test set, n = 10,000)", fontsize=10)
ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
x = np.arange(6)
ax.bar(x - 0.2, table3["test_accuracy"], 0.4, label="Accuracy", color="#0279EE")
ax.bar(x + 0.2, table3["test_auc"], 0.4, label="AUC", color="#FF9400")
ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n") for n in table3["model"]], fontsize=8)
ax.set_ylim(0.6, 0.85); ax.set_ylabel("Score")
ax.axhline(0.6873, ls=":", color="#8A8378", lw=1)
ax.text(5.4, 0.690, "majority baseline 0.687", fontsize=7, color="#8A8378", ha="right")
ax.legend(fontsize=8); ax.set_title("Accuracy and AUC with 95% bootstrap CIs", fontsize=10)
for xi, (lo, hi) in enumerate(zip(table3["acc_ci_lo"], table3["acc_ci_hi"])):
    ax.errorbar(xi - 0.2, table3["test_accuracy"][xi],
                yerr=[[table3["test_accuracy"][xi] - lo], [hi - table3["test_accuracy"][xi]]],
                color="black", capsize=2, lw=1)
    lo, hi = table3["auc_ci_lo"][xi], table3["auc_ci_hi"][xi]
    ax.errorbar(xi + 0.2, table3["test_auc"][xi],
                yerr=[[table3["test_auc"][xi] - lo], [hi - table3["test_auc"][xi]]],
                color="black", capsize=2, lw=1)
fig.tight_layout(); savefig(fig, "fig2_roc_performance.png")

# ---- Figure 3: confusion matrices ----
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
for ax, name in zip(axes.ravel(), test_proba.keys()):
    cm = confusion_matrix(yte_raw, test_pred[name])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    sens = cm[1, 1] / (cm[1, 1] + cm[1, 0]); spec = cm[0, 0] / (cm[0, 0] + cm[0, 1])
    ax.set_title(f"{name}\nsens {sens:.3f} / spec {spec:.3f}", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.suptitle("Confusion matrices on the held-out test set (threshold 0.5; 0 = low risk, 1 = high risk)", fontsize=10)
fig.tight_layout(); savefig(fig, "fig3_confusion_matrices.png")

# ---- Figure 4: PR curves ----
fig, ax = plt.subplots(figsize=(5.6, 4.4))
for name in test_proba:
    prc, rec = pr_curves[name]
    ax.plot(rec, prc, color=colors[name], lw=1.6,
            label=f"{name} (PR-AUC {default_pr_auc[name]:.3f})")
ax.axhline(0.6873, ls=":", color="#8A8378", lw=1)
ax.text(0.98, 0.695, "positive rate 0.687", fontsize=7, color="#8A8378", ha="right")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision–recall curves, tuned models (test set)", fontsize=10)
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); savefig(fig, "fig4_pr_curves.png")

# ---- Figure 5: calibration curves ----
fig, ax = plt.subplots(figsize=(5.6, 4.6))
for name in cal_curves:
    meanp, frac = cal_curves[name]
    ax.plot(meanp, frac, marker="o", ms=3, lw=1.3,
            ls="--" if "calibrated" in name else "-", label=name)
ax.plot([0, 1], [0, 1], ls=":", color="#BBBBBB", lw=1)
ax.set_xlabel("Mean predicted probability (quantile bins)")
ax.set_ylabel("Observed high-risk fraction")
ax.set_title("Calibration curves (Brier scores in Table G)", fontsize=10)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); savefig(fig, "fig5_calibration_curves.png")

# ---- Figure 6: threshold analysis ----
ths = np.linspace(0.05, 0.95, 181)
sens_l, spec_l, acc_l = [], [], []
for t in ths:
    pred = (test_proba["XGBoost"] >= t).astype(int)
    sens_l.append(recall_score(yte_raw, pred))
    spec_l.append(recall_score(yte_raw, pred, pos_label=0))
    acc_l.append(accuracy_score(yte_raw, pred))
fig, ax = plt.subplots(figsize=(6.2, 4.4))
ax.plot(ths, sens_l, color="#0279EE", lw=1.8, label="Sensitivity")
ax.plot(ths, spec_l, color="#FF9400", lw=1.8, label="Specificity")
ax.plot(ths, acc_l, color="#75A025", lw=1.4, ls="--", label="Accuracy")
ax.axvline(0.5, color="#BBBBBB", lw=1, ls=":")
ax.axvline(thr_y, color="#000000", lw=1, ls=":")
ax.text(0.5, 1.01, "default 0.5", fontsize=7, ha="center", transform=ax.get_xaxis_transform())
ax.text(thr_y, 1.01, f"Youden {thr_y:.2f}", fontsize=7, ha="center", transform=ax.get_xaxis_transform())
ax.set_xlabel("Classification threshold"); ax.set_ylabel("Metric value")
ax.set_title("XGBoost sensitivity/specificity vs threshold (test set)", fontsize=10)
ax.legend(fontsize=8, loc="center right")
fig.tight_layout(); savefig(fig, "fig6_threshold_analysis.png")

# ---- Figures 7 & 9: SHAP values (recomputed from the saved model + subsample) ----
xgb_final = pickle.load(open(ART_DIR / "xgb_final.pkl", "rb"))
Xsub = test_sc[ALL_FEATS].values[shz["sub_idx"]]
expl = shap.TreeExplainer(xgb_final)
sv_sub = expl.shap_values(Xsub, check_additivity=False)

mabs = np.abs(sv_sub).mean(axis=0)
ord_idx = np.argsort(mabs)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.barh([ALL_FEATS[i] for i in ord_idx], mabs[ord_idx] / mabs.sum(), color="#0279EE")
ax.invert_yaxis()
ax.set_xlabel("Mean |SHAP value| (normalized)"); ax.set_ylabel("Feature")
ax.set_title("SHAP feature importance, XGBoost (1,000-case test subsample)", fontsize=10)
fig.tight_layout(); savefig(fig, "fig7_shap_importance.png")

# ---- Figure 8: gain vs SHAP ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
order = imp_cmp.sort_values("rank_shap")["feature"].values
for ax, col, title in [(axes[0], "gain_importance", "XGBoost built-in (gain, normalized)"),
                       (axes[1], "shap_mean_abs", "SHAP mean(|value|), normalized")]:
    vals = imp_cmp.set_index("feature").loc[order, col]
    ax.barh(order, vals, color="#0279EE")
    ax.invert_yaxis(); ax.set_title(title, fontsize=9); ax.set_xlabel("Normalized importance")
axes[0].set_ylabel("Feature")
fig.suptitle(f"Feature importance: built-in vs SHAP (Spearman rho = {rho:.2f})", fontsize=10)
fig.tight_layout(); savefig(fig, "fig8_gain_vs_shap.png")

# ---- Figure 9: beeswarm ----
plt.figure()
shap.summary_plot(sv_sub, Xsub, feature_names=ALL_FEATS, show=False)
plt.title("SHAP summary, XGBoost (test subsample, n = 1,000)", fontsize=10)
savefig(plt.gcf(), "fig9_shap_beeswarm.png")
