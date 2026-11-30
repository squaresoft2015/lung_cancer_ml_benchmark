# -*- coding: utf-8 -*-
"""Step 5 — Class imbalance: out-of-fold threshold tuning, sensitivity-constrained
operating points, class weighting, and probability calibration (Brier).

Writes tableF_imbalance_thresholds.csv, tableF_class_weighted.csv,
tableG_brier.csv, table4_revised_xgb_confusion.csv (manuscript Table 5),
plus pr_curves.npz and cal_curves.npz.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_curve, average_precision_score, roc_curve,
                             brier_score_loss, recall_score, accuracy_score,
                             precision_score, f1_score)
from sklearn.model_selection import cross_val_predict
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from pipeline_core import (get_xy, make_model, save_table, ART_DIR, SEED, CV_FOLDS)

train_sc = pd.read_parquet(ART_DIR / "train_sc.parquet")
test_sc = pd.read_parquet(ART_DIR / "test_sc.parquet")
Xtr, ytr = get_xy(train_sc)
Xte, yte_raw = get_xy(test_sc)

best_params = json.load(open(ART_DIR / "best_params.json"))
z = np.load(ART_DIR / "test_predictions.npz")
models = list(best_params.keys())
test_proba = {m: z[f"proba_{m}"] for m in models}


def metrics_at(y, pr, thr=0.5):
    pred = (pr >= thr).astype(int)
    return dict(threshold=thr,
                accuracy=accuracy_score(y, pred), sensitivity=recall_score(y, pred),
                specificity=recall_score(y, pred, pos_label=0),
                precision=precision_score(y, pred), f1=f1_score(y, pred),
                pr_auc=average_precision_score(y, pr))


# PR curves + default-threshold metrics
rows, pr_curves = [], {}
for name in test_proba:
    pr = test_proba[name]
    prc, rec, _ = precision_recall_curve(yte_raw, pr)
    pr_curves[name] = (prc, rec)
    rows.append(dict(model=name, setting="default thr 0.5", **metrics_at(yte_raw, pr)))

# threshold selection on OUT-OF-FOLD training predictions (test set untouched)
oof_thr = {}
for name in test_proba:
    m = make_model(name, best_params[name])
    oof = cross_val_predict(m, Xtr, ytr, cv=CV_FOLDS, method="predict_proba", n_jobs=-1)[:, 1]
    fpr_t, tpr_t, thr_t = roc_curve(ytr, oof)
    youden_t = thr_t[np.argmax(tpr_t - fpr_t)]                 # max Youden J
    ok = tpr_t >= 0.90                                         # sens>=0.90, max spec
    t90 = thr_t[ok][np.argmin(fpr_t[ok])] if ok.any() else 0.5
    oof_thr[name] = {"youden": float(youden_t), "sens90": float(t90)}
    pr = test_proba[name]
    rows.append(dict(model=name, setting="Youden thr (OOF-tuned)",
                     **metrics_at(yte_raw, pr, oof_thr[name]["youden"])))
    rows.append(dict(model=name, setting="sens>=0.90 max spec (OOF-tuned)",
                     **metrics_at(yte_raw, pr, oof_thr[name]["sens90"])))

json.dump(oof_thr, open(ART_DIR / "thresholds.json", "w"), indent=1)
imb_tbl = pd.DataFrame(rows)
save_table(imb_tbl.round(4), "tableF_imbalance_thresholds.csv")
print(imb_tbl.round(3).to_string(index=False))

# class-weighted retraining for weight-capable models
w_rows = []
for name, w in [("Logistic Regression", {"class_weight": "balanced"}),
                ("Random Forest", {"class_weight": "balanced"}),
                ("XGBoost", {"scale_pos_weight": 15636 / 34364})]:
    params_w = dict(best_params[name]); params_w.pop("scale_pos_weight", None)
    mw = make_model(name, {**params_w, **w})
    mw.fit(Xtr, ytr)
    prw = mw.predict_proba(Xte)[:, 1]
    prcw, recw, _ = precision_recall_curve(yte_raw, prw)
    pr_curves[name + " (weighted)"] = (prcw, recw)
    w_rows.append(dict(model=name, setting="class-weighted", **metrics_at(yte_raw, prw)))
save_table(pd.DataFrame(w_rows).round(4), "tableF_class_weighted.csv")
print(pd.DataFrame(w_rows).round(3).to_string(index=False))

np.savez(ART_DIR / "pr_curves.npz",
         **{k.replace(" ", "_") + "_p": v[0] for k, v in pr_curves.items()},
         **{k.replace(" ", "_") + "_r": v[1] for k, v in pr_curves.items()})

# probability calibration: Brier scores + reliability curves + calibrated XGBoost
rows, cal_curves = [], {}
for name in test_proba:
    pr = test_proba[name]
    frac, meanp = calibration_curve(yte_raw, pr, n_bins=10, strategy="quantile")
    cal_curves[name] = (meanp, frac)
    rows.append(dict(model=name, brier=brier_score_loss(yte_raw, pr)))

cal_xgb = CalibratedClassifierCV(make_model("XGBoost", best_params["XGBoost"]),
                                 method="sigmoid", cv=CV_FOLDS)
cal_xgb.fit(Xtr, ytr)
pr_cal = cal_xgb.predict_proba(Xte)[:, 1]
frac, meanp = calibration_curve(yte_raw, pr_cal, n_bins=10, strategy="quantile")
cal_curves["XGBoost (calibrated)"] = (meanp, frac)
rows.append(dict(model="XGBoost (calibrated)", brier=brier_score_loss(yte_raw, pr_cal)))
save_table(pd.DataFrame(rows).round(5), "tableG_brier.csv")
print(pd.DataFrame(rows).round(5).to_string(index=False))

# XGBoost confusion matrix at the two operating points (manuscript Table 5)
thr_y = oof_thr["XGBoost"]["youden"]
cm_rows = []
for label, thr in [("default 0.5", 0.5), (f"Youden (OOF) {thr_y:.3f}", thr_y)]:
    pred = (test_proba["XGBoost"] >= thr).astype(int)
    tn = int(((pred == 0) & (yte_raw == 0)).sum()); fp = int(((pred == 1) & (yte_raw == 0)).sum())
    fn = int(((pred == 0) & (yte_raw == 1)).sum()); tp = int(((pred == 1) & (yte_raw == 1)).sum())
    cm_rows.append(dict(threshold=label, TN=tn, FP=fp, FN=fn, TP=tp,
                        sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                        accuracy=(tp + tn) / (tp + tn + fp + fn), precision=tp / (tp + fp)))
table4 = pd.DataFrame(cm_rows)
save_table(table4.round(4), "table4_revised_xgb_confusion.csv")
print(table4.round(4).to_string(index=False))

np.savez(ART_DIR / "cal_curves.npz",
         **{k.replace(" ", "_") + "_p": v[0] for k, v in cal_curves.items()},
         **{k.replace(" ", "_") + "_f": v[1] for k, v in cal_curves.items()},
         xgb_cal_proba=pr_cal)
