# -*- coding: utf-8 -*-
"""Step 4 — Repeated cross-validation, test-set evaluation with bootstrap CIs,
and paired significance tests (DeLong + McNemar, Holm-corrected).

Writes table3_revised_performance.csv (= manuscript Table 3),
tableE_delong_mcnemar.csv, and test_predictions.npz.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score, f1_score)
from pipeline_core import (get_xy, make_model, bootstrap_ci, save_table, delong_test,
                           ART_DIR, SEED, CV_FOLDS, CV_REPEATS)

train_sc = pd.read_parquet(ART_DIR / "train_sc.parquet")
test_sc = pd.read_parquet(ART_DIR / "test_sc.parquet")
Xtr, ytr = get_xy(train_sc)
Xte, yte = get_xy(test_sc)
yte_raw = yte

best_params = json.load(open(ART_DIR / "best_params.json"))

# 5x5 repeated stratified CV on the training set + single test-set evaluation
rkf = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED)
cv_rows, test_proba, test_pred = [], {}, {}
for name in best_params:
    m = make_model(name, best_params[name])
    cvres = cross_validate(m, Xtr, ytr, cv=rkf, scoring=["roc_auc", "accuracy"], n_jobs=-1)
    cv_rows.append(dict(model=name,
                        cv_auc_mean=cvres["test_roc_auc"].mean(), cv_auc_sd=cvres["test_roc_auc"].std(),
                        cv_acc_mean=cvres["test_accuracy"].mean(), cv_acc_sd=cvres["test_accuracy"].std()))
    m.fit(Xtr, ytr)                      # final refit on the full training set
    pp = m.predict_proba(Xte)[:, 1]
    pr = m.predict(Xte)
    test_proba[name], test_pred[name] = pp, pr
    ci = bootstrap_ci(yte_raw, pr, pp, seed=SEED)
    cv_rows[-1].update(test_accuracy=accuracy_score(yte_raw, pr), test_auc=roc_auc_score(yte_raw, pp),
                       test_sensitivity=recall_score(yte_raw, pr),
                       test_specificity=recall_score(yte_raw, pr, pos_label=0),
                       test_f1=f1_score(yte_raw, pr),
                       auc_ci_lo=ci["auc"][0], auc_ci_hi=ci["auc"][1],
                       acc_ci_lo=ci["accuracy"][0], acc_ci_hi=ci["accuracy"][1],
                       sens_ci_lo=ci["sensitivity"][0], sens_ci_hi=ci["sensitivity"][1],
                       spec_ci_lo=ci["specificity"][0], spec_ci_hi=ci["specificity"][1],
                       f1_ci_lo=ci["f1"][0], f1_ci_hi=ci["f1"][1])
    print(f"{name:22s} CV AUC {cv_rows[-1]['cv_auc_mean']:.4f}±{cv_rows[-1]['cv_auc_sd']:.4f} "
          f"| test AUC {cv_rows[-1]['test_auc']:.4f} [{ci['auc'][0]:.4f},{ci['auc'][1]:.4f}]")

table3 = pd.DataFrame(cv_rows)
save_table(table3.round(4), "table3_revised_performance.csv")
np.savez(ART_DIR / "test_predictions.npz", y_true=yte_raw,
         **{f"proba_{k}": v for k, v in test_proba.items()},
         **{f"pred_{k}": v for k, v in test_pred.items()})

# paired DeLong + McNemar tests, XGBoost vs each other model, Holm-corrected
rows = []
for name in test_proba:
    if name == "XGBoost":
        continue
    a1, a2, diff, stat, pval = delong_test(yte_raw, test_proba["XGBoost"], test_proba[name])
    b_ = int(((test_pred["XGBoost"] == yte_raw) & (test_pred[name] != yte_raw)).sum())
    c_ = int(((test_pred["XGBoost"] != yte_raw) & (test_pred[name] == yte_raw)).sum())
    mcnemar_p = binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ > 0 else 1.0
    rows.append(dict(model=name, xgb_auc=a1, other_auc=a2, auc_diff=diff,
                     delong_chi2=stat, delong_p=pval,
                     mcnemar_b=b_, mcnemar_c=c_, mcnemar_p=mcnemar_p))
delong_tbl = pd.DataFrame(rows)
pv = delong_tbl["delong_p"].values
order = np.argsort(pv)
holm = np.empty_like(pv)
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, (len(pv) - rank) * pv[idx])
    holm[idx] = min(running, 1.0)
delong_tbl["delong_p_holm"] = holm
save_table(delong_tbl.round(6), "tableE_delong_mcnemar.csv")
print(delong_tbl.round(6).to_string(index=False))
