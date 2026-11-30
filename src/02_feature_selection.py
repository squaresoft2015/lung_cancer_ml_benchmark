# -*- coding: utf-8 -*-
"""Step 2 — Feature-selection strategy (LASSO / RFE) and feature-set comparison.

With nine candidate predictors the purpose of feature selection is not
dimensionality reduction: the primary analysis uses all nine features
(LASSO retains all nine), and the five-feature RFE subset is a pre-specified
sensitivity analysis. Outputs tableB_feature_set_comparison.csv.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, recall_score,
                             f1_score, precision_score)
from pipeline_core import (get_xy, make_model, save_table, ALL_FEATS, RFE_FEATS,
                           SEED, ART_DIR, CV_FOLDS)

train_sc = pd.read_parquet(ART_DIR / "train_sc.parquet")
test_sc = pd.read_parquet(ART_DIR / "test_sc.parquet")
Xtr, ytr = get_xy(train_sc)
Xte_raw, yte_raw = get_xy(test_sc)

# LASSO (linear selector) on the training set only
grid = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100] if CV_FOLDS > 3 else [1.0]
from sklearn.model_selection import GridSearchCV
lasso = GridSearchCV(LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000),
                     {"C": grid}, cv=3, scoring="roc_auc", n_jobs=-1)
lasso.fit(Xtr, ytr)
lasso_nonzero = np.abs(lasso.best_estimator_.coef_).ravel() > 1e-8
print("LASSO best C=%.4g -> nonzero coefficients: %d/9" % (lasso.best_params_["C"], lasso_nonzero.sum()))
print(dict(zip(ALL_FEATS, lasso.best_estimator_.coef_.ravel().round(3))))

# RFE with RF base learner, retain 5 (pre-specified sensitivity subset)
rfe = RFE(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
          n_features_to_select=5, step=1)
rfe.fit(Xtr, ytr)
sel = [f for f, s in zip(ALL_FEATS, rfe.support_) if s]
print("RFE selected:", sel, "| matches pre-specified set:", set(sel) == set(RFE_FEATS))

# performance of both feature sets for every model (default parameters)
rows = []
for name in ["Logistic Regression", "Gaussian NB", "Bernoulli NB",
             "Random Forest", "KNN", "XGBoost"]:
    for fset, feats in [("all-9", ALL_FEATS), ("RFE-5", RFE_FEATS)]:
        m = make_model(name)
        m.fit(train_sc[feats].values, train_sc["lung_cancer"].values)
        p = m.predict(test_sc[feats].values)
        pp = m.predict_proba(test_sc[feats].values)[:, 1]
        rows.append(dict(model=name, feature_set=fset,
                         accuracy=accuracy_score(yte_raw, p),
                         sensitivity=recall_score(yte_raw, p),
                         specificity=recall_score(yte_raw, p, pos_label=0),
                         precision=precision_score(yte_raw, p),
                         f1=f1_score(yte_raw, p),
                         auc=roc_auc_score(yte_raw, pp)))
fset_cmp = pd.DataFrame(rows)
save_table(fset_cmp.round(4), "tableB_feature_set_comparison.csv")
print(fset_cmp.round(4).to_string(index=False))
