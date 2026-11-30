# -*- coding: utf-8 -*-
"""Shared configuration and utilities.

Leakage-free pipeline: stratified 80:20 split FIRST, then random-forest
imputation, encoding, and standardization are fitted on the training set only
and applied unchanged to the test set. The imputation model never sees the
outcome variable.

Set environment variable SMOKE=1 for a fast end-to-end smoke test
(subsampled data, reduced grids, fewer bootstrap/resampling rounds).
All results in the published manuscript were produced WITHOUT SMOKE.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     RepeatedStratifiedKFold, cross_validate)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

SEED = 42
SMOKE = os.environ.get("SMOKE", "") == "1"

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("DATA_PATH", BASE / "data" / "lung_cancer_dataset.csv"))
FIG_DIR = BASE / "outputs" / "figures"
TAB_DIR = BASE / "outputs" / "tables"
ART_DIR = BASE / "outputs" / "artifacts"
for _d in (FIG_DIR, TAB_DIR, ART_DIR):
    _d.mkdir(parents=True, exist_ok=True)

N_BOOT = 100 if SMOKE else 1000          # bootstrap resamples (manuscript: 1,000)
CV_FOLDS = 3 if SMOKE else 5
CV_REPEATS = 2 if SMOKE else 5
SHAP_REPS = 3 if SMOKE else 20
SHAP_SUBSAMPLE = 500 if SMOKE else 1000

BIN_FEATS = ["gender", "asbestos_exposure", "secondhand_smoke_exposure",
             "copd_diagnosis", "family_history"]
ORD_MAPS = {"radon_exposure": {"Low": 0, "Medium": 1, "High": 2},
            "alcohol_consumption": {"None": 0, "Moderate": 1, "Heavy": 2}}
NUM_FEATS = ["age", "pack_years"]
ALL_FEATS = ["age", "gender", "pack_years", "radon_exposure", "asbestos_exposure",
             "secondhand_smoke_exposure", "copd_diagnosis", "alcohol_consumption",
             "family_history"]
RFE_FEATS = ["age", "pack_years", "radon_exposure", "asbestos_exposure", "copd_diagnosis"]


def load_raw():
    df = pd.read_csv(DATA_PATH)
    if SMOKE:
        df = (df.groupby("lung_cancer", group_keys=False)
                .sample(frac=0.08, random_state=SEED)
                .reset_index(drop=True))
        print(f"[SMOKE] subsampled dataset to {len(df)} rows")
    return df


def split_data(df):
    """Stratified 80:20 split BEFORE any preprocessing."""
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED,
                                         stratify=df["lung_cancer"])
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def rf_impute_alcohol(train_df, test_df, seed=SEED):
    """Fit RF imputer on training data only; apply to both partitions.
    Imputation target = alcohol_consumption; predictors = the other 8 features
    (the outcome variable is NOT used)."""
    feats8 = [c for c in ALL_FEATS if c != "alcohol_consumption"]

    def prep8(d):
        X = d[feats8].copy()
        X["gender"] = (X["gender"] == "Male").astype(int)
        for c in ["asbestos_exposure", "secondhand_smoke_exposure",
                  "copd_diagnosis", "family_history"]:
            X[c] = (X[c] == "Yes").astype(int)
        X["radon_exposure"] = X["radon_exposure"].map(ORD_MAPS["radon_exposure"])
        return X

    known = train_df[train_df["alcohol_consumption"].notna()]
    unknown_tr = train_df[train_df["alcohol_consumption"].isna()]
    unknown_te = test_df[test_df["alcohol_consumption"].isna()]

    imp = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    imp.fit(prep8(known), known["alcohol_consumption"])

    def fill(d, unknown):
        d = d.copy()
        if len(unknown):
            d.loc[unknown.index, "alcohol_consumption"] = imp.predict(prep8(unknown))
        return d

    return fill(train_df, unknown_tr), fill(test_df, unknown_te), imp


def encode(d):
    """Categorical encoding after imputation (maps fixed a priori, no fitting)."""
    d = d.copy()
    d["gender"] = (d["gender"] == "Male").astype(int)
    for c in ["asbestos_exposure", "secondhand_smoke_exposure",
              "copd_diagnosis", "family_history"]:
        d[c] = (d[c] == "Yes").astype(int)
    for c, m in ORD_MAPS.items():
        d[c] = d[c].map(m)
    d["lung_cancer"] = (d["lung_cancer"] == "Yes").astype(int)
    return d


def scale(train_enc, test_enc):
    """StandardScaler on numeric features, fitted on train only."""
    sc = StandardScaler().fit(train_enc[NUM_FEATS])
    tr, te = train_enc.copy(), test_enc.copy()
    tr[NUM_FEATS] = sc.transform(train_enc[NUM_FEATS])
    te[NUM_FEATS] = sc.transform(test_enc[NUM_FEATS])
    return tr, te, sc


def get_xy(d, feats=None):
    feats = feats or ALL_FEATS
    return d[feats].values, d["lung_cancer"].values


def default_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Gaussian NB": GaussianNB(),
        "Bernoulli NB": BernoulliNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss",
                                 tree_method="hist"),
    }


def param_grids():
    if SMOKE:
        return {
            "Logistic Regression": {"C": [1.0], "penalty": ["l2"], "solver": ["liblinear"]},
            "Gaussian NB": {"var_smoothing": [1e-9]},
            "Bernoulli NB": {"alpha": [1.0]},
            "Random Forest": {"n_estimators": [50], "max_depth": [None]},
            "KNN": {"n_neighbors": [5], "weights": ["uniform"]},
            "XGBoost": {"n_estimators": [50], "max_depth": [3], "learning_rate": [0.2]},
        }
    return {
        "Logistic Regression": {"C": [0.01, 0.1, 1, 10], "penalty": ["l1", "l2"],
                                "solver": ["liblinear"], "max_iter": [1000]},
        "Gaussian NB": {"var_smoothing": [1e-9, 1e-7, 1e-5]},
        "Bernoulli NB": {"alpha": [0.1, 1.0, 10.0]},
        "Random Forest": {"n_estimators": [100, 300], "max_depth": [None, 10, 20],
                          "min_samples_leaf": [1, 5]},
        "KNN": {"n_neighbors": [5, 15, 31, 51], "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"]},
        "XGBoost": {"n_estimators": [200, 400], "max_depth": [3, 5],
                    "learning_rate": [0.05, 0.2], "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8, 1.0],
                    "scale_pos_weight": [1.0, 2.2]},
    }


def make_model(name, params=None):
    base = default_models()[name]
    if params:
        base.set_params(**params)
    return base


# ---------- paired DeLong test (Sun-Xu style vectorized) ----------
def _rank_data(x):
    from scipy.stats import rankdata
    return rankdata(x)


def _delong_components(proba_pos, proba_neg):
    n1, n0 = len(proba_pos), len(proba_neg)
    tx = _rank_data(proba_pos)
    ty = _rank_data(proba_neg)
    tz = _rank_data(np.concatenate([proba_pos, proba_neg]))
    auc = (tz[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    v10 = (tz[:n1] - tx) / n0
    v01 = 1 - (tz[n1:] - ty) / n1
    return auc, v10, v01


def delong_test(y_true, p1, p2):
    pos = y_true == 1
    neg = ~pos
    auc1, v10_1, v01_1 = _delong_components(p1[pos], p1[neg])
    auc2, v10_2, v01_2 = _delong_components(p2[pos], p2[neg])
    n1, n0 = pos.sum(), neg.sum()
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s = s10 / n1 + s01 / n0
    diff = auc1 - auc2
    from scipy.stats import chi2
    stat = diff * diff / s[0, 1]
    p = chi2.sf(stat, 1)
    return auc1, auc2, diff, stat, p


def bootstrap_ci(y_true, y_pred, proba, n_boot=None, seed=SEED):
    """Bootstrap 95% CI for accuracy, sensitivity, specificity, F1, AUC."""
    n_boot = n_boot or N_BOOT
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp, pp = y_true[idx], y_pred[idx], proba[idx]
        acc = accuracy_score(yt, yp)
        sens = recall_score(yt, yp, pos_label=1)
        try:
            spec = recall_score(yt, yp, pos_label=0)
        except Exception:
            spec = np.nan
        f1 = f1_score(yt, yp)
        try:
            auc = roc_auc_score(yt, pp)
        except Exception:
            auc = np.nan
        scores.append((acc, sens, spec, f1, auc))
    arr = np.array(scores)
    return {m: (np.nanpercentile(arr[:, i], 2.5), np.nanpercentile(arr[:, i], 97.5))
            for i, m in enumerate(["accuracy", "sensitivity", "specificity", "f1", "auc"])}


# ---------- output helpers: PNG (300 dpi) + EPS (vector) + TIFF (600 dpi) ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def savefig(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}", dpi=300, bbox_inches="tight")
    fig.savefig(f"{FIG_DIR}/{name.replace('.png', '.eps')}", bbox_inches="tight")
    fig.savefig(f"{FIG_DIR}/{name.replace('.png', '.tif')}", dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", name, "(png 300dpi / eps vector / tif 600dpi)")


def save_table(df, name):
    df.to_csv(f"{TAB_DIR}/{name}", index=False)
    print("saved", name, df.shape)
