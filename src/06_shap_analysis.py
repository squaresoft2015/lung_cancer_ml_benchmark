# -*- coding: utf-8 -*-
"""Step 6 — SHAP analysis: subsample stability audit + built-in importance comparison.

SHAP is used to audit whether the trained model recovers the weights of the
data-generating mechanism. Stability: 20 independent random 1,000-case
subsamples of the test set. Comparison: XGBoost built-in gain vs SHAP.

Writes tableH_shap_rank_stability.csv (manuscript Table 6),
tableH_importance_comparison.csv, shap_data.npz, xgb_final.pkl.
"""
import json
import pickle
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from pipeline_core import (get_xy, make_model, save_table, ALL_FEATS,
                           ART_DIR, SEED, SHAP_REPS, SHAP_SUBSAMPLE)

train_sc = pd.read_parquet(ART_DIR / "train_sc.parquet")
test_sc = pd.read_parquet(ART_DIR / "test_sc.parquet")
Xtr, ytr = get_xy(train_sc)

best_params = json.load(open(ART_DIR / "best_params.json"))
xgb_final = make_model("XGBoost", best_params["XGBoost"])
xgb_final.fit(Xtr, ytr)
rng = np.random.default_rng(SEED)


def shap_ranks(Xs):
    expl = shap.TreeExplainer(xgb_final)
    sv = expl.shap_values(Xs, check_additivity=False)
    return np.abs(sv).mean(axis=0)


# stability across independent subsamples
rank_reps = []
for rep in range(SHAP_REPS):
    idx = rng.choice(len(test_sc), SHAP_SUBSAMPLE, replace=False)
    mabs = shap_ranks(test_sc[ALL_FEATS].values[idx])
    order = np.argsort(-mabs)
    ranks = np.empty(len(ALL_FEATS), dtype=int); ranks[order] = np.arange(1, len(ALL_FEATS) + 1)
    rank_reps.append(ranks)
rank_reps = np.array(rank_reps)
shap_stab = pd.DataFrame({"feature": ALL_FEATS,
                          "mean_rank": rank_reps.mean(axis=0).round(2),
                          "sd_rank": rank_reps.std(axis=0).round(2),
                          "min_rank": rank_reps.min(axis=0),
                          "max_rank": rank_reps.max(axis=0)}).sort_values("mean_rank")
save_table(shap_stab, "tableH_shap_rank_stability.csv")
print(shap_stab.to_string(index=False))

# built-in gain importance vs SHAP on the primary subsample (seed=42)
sub_idx = rng.choice(len(test_sc), SHAP_SUBSAMPLE, replace=False)
gain = xgb_final.get_booster().get_score(importance_type="gain")
gain_vec = np.array([gain.get(f"f{i}", 0) for i in range(len(ALL_FEATS))])
shap_vec = shap_ranks(test_sc[ALL_FEATS].values[sub_idx])
imp_cmp = pd.DataFrame({"feature": ALL_FEATS,
                        "gain_importance": gain_vec / gain_vec.sum(),
                        "shap_mean_abs": shap_vec / shap_vec.sum()})
imp_cmp["rank_gain"] = imp_cmp["gain_importance"].rank(ascending=False).astype(int)
imp_cmp["rank_shap"] = imp_cmp["shap_mean_abs"].rank(ascending=False).astype(int)
rho, rho_p = spearmanr(imp_cmp["gain_importance"], imp_cmp["shap_mean_abs"])
print(f"\nSpearman rank correlation gain vs SHAP: rho={rho:.3f} (p={rho_p:.4g})")
save_table(imp_cmp.sort_values("rank_shap").round(4), "tableH_importance_comparison.csv")
print(imp_cmp.sort_values("rank_shap").to_string(index=False))

np.savez(ART_DIR / "shap_data.npz", sub_idx=sub_idx, shap_vec=shap_vec, gain_vec=gain_vec)
pickle.dump(xgb_final, open(ART_DIR / "xgb_final.pkl", "wb"))
