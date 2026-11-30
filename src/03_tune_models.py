# -*- coding: utf-8 -*-
"""Step 3 — Hyperparameter tuning (training set only, 5-fold stratified CV).

Equal tuning effort for all six models by grid-search cross-validation.
Writes best_params.json and tableC_tuning_summary.csv.
"""
import json
import time
import pandas as pd
from sklearn.model_selection import GridSearchCV
from pipeline_core import get_xy, make_model, param_grids, save_table, ART_DIR, SEED

train_sc = pd.read_parquet(ART_DIR / "train_sc.parquet")
Xtr, ytr = get_xy(train_sc)

best_params, tune_rows = {}, []
for name, grid in param_grids().items():
    t0 = time.time()
    gs = GridSearchCV(make_model(name), grid, cv=5, scoring="roc_auc", n_jobs=-1)
    gs.fit(Xtr, ytr)
    best_params[name] = gs.best_params_
    tune_rows.append(dict(model=name, best_cv_auc=gs.best_score_,
                          n_candidates=len(gs.cv_results_["params"]),
                          seconds=round(time.time() - t0, 1)))
    print(f"{name:22s} best CV AUC={gs.best_score_:.4f}  ({time.time()-t0:.0f}s)")

json.dump(best_params, open(ART_DIR / "best_params.json", "w"), indent=1)
save_table(pd.DataFrame(tune_rows), "tableC_tuning_summary.csv")
print(json.dumps(best_params, indent=1))
