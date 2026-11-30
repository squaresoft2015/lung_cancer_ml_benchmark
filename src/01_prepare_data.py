# -*- coding: utf-8 -*-
"""Step 1 — Leakage-free data preparation.

Stratified 80:20 split FIRST, then random-forest imputation of alcohol
consumption (training-only fit, outcome excluded from predictors), encoding,
and standardization. Writes the prepared matrices and a split record.
"""
import json
import numpy as np
import pandas as pd
from pipeline_core import (load_raw, split_data, rf_impute_alcohol, encode, scale,
                           get_xy, SEED, ART_DIR, SMOKE)

df = load_raw()
print("dataset:", df.shape,
      "| alcohol missing: %.1f%%" % (df["alcohol_consumption"].isna().mean() * 100),
      "| positive rate: %.1f%%" % (100 * df["lung_cancer"].eq("Yes").mean()))
print("alcohol levels observed:", df["alcohol_consumption"].value_counts(dropna=False).to_dict())

train_df, test_df = split_data(df)
print("split:", train_df.shape, test_df.shape,
      "pos rate train/test: %.4f / %.4f" % (train_df["lung_cancer"].eq("Yes").mean(),
                                             test_df["lung_cancer"].eq("Yes").mean()))

train_imp, test_imp, imp_model = rf_impute_alcohol(train_df, test_df)

obs = train_df.loc[train_df["alcohol_consumption"].notna(), "alcohol_consumption"].value_counts(normalize=True)
imp = train_imp.loc[train_df["alcohol_consumption"].isna(), "alcohol_consumption"].value_counts(normalize=True)
print("alcohol distribution, observed vs imputed (training set):")
print(pd.DataFrame({"observed": obs, "imputed": imp}).round(3))

train_enc, test_enc = encode(train_imp), encode(test_imp)
train_sc, test_sc, scaler = scale(train_enc, test_enc)
train_sc.to_parquet(ART_DIR / "train_sc.parquet")
test_sc.to_parquet(ART_DIR / "test_sc.parquet")

Xtr, ytr = get_xy(train_sc)
Xte, yte = get_xy(test_sc)
print("final matrices:", Xtr.shape, Xte.shape, "pos rate:", ytr.mean().round(4), yte.mean().round(4))

# leakage check: the outcome must not be an imputation predictor
assert "lung_cancer" not in imp_model.feature_names_in_
print("imputation predictors:", list(imp_model.feature_names_in_))

json.dump({"seed": SEED, "n_train": len(train_df), "n_test": len(test_df), "smoke": SMOKE},
          open(ART_DIR / "split_info.json", "w"), indent=1)
