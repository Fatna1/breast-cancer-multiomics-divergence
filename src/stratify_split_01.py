import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

data = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")


non_prot_cols = {
    "proteome_sample",
    "Complete TCGA ID",
    "n_replicates",
    "merged_samples",
}

prot_cols = [
    c
    for c in data.columns
    if c not in non_prot_cols and "(" in str(c) and str(c).endswith(")")
]

valid_data = data.loc[data["PAM50 mRNA"].notna().reset_index(drop = True)]

x = valid_data[prot_cols].copy()
y = valid_data["PAM50 mRNA"].copy()
patient_ids = valid_data["Complete TCGA ID"].copy()

print(f"total patients with valid PAM50 mRNA is:{len(valid_data)}")
print("class distribution:\n", y.value_counts(),"\n")

X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    x,
    y,
    patient_ids,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Save exact patient split IDs for full reproducibility across scripts
Path("splits").mkdir(exist_ok=True)
split_manifest = {
    "random_state": 42,
    "test_size": 0.20,
    "train_ids": ids_train.tolist(),
    "test_ids": ids_test.tolist(),
}
with open("splits/pam50_stratified_split.json", "w") as f:
  json.dump(split_manifest, f, indent=2)

print(f"Train patients: {len(X_train)} | Test patients: {len(X_test)}")
print("Train subtype counts:\n", y_train.value_counts())
print("\nTest subtype counts:\n", y_test.value_counts())


class MissingnessFilter(BaseEstimator, TransformerMixin):
  """Drops protein columns whose missing rate in X_train exceeds max_miss_rate."""

  def __init__(self, max_miss_rate=0.40):
    self.max_miss_rate = max_miss_rate

  def fit(self, X, y=None):
    X_df = pd.DataFrame(X)
    miss_rates = X_df.isna().mean(axis=0)
    self.keep_mask_ = (miss_rates <= self.max_miss_rate).values
    if hasattr(X, "columns"):
      self.kept_features_ = X.columns[self.keep_mask_].tolist()
    return self

  def transform(self, X):
    X_arr = np.asarray(X, dtype=float)
    return X_arr[:, self.keep_mask_]


class SampleMedianCenterer(BaseEstimator, TransformerMixin):

  def fit(self, X, y=None):
    return self

  def transform(self, X):
    X_arr = np.asarray(X, dtype=float)
    row_medians = np.nanmedian(X_arr, axis=1, keepdims=True)
    return X_arr - row_medians


#example leak-safe preprocessing pipeline (plugs directly into cross validation or final model)
prep_pipeline = Pipeline([
    ("miss_filter", MissingnessFilter(max_miss_rate=0.40)),
    ("sample_center", SampleMedianCenterer()),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])

#fit only on X_train, then transform both X_train and X_test
X_train_processed = prep_pipeline.fit_transform(X_train)
X_test_processed = prep_pipeline.transform(X_test)

print(f"\nProcessed X_train shape: {X_train_processed.shape}")
print(f"Processed X_test shape:  {X_test_processed.shape}")

#define Repeated Stratified K-Fold for Stage 6/7 out-of-fold scoring
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)