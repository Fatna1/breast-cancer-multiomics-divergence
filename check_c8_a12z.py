import json
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")
with open("splits/pam50_stratified_split.json") as f:
  split = json.load(f)

prot_cols = [c for c in df.columns if re.search(r"\([A-Z]{2}_[0-9]+\)$", str(c))]
train_df = (
    df[df["Complete TCGA ID"].isin(split["train_ids"])]
    .copy()
    .reset_index(drop=True)
)

#raw missingness & value spread per training sample
sample_stats = pd.DataFrame({
    "Complete TCGA ID": train_df["Complete TCGA ID"],
    "PAM50 mRNA": train_df["PAM50 mRNA"],
    "miss_rate": train_df[prot_cols].isna().mean(axis=1),
    "raw_median": np.nanmedian(train_df[prot_cols].values, axis=1),
    "raw_iqr": np.nanpercentile(train_df[prot_cols].values, 75, axis=1)
    - np.nanpercentile(train_df[prot_cols].values, 25, axis=1),
    "raw_min": np.nanmin(train_df[prot_cols].values, axis=1),
    "raw_max": np.nanmax(train_df[prot_cols].values, axis=1),
})

target_id = "TCGA-C8-A12Z"
print("Sample QC Comparison (TCGA-C8-A12Z vs Training Cohort Summary)")
print(
    sample_stats[sample_stats["Complete TCGA ID"] == target_id].to_string(
        index=False
    )
)
print(
    "\nTraining cohort median of sample stats:",
    sample_stats.drop(columns=["Complete TCGA ID", "PAM50 mRNA"])
    .median()
    .to_dict(),
)

#check extreme standardized values on TCGA-C8-A12Z after standard preprocessing
class MissingnessFilter(BaseEstimator, TransformerMixin):

  def __init__(self, max_miss_rate=0.40):
    self.max_miss_rate = max_miss_rate

  def fit(self, X, y=None):
    self.keep_mask_ = (pd.DataFrame(X).isna().mean(axis=0) <= self.max_miss_rate).values
    return self

  def transform(self, X):
    return np.asarray(X, dtype=float)[:, self.keep_mask_]


class SampleMedianCenterer(BaseEstimator, TransformerMixin):

  def fit(self, X, y=None):
    return self

  def transform(self, X):
    arr = np.asarray(X, dtype=float)
    return arr - np.nanmedian(arr, axis=1, keepdims=True)


prep = Pipeline([
    ("miss_filter", MissingnessFilter(0.40)),
    ("sample_center", SampleMedianCenterer()),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

X_proc = prep.fit_transform(train_df[prot_cols])
kept_cols = np.asarray(prot_cols)[prep.named_steps["miss_filter"].keep_mask_]
idx_target = train_df.index[train_df["Complete TCGA ID"] == target_id][0]

z_row = X_proc[idx_target]
frac_abs5 = np.mean(np.abs(z_row) > 5.0)
print(f"\nFraction of proteins with |z| > 5 in {target_id}: {frac_abs5*100:.2f}%")

top_idx = np.argsort(np.abs(z_row))[::-1][:10]
print(f"\nTop 10 most extreme standardized proteins in {target_id}:")
for i in top_idx:
  print(f"  {kept_cols[i]}: z = {z_row[i]:.2f}")

#sensitivity check: PCA & Ward clustering on X_train WITHOUT TCGA-C8-A12Z
mask_keep = train_df["Complete TCGA ID"] != target_id
X_sub = prep.fit_transform(train_df.loc[mask_keep, prot_cols])
y_sub = train_df.loc[mask_keep, "PAM50 mRNA"].astype(str)

pca_sub = PCA(n_components=4, random_state=42)
pcs_sub = pca_sub.fit_transform(X_sub)
hc_sub = AgglomerativeClustering(
    n_clusters=y_sub.nunique(), metric="euclidean", linkage="ward"
).fit_predict(X_sub)

print(f"\nSensitivity Without {target_id} (n={mask_keep.sum()})")
print(
    "PC1–PC2 variance explained:"
    f" {pca_sub.explained_variance_ratio_[0]*100:.2f}% +"
    f" {pca_sub.explained_variance_ratio_[1]*100:.2f}% ="
    f" {pca_sub.explained_variance_ratio_[:2].sum()*100:.2f}%"
)
print(
    "Hierarchical clustering vs PAM50 mRNA -> ARI:"
    f" {adjusted_rand_score(y_sub, hc_sub):.3f}, NMI:"
    f" {normalized_mutual_info_score(y_sub, hc_sub):.3f}"
)