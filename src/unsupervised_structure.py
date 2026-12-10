import json
from pathlib import Path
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
from sklearn.preprocessing import  StandardScaler


#load the deduplicated dataset
data = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")
with open("./splits/pam50_stratified_split.json") as f:
    split = json.load(f)

prot_cols = [c for c in data.columns if re.search(r"\([A-Z]{2}_[0-9]+\)$", str(c))]

train_data = data[data["Complete TCGA ID"].isin(split["train_ids"])].copy().reset_index(drop = True)
X_train_raw = train_data[prot_cols].copy()
y_train = train_data["PAM50 mRNA"].astype(str).copy()
ids_train = train_data["Complete TCGA ID"].astype(str).copy()

class MissingnessFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_miss_rate=0.40):
        self.max_miss_rate = max_miss_rate

    def fit(self, X, y=None):
        miss_rates = pd.DataFrame(X).isna().mean(axis=0)
        self.keep_mask_ = (miss_rates <= self.max_miss_rate).values
        if hasattr(X, "columns"):
            self.kept_features_ = list(np.asarray(X.columns)[self.keep_mask_])
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_mask_]


class SampleMedianCenterer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr - np.nanmedian(arr, axis=1, keepdims=True)


#fit preprocessing strictly on training split
prep_pipe = Pipeline([
    ("miss_filter", MissingnessFilter(max_miss_rate=0.40)),
    ("sample_center", SampleMedianCenterer()),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

X_train_proc = prep_pipe.fit_transform(X_train_raw)
n_kept_proteins = X_train_proc.shape[1]
print(f"Training samples: {X_train_proc.shape[0]} | Retained proteins (<=40% train miss): {n_kept_proteins}")

#run PCA on training samples
n_pcs = min(10, X_train_proc.shape[0] - 1, X_train_proc.shape[1])
pca = PCA(n_components=n_pcs, random_state=42)
pcs = pca.fit_transform(X_train_proc)

evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
print("\nExplained variance ratio (first 6 PCs):")
for i in range(min(6, len(evr))):
    print(f"  PC{i+1}: {evr[i]*100:.2f}% (cumulative: {cum_evr[i]*100:.2f}%)")

#flag samples far from PC1-PC2 centroid (> 3 SDs in PC1/PC2) as potential outliers
pc12_dist = np.sqrt((pcs[:, 0] - pcs[:, 0].mean()) ** 2 + (pcs[:, 1] - pcs[:, 1].mean()) ** 2)
outlier_cutoff = pc12_dist.mean() + 3.0 * pc12_dist.std()

pca_table = pd.DataFrame({
    "Complete TCGA ID": ids_train,
    "PAM50 mRNA": y_train,
    "PC1": pcs[:, 0],
    "PC2": pcs[:, 1],
    "PC3": pcs[:, 2] if n_pcs >= 3 else np.nan,
    "pc12_dist": pc12_dist,
    "flag_outlier_3sd": pc12_dist > outlier_cutoff,
})

#hierarchical clustering (Ward linkage on standardized features) and concordance with PAM50
n_clusters = y_train.nunique()
hc = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
cluster_labels = hc.fit_predict(X_train_proc)
pca_table["hc_cluster"] = cluster_labels

ari = adjusted_rand_score(y_train, cluster_labels)
nmi = normalized_mutual_info_score(y_train, cluster_labels)
print(f"\nHierarchical clustering (k={n_clusters}) vs PAM50 mRNA -> ARI: {ari:.3f}, NMI: {nmi:.3f}")
print("\nCross-tabulation (PAM50 mRNA vs Hierarchical Cluster):")
print(pd.crosstab(y_train, cluster_labels, rownames=["PAM50 mRNA"], colnames=["HC_Cluster"]))

flagged = pca_table[pca_table["flag_outlier_3sd"]]
if len(flagged) > 0:
    print("\nFlagged PC1-PC2 distance outliers (> mean + 3 SD):")
    print(flagged[["Complete TCGA ID", "PAM50 mRNA", "PC1", "PC2", "pc12_dist"]].to_string(index=False))
else:
    print("\nNo samples exceeded mean + 3 SD in PC1-PC2 distance.")

#save outputs and figures
out_dir = Path("results/stage3_unsupervised")
out_dir.mkdir(parents=True, exist_ok=True)
pca_table.to_csv(out_dir / "train_pca_clusters.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

#left panel: Scree plot
ax_scree = axes[0]
idx = np.arange(1, len(evr) + 1)
ax_scree.bar(idx, evr * 100, alpha=0.8, label="Individual PC (%)")
ax_scree.plot(idx, cum_evr * 100, marker="o", color="black", label="Cumulative (%)")
ax_scree.set_xlabel("Principal Component")
ax_scree.set_ylabel("Variance Explained (%)")
ax_scree.set_title("Scree Plot (Train Split)")
ax_scree.set_xticks(idx)
ax_scree.legend()

#right panel: PC1 vs PC2 colored by PAM50 mRNA
ax_pca = axes[1]
for subtype, grp in pca_table.groupby("PAM50 mRNA"):
    ax_pca.scatter(grp["PC1"], grp["PC2"], label=subtype, alpha=0.85, s=55)
for _, row in flagged.iterrows():
    ax_pca.annotate(row["Complete TCGA ID"], (row["PC1"], row["PC2"]), fontsize=8)
ax_pca.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
ax_pca.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
ax_pca.set_title("PCA of Proteome (Train Split)")
ax_pca.legend(title="PAM50 mRNA", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig(out_dir / "pca_train_overview.png", dpi=300, bbox_inches="tight")
plt.close()

#sample-sample Pearson correlation matrix ordered by hierarchical cluster
corr_mat = np.corrcoef(X_train_proc)
order = np.argsort(cluster_labels)
corr_ordered = corr_mat[np.ix_(order, order)]

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(corr_ordered, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_title("Sample-Sample Correlation (Ordered by Ward Cluster)")
ax.set_xlabel("Training Samples (Cluster-Ordered)")
ax.set_ylabel("Training Samples (Cluster-Ordered)")
plt.colorbar(im, ax=ax, label="Pearson r")
plt.tight_layout()
plt.savefig(out_dir / "sample_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved Stage 3 tables and plots to: {out_dir}")