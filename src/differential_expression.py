import json
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

#load dataset and locked split manifest
dataset = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")
with open("splits/pam50_stratified_split.json") as f:
  split = json.load(f)

prot_cols = [c for c in dataset.columns if re.search(r"\([A-Z]{2}_[0-9]+\)$", str(c))]
train_df = (
    dataset[dataset["Complete TCGA ID"].isin(split["train_ids"])]
    .copy()
    .reset_index(drop=True)
)

#missingness filter (<= 40% on X_train) + row-wise sample median centering (NO imputation)
miss_rates = train_df[prot_cols].isna().mean(axis=0)
kept_cols = [c for c in prot_cols if miss_rates[c] <= 0.40]

X_raw = train_df[kept_cols].to_numpy(dtype=float)
X_centered = X_raw - np.nanmedian(X_raw, axis=1, keepdims=True)
y_train = train_df["PAM50 mRNA"].astype(str).to_numpy()
subtypes = sorted(pd.Series(y_train).unique())

print(
    f"Testing {len(kept_cols)} proteins across {len(subtypes)} PAM50 subtypes"
    f" (n={len(train_df)} train samples)..."
)

#omnibus Kruskal-Wallis test across PAM50 subtypes
kw_stats = np.full(len(kept_cols), np.nan)
kw_pvals = np.full(len(kept_cols), np.nan)

for j in range(len(kept_cols)):
  col_vals = X_centered[:, j]
  groups = [col_vals[y_train == st] for st in subtypes]
  groups_clean = [g[~np.isnan(g)] for g in groups]
  if sum(len(g) >= 2 for g in groups_clean) >= 2:
    stat, p = kruskal(*groups_clean)
    kw_stats[j] = stat
    kw_pvals[j] = p

valid_kw = ~np.isnan(kw_pvals)
kw_fdr = np.full(len(kept_cols), np.nan)
kw_fdr[valid_kw] = multipletests(kw_pvals[valid_kw], method="fdr_bh")[1]

dpe_df = pd.DataFrame({
    "protein": kept_cols,
    "train_miss_rate": [miss_rates[c] for c in kept_cols],
    "kw_stat": kw_stats,
    "kw_pval": kw_pvals,
    "kw_fdr": kw_fdr,
})

#one-vs-rest contrasts (median shift + Mann-Whitney U + BH FDR) per subtype
for st in subtypes:
  mask_in = y_train == st
  mask_out = y_train != st
  shifts = np.full(len(kept_cols), np.nan)
  pvals_ovr = np.full(len(kept_cols), np.nan)

  for j in range(len(kept_cols)):
    v_in = X_centered[mask_in, j]
    v_out = X_centered[mask_out, j]
    v_in = v_in[~np.isnan(v_in)]
    v_out = v_out[~np.isnan(v_out)]
    if len(v_in) >= 2 and len(v_out) >= 2:
      shifts[j] = np.median(v_in) - np.median(v_out)
      _, p = mannwhitneyu(v_in, v_out, alternative="two-sided")
      pvals_ovr[j] = p

  fdr_ovr = np.full(len(kept_cols), np.nan)
  ok = ~np.isnan(pvals_ovr)
  fdr_ovr[ok] = multipletests(pvals_ovr[ok], method="fdr_bh")[1]

  tag = st.lower().replace(" ", "_").replace("-", "_")
  dpe_df[f"med_shift_{tag}"] = shifts
  dpe_df[f"pval_{tag}"] = pvals_ovr
  dpe_df[f"fdr_{tag}"] = fdr_ovr

dpe_df = dpe_df.sort_values("kw_pval", ascending=True).reset_index(drop=True)

out_dir = Path("results/stage4_dpe")
out_dir.mkdir(parents=True, exist_ok=True)
dpe_df.to_csv(out_dir / "dpe_pam50_train.csv", index=False)

n_sig_fdr05 = int((dpe_df["kw_fdr"] < 0.05).sum())
n_sig_fdr10 = int((dpe_df["kw_fdr"] < 0.10).sum())
n_sig_nom01 = int((dpe_df["kw_pval"] < 0.01).sum())
print(
    "Kruskal-Wallis hits -> FDR < 0.05:"
    f" {n_sig_fdr05} | FDR < 0.10: {n_sig_fdr10} | nominal p < 0.01:"
    f" {n_sig_nom01}"
)
print("\nTop 15 proteins by Kruskal-Wallis p-value:")
print(
    dpe_df[["protein", "kw_stat", "kw_pval", "kw_fdr"]]
    .head(15)
    .to_string(index=False)
)

#canonical marker check (ERBB2, ESR1, PGR)
canon_prefixes = ("ERBB2 (", "ESR1 (", "PGR (")
canon_df = dpe_df[dpe_df["protein"].str.startswith(canon_prefixes)]
if len(canon_df) > 0:
  print("\nCanonical receptor/HER2 proteins:")
  print(
      canon_df[["protein", "kw_stat", "kw_pval", "kw_fdr"]].to_string(
          index=False
      )
  )

#top marker heatmap (top 30 proteins by KW p-value, grouped by PAM50 subtype)
top_k = min(30, len(dpe_df))
top_prots = dpe_df["protein"].head(top_k).tolist()
col_indices = [kept_cols.index(p) for p in top_prots]

order_samples = np.argsort(y_train)
mat_top = X_centered[np.ix_(order_samples, col_indices)]
#Z-score across training samples per protein (ignoring NaNs) for visualization
z_mat = (mat_top - np.nanmean(mat_top, axis=0, keepdims=True)) / np.where(
    np.nanstd(mat_top, axis=0, keepdims=True) == 0,
    1.0,
    np.nanstd(mat_top, axis=0, keepdims=True),
)
z_plot = np.clip(np.nan_to_num(z_mat, nan=0.0), -2.5, 2.5)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(z_plot.T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
ax.set_yticks(range(top_k))
ax.set_yticklabels([p.split(" (")[0] for p in top_prots], fontsize=8)
ax.set_xlabel("Training Patients (Sorted by PAM50 mRNA)")
ax.set_title(f"Top {top_k} PAM50-Associated Proteins (Sample-Centered Z-Score)")

#add subtype boundary lines
sorted_y = y_train[order_samples]
pos = 0
for st in subtypes:
  cnt = int((sorted_y == st).sum())
  mid = pos + cnt / 2.0
  ax.text(mid, -1.2, st, ha="center", va="bottom", fontsize=8, rotation=15)
  pos += cnt
  if pos < len(sorted_y):
    ax.axvline(pos - 0.5, color="black", lw=1.0, ls="--")

plt.colorbar(im, ax=ax, label="Clipped Z-score")
plt.tight_layout()
plt.savefig(out_dir / "top30_dpe_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved Stage 4 results to: {out_dir}")