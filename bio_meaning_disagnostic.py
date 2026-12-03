import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from rm_replicates import prot_cols, df_dedup


expr = df_dedup[prot_cols]
subtypes = df_dedup["PAM50 mRNA"]

#Protein-level missingness vs. mean abundance (MNAR check)
prot_miss = pd.DataFrame({
    "protein": prot_cols,
    "miss_rate": expr.isna().mean(axis=0).values,
    "mean_obs_abundance": expr.mean(axis=0, skipna=True).values,
})

rho, p_val = spearmanr(
    prot_miss["miss_rate"], prot_miss["mean_obs_abundance"], nan_policy="omit"
)
print("missingness vs observed abundance")
print(f"Spearman rho: {rho:.4f} (p = {p_val:.2e})")
print("Missingness rate quantiles across proteins:")
print(prot_miss["miss_rate"].quantile([0.0, 0.25, 0.5, 0.75, 0.9, 1.0]).round(3))


#Subtype-specific missingness across PAM50 mRNA groups
valid_mask = subtypes.notna()
expr_sub = expr.loc[valid_mask]
sub_labels = subtypes.loc[valid_mask]

print("top proteins with largest PAM50 missingness gap")
miss_by_subtype = expr_sub.groupby(sub_labels).apply(lambda g: g.isna().mean())
# Transpose so rows = proteins, columns = PAM50 subtypes
miss_by_subtype = miss_by_subtype.T
miss_by_subtype["max_subtype_gap"] = miss_by_subtype.max(axis=1) - miss_by_subtype.min(axis=1)
miss_by_subtype["overall_miss_rate"] = expr_sub.isna().mean(axis=0).values

print("\ntop proteins with largest PAM50 missigness gap")
top_gap = miss_by_subtype.sort_values("max_subtype_gap", ascending=False).head(10)
print(top_gap.round(3))

#Chi-square test on missing vs. observed across PAM50 for top-gap candidates
chi_rows = []
for prot_name in top_gap.index:
  is_na = expr_sub[prot_name].isna()
  ct = pd.crosstab(is_na, sub_labels)
  if ct.shape[0] == 2 and ct.shape[1] >= 2:
    _, chi_p, _, _ = chi2_contingency(ct)
    chi_rows.append({"protein": prot_name, "chi2_p": chi_p})
print("\nChi-square p-values for missingness ~ PAM50 on top-gap proteins:")
print(pd.DataFrame(chi_rows).to_string(index=False))

#Sample-level missingness vs. sample baseline & spread
sample_qc = pd.DataFrame({
    "Complete TCGA ID": df_dedup["Complete TCGA ID"].values,
    "PAM50 mRNA": subtypes.values,
    "sample_miss_rate": expr.isna().mean(axis=1).values,
    "sample_median": expr.median(axis=1, skipna=True).values,
    "sample_iqr": (
        expr.quantile(0.75, axis=1) - expr.quantile(0.25, axis=1)
    ).values,
})

s_rho, s_p = spearmanr(sample_qc["sample_miss_rate"], sample_qc["sample_median"])
print("\nsample missigness vs sample median")
print(f"Spearman rho: {s_rho:.4f} (p = {s_p:.2e})")
print("\nHighest missingness samples:")
print(
    sample_qc.sort_values("sample_miss_rate", ascending=False)
    .head(5)
    .round(3)
    .to_string(index=False)
)