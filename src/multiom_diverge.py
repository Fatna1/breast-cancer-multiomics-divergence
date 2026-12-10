from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#load cohort metadata and Stage 6 OOF + test probability tables
df = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")
oof_df = pd.read_csv("results/stage6_classification/train_oof_probabilities.csv")
test_df = pd.read_csv("results/stage6_classification/test_predictions.csv")

preds_all = pd.concat([oof_df, test_df], ignore_index=True)

#detect clinical receptor / status columns if available
receptor_candidates = [
    c
    for c in df.columns
    if any(
        k in c.lower()
        for k in ["er_status", "pr_status", "her2", "ihc", "receptor"]
    )
    and "pam50" not in c.lower()
]

meta_cols = ["Complete TCGA ID", "PAM50 mRNA"] + receptor_candidates
meta_cols = [c for c in meta_cols if c in df.columns]

merged = pd.merge(
    preds_all,
    df[meta_cols].drop_duplicates(subset=["Complete TCGA ID"]),
    on="Complete TCGA ID",
    how="left",
    suffixes=("", "_raw"),
)

#compute patient-level divergence metrics for LogReg_L2 (and RandomForest for reference)
subtypes = ["Basal-like", "HER2-enriched", "Luminal A", "Luminal B"]
tag_map = {s: s.lower().replace(" ", "_").replace("-", "_") for s in subtypes}

eps = 1e-12
for model_name in ["LogReg_L2", "RandomForest"]:
  prob_cols = [f"{model_name}_prob_{tag_map[s]}" for s in subtypes]
  probs = merged[prob_cols].to_numpy(dtype=float)

  #shannon entropy (in bits)
  entropy = -np.sum(
      np.where(probs > 0, probs * np.log2(np.clip(probs, eps, 1.0)), 0.0),
      axis=1,
  )

  #probability assigned to the patient's true PAM50 mRNA subtype
  p_true = np.zeros(len(merged), dtype=float)
  for idx, row in merged.iterrows():
    st = str(row["PAM50 mRNA"])
    if st in tag_map:
      p_true[idx] = row[f"{model_name}_prob_{tag_map[st]}"]
    else:
      p_true[idx] = np.nan

  merged[f"{model_name}_p_true"] = p_true
  merged[f"{model_name}_discordance_1_minus_ptrue"] = 1.0 - p_true
  merged[f"{model_name}_entropy"] = entropy
  merged[f"{model_name}_mismatch"] = (
      merged[f"{model_name}_pred"] != merged["PAM50 mRNA"]
  )

#primary divergence score: LogReg_L2 (1 - p_true)
merged["divergence_score"] = merged["LogReg_L2_discordance_1_minus_ptrue"]
merged = merged.sort_values("divergence_score", ascending=False).reset_index(
    drop=True
)

out_dir = Path("results/stage7_divergence")
out_dir.mkdir(parents=True, exist_ok=True)
merged.to_csv(out_dir / "patient_multiomics_divergence.csv", index=False)

#subtype-level divergence summary
subtype_summary = (
    merged.groupby("PAM50 mRNA", dropna=False)
    .agg(
        n_patients=("Complete TCGA ID", "count"),
        mean_divergence=("divergence_score", "mean"),
        median_divergence=("divergence_score", "median"),
        mean_entropy=("LogReg_L2_entropy", "mean"),
        logreg_mismatch_rate=("LogReg_L2_mismatch", "mean"),
        rf_mismatch_rate=("RandomForest_mismatch", "mean"),
    )
    .reset_index()
    .sort_values("mean_divergence", ascending=False)
)
subtype_summary.to_csv(
    out_dir / "subtype_divergence_summary.csv", index=False
)

print("subtype-Level Multi-Omics Divergence Summary (All 77 Patients)")
print(subtype_summary.round(3).to_string(index=False))

print("\n=== Top 12 Most Discordant Patients (Proteome vs. PAM50 mRNA) ===")
show_cols = [
    "Complete TCGA ID",
    "split",
    "PAM50 mRNA",
    "LogReg_L2_pred",
    "LogReg_L2_p_true",
    "divergence_score",
    "LogReg_L2_entropy",
] + [c for c in receptor_candidates if c in merged.columns]
print(merged[show_cols].head(12).round(3).to_string(index=False))

#check TCGA-C8-A12Z if present
c8_row = merged[merged["Complete TCGA ID"] == "TCGA-C8-A12Z"]
if len(c8_row) > 0:
  print("\n=== Highlighted Stage 3 Outlier (TCGA-C8-A12Z) ===")
  print(c8_row[show_cols].round(3).to_string(index=False))

#visualization: subtype divergence distribution + top discordant patients
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

order_st = [
    s for s in subtype_summary["PAM50 mRNA"] if s in set(merged["PAM50 mRNA"])
]
box_data = [
    merged.loc[merged["PAM50 mRNA"] == s, "divergence_score"].dropna().values
    for s in order_st
]
axes[0].boxplot(box_data, labels=order_st, patch_artist=True)
axes[0].set_ylabel("Proteomic Divergence (1 - P_true_subtype)")
axes[0].set_title("Divergence Across PAM50 mRNA Subtypes")
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

top15 = merged.head(15).iloc[::-1]
colors = [
    "#c53030" if m else "#2b6cb0" for m in top15["LogReg_L2_mismatch"]
]
labels = [
    f"{r['Complete TCGA ID']} ({r['PAM50 mRNA']} -> {r['LogReg_L2_pred']})"
    for _, r in top15.iterrows()
]
axes[1].barh(labels, top15["divergence_score"], color=colors, alpha=0.9)
axes[1].set_xlabel("Divergence Score (1 - P_true_subtype)")
axes[1].set_title("Top 15 Most Discordant Patients (Red = Hard Mismatch)")
axes[1].set_xlim(0, 1.05)

plt.tight_layout()
plt.savefig(
    out_dir / "multiomics_divergence_overview.png", dpi=300, bbox_inches="tight"
)
plt.close()

print(f"\nSaved Stage 7 divergence tables and plot to: {out_dir}")