import numpy as np
import pandas as pd



clin = pd.read_csv("./data/clinical_data_breast_cancer.csv")
data = pd.read_csv("./data/full_dataset.csv")


dup_mask = data.duplicated(subset= ["Complete TCGA ID"], keep = False)
print("Duplicate replicate rows to collapse:")
print(
    data.loc[dup_mask, ["proteome_sample", "Complete TCGA ID", "PAM50 mRNA"]]
    .sort_values("Complete TCGA ID")
    .to_string(index = False)
)

non_prot_cols = {
    "proteome_sample",
    "Complete TCGA ID",
} | set(clin.columns)
prot_cols = [c for c in  data.columns if c not in non_prot_cols]
#average numeric protein columns across replicates per patient
prot_dedup = data.groupby("Complete TCGA ID" , as_index = False)[prot_cols].mean(numeric_only= True)

#Keep one clinical sample record per patient (and record how many replicates were merged)
meta_cols = [
    c for c in data.columns if c not in set(prot_cols) | {"Complete TCGA ID"}
]
rep_counts = (
    data.groupby("Complete TCGA ID")["proteome_sample"]
    .agg(n_replicates="count", merged_samples=lambda s: " | ".join(s.astype(str)))
    .reset_index()
)

clin_dedup = (
    data.sort_values(["Complete TCGA ID", "proteome_sample"])
    .groupby("Complete TCGA ID", as_index=False)[meta_cols]
    .first()
)

#combine deduplicated clinical info, replicate summary, and averaged protein profiles
df_dedup = clin_dedup.merge(rep_counts, on="Complete TCGA ID").merge(
    prot_dedup, on="Complete TCGA ID"
)

print(
    f"\nOriginal merged rows: {len(data)} -> Deduplicated patients: {len(df_dedup)}"
)
print(
    df_dedup.loc[
        df_dedup["n_replicates"] > 1,
        ["Complete TCGA ID", "n_replicates", "merged_samples", "PAM50 mRNA"],
    ].to_string(index=False)
)


df_dedup.to_csv("./data/cptac_breast_cancer_dedup_77patients.csv", index=False)