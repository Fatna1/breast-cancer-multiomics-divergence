import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

#Load the deduplicated 77-patient cohort
dataset = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")

# Select protein columns formatted as "gene_symbol (RefSeq_ID)"
prot_cols = [c for c in dataset.columns if re.search(r"\([A-Z]{2}_[0-9]+\)$", str(c))]

# Keep patients with a valid PAM50 mRNA subtype label
valid_data = dataset.loc[dataset["PAM50 mRNA"].notna()].reset_index(drop=True)

X = valid_data[prot_cols].copy()
y = valid_data["PAM50 mRNA"].copy()
patient_ids = valid_data["Complete TCGA ID"].copy()

#stratified 80/20 split (locks holdout test patients before any filtering/imputation)
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X,
    y,
    patient_ids,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

#inspect candidate missingness thresholds strictly on X_train (no test leakage)
train_miss = X_train.isna().mean(axis=0)
print("Candidate Missingness Cutoffs (Computed on X_train Only):")
for cutoff in [0.30, 0.40, 0.50]:
    n_kept = int((train_miss <= cutoff).sum())
    print(f"Max missingness <= {int(cutoff * 100)}%: {n_kept} / {len(prot_cols)} proteins kept")

#save frozen split manifest so every downstream stage uses the exact same patients
Path("splits").mkdir(exist_ok=True)
split_manifest = {
    "dataset": "cptac_breast_cancer_dedup_77patients.csv",
    "random_state": 42,
    "test_size": 0.20,
    "n_total": int(len(valid_data)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "train_ids": ids_train.tolist(),
    "test_ids": ids_test.tolist(),
}

manifest_path = Path("splits/pam50_stratified_split.json")
with open(manifest_path, "w") as f:
    json.dump(split_manifest, f, indent=2)

#verify split integrity and subtype balance
assert set(ids_train).isdisjoint(set(ids_test)), "Data leakage: overlapping train and test IDs!"

summary = pd.DataFrame({
    "Total": y.value_counts(),
    "Train (80%)": y_train.value_counts(),
    "Test (20%)": y_test.value_counts(),
})
print("\nStratified PAM50 Subtype Counts")
print(summary)
print(f"\nSaved locked split manifest to: {manifest_path}")