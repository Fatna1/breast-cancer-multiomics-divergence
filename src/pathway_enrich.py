import json
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

#load Stage 4 DPE results
dpe_path = Path("results/stage4_dpe/dpe_pam50_train.csv")
dpe_df = pd.read_csv(dpe_path)


def extract_gene_symbol(prot_label: str) -> str | None:
  m = re.match(r"^([A-Za-z0-9_-]+)\s*\(", str(prot_label).strip())
  if not m:
    return None
  gene = m.group(1).upper()
  return None if gene in {"NA", "NAN", "NONE", ""} else gene


dpe_df["gene"] = dpe_df["protein"].apply(extract_gene_symbol)
valid_genes_df = (
    dpe_df.dropna(subset=["gene", "kw_pval"])
    .sort_values("kw_pval", ascending=True)
    .drop_duplicates(subset=["gene"], keep="first")
    .reset_index(drop=True)
)

background_genes = set(valid_genes_df["gene"])
sig_genes = set(valid_genes_df.loc[valid_genes_df["kw_fdr"] < 0.05, "gene"])

print(
    f"Unique mapped background genes: {len(background_genes)} | KW FDR < 0.05"
    f" hit genes: {len(sig_genes)}"
)

#curated breast-cancer & cellular process gene sets (expand with .gmt if desired)
PATHWAY_SETS = {
    "Estrogen & Luminal Transcriptional Program": {
        "ESR1",
        "PGR",
        "GATA3",
        "FOXA1",
        "FOXA3",
        "TBC1D9",
        "XBP1",
        "GREB1",
        "TFF1",
        "TFF3",
        "MLPH",
        "AGR2",
        "CA12",
        "RBM47",
        "TLE3",
        "AR",
    },
    "HER2 / ERBB2 & RTK Downstream Signaling": {
        "ERBB2",
        "GRB7",
        "MIEN1",
        "STARD3",
        "PGAP3",
        "FGFR1",
        "FGFR2",
        "EGFR",
        "SRC",
        "SHC1",
        "GRB2",
        "GAB1",
        "ERBB3",
        "ERBB4",
    },
    "PI3K-AKT-mTOR Signaling": {
        "PIK3CA",
        "PIK3CB",
        "PIK3R1",
        "PTEN",
        "AKT1",
        "AKT2",
        "MTOR",
        "TSC1",
        "TSC2",
        "RPS6KB1",
        "EIF4EBP1",
        "INPP4B",
        "PDPK1",
        "FOXO1",
        "FOXO3",
    },
    "Cell Cycle, Mitosis & DNA Replication": {
        "CDK1",
        "CDK2",
        "CDK4",
        "CDK6",
        "CCNB1",
        "CCND1",
        "CCNE1",
        "TOP2A",
        "MKI67",
        "PCNA",
        "MCM2",
        "MCM4",
        "MCM6",
        "BUB1",
        "PLK1",
        "AURKA",
        "E2F1",
        "RB1",
    },
    "DNA Damage Repair & Genome Stability": {
        "BRCA1",
        "BRCA2",
        "ATM",
        "ATR",
        "CHEK1",
        "CHEK2",
        "TP53",
        "RAD51",
        "PARP1",
        "PALB2",
        "FANCD2",
        "MSH2",
        "MLH1",
        "XRCC1",
    },
    "Epithelial-Mesenchymal & Basal/ECM Remodeling": {
        "VIM",
        "CDH1",
        "CDH2",
        "FN1",
        "ZEB1",
        "ZEB2",
        "SNAI1",
        "SNAI2",
        "TWIST1",
        "KRT5",
        "KRT14",
        "KRT17",
        "MMP2",
        "MMP9",
        "NFIB",
        "KANK1",
    },
    "Apoptosis & Stress Response": {
        "BAX",
        "BAK1",
        "BCL2",
        "BCL2L1",
        "CASP3",
        "CASP8",
        "CASP9",
        "CYCS",
        "APAF1",
        "XIAP",
        "HSP90AA1",
        "HSPA1A",
        "NFE2L2",
    },
    "Metabolic & Oxidative / Lipid Regulation": {
        "FASN",
        "ACLY",
        "ACACA",
        "SCD",
        "LDHA",
        "PKM",
        "HK1",
        "HK2",
        "G6PD",
        "PGD",
        "IDH1",
        "IDH2",
        "CPT1A",
        "PPARG",
    },
    "Immune & Antigen Processing": {
        "STAT1",
        "IRF1",
        "B2M",
        "HLA-A",
        "HLA-B",
        "TAP1",
        "TAP2",
        "PSMB8",
        "PSMB9",
        "CD274",
        "LCK",
        "ZAP70",
    },
    "RNA Processing, Splicing & Translation": {
        "SF3B1",
        "SRSF1",
        "SRSF2",
        "HNRNPA1",
        "EIF4E",
        "EIF2S1",
        "RPL5",
        "RPL11",
        "RPS6",
        "CNOT1",
        "CNOT3",
        "POLR2A",
        "POLR2E",
    },
}

#Run Fisher's exact (ORA) against the mapped background
rows = []
n_bg = len(background_genes)
n_fg = len(sig_genes)

for term, term_genes_all in PATHWAY_SETS.items():
  bg_in_term = term_genes_all & background_genes
  k_term = len(bg_in_term)
  if k_term < 3:
    continue

  fg_in_term = bg_in_term & sig_genes
  a = len(fg_in_term)  # hit & in pathway
  b = n_fg - a  # hit & not in pathway
  c = k_term - a  # non-hit & in pathway
  d = (n_bg - n_fg) - c  # non-hit & not in pathway

  odds_ratio, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
  expected = (n_fg * k_term) / n_bg if n_bg > 0 else np.nan
  enrichment_ratio = (a / expected) if (expected and expected > 0) else np.nan

  rows.append({
      "pathway": term,
      "overlap_hits": a,
      "pathway_bg_size": k_term,
      "expected_hits": round(expected, 2),
      "enrichment_ratio": round(enrichment_ratio, 2),
      "odds_ratio": round(odds_ratio, 2) if np.isfinite(odds_ratio) else np.inf,
      "pval": pval,
      "overlapping_genes": ", ".join(sorted(fg_in_term)),
  })

ora_df = pd.DataFrame(rows)
ora_df["fdr_bh"] = multipletests(ora_df["pval"], method="fdr_bh")[1]
ora_df = ora_df.sort_values(["fdr_bh", "pval"], ascending=[True, True]).reset_index(
    drop=True
)

out_dir = Path("results/stage5_enrichment")
out_dir.mkdir(parents=True, exist_ok=True)
ora_df.to_csv(out_dir / "ora_pam50_fdr05.csv", index=False)

print("\ntop Enriched Pathways (KW FDR < 0.05)")
print(
    ora_df[[
        "pathway",
        "overlap_hits",
        "pathway_bg_size",
        "enrichment_ratio",
        "pval",
        "fdr_bh",
    ]].to_string(index=False)
)

#horizontal bar plot of -log10(FDR)
plot_df = ora_df.head(10).iloc[::-1]
neg_log10_fdr = -np.log10(np.clip(plot_df["fdr_bh"].to_numpy(dtype=float), 1e-300, 1.0))

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(plot_df["pathway"], neg_log10_fdr, color="#2b6cb0", alpha=0.9)
ax.axvline(-np.log10(0.05), color="crimson", linestyle="--", linewidth=1.2, label="FDR = 0.05")
ax.set_xlabel("-log10(BH FDR)")
ax.set_title("Pathway Enrichment of PAM50-Associated Proteins (Train Split)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(out_dir / "pathway_enrichment_bar.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved Stage 5 enrichment outputs to: {out_dir}")