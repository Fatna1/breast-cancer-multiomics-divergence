import pandas as pd


def build_metadata_and_wide_proteomics(
    proteome_path: str = "./data/77_cancer_proteomes_CPTAC_itraq.csv",
    clinical_path: str = "./data/clinical_data_breast_cancer.csv"
):
    prot = pd.read_csv(proteome_path)
    clin = pd.read_csv(clinical_path)

    #Preserve RefSeq_accession_number, gene_symbol, and gene_name in prot_meta
    #the double brackets returns a pandas dataframe
    prot_meta = prot[["RefSeq_accession_number", "gene_symbol", "gene_name"]].copy()
    prot_meta["feature_label"] = (
        prot_meta["gene_symbol"].fillna("NA")
        + " ("
        + prot_meta["RefSeq_accession_number"]
        + ")"
    )

    #transpose sample columns so each row is a sample and each column is a protein feature
    sample_cols = [
        c
        for c in prot.columns
        if c not in {"RefSeq_accession_number", "gene_symbol", "gene_name"}
    ]

    expr_wide = prot[sample_cols].T.copy()
    # print(expr_wide.head())
    expr_wide.columns = prot_meta["feature_label"].tolist()
    expr_wide.index.name = "proteome_sample"
    expr_wide = expr_wide.reset_index()

    #Map sample IDs to Complete TCGA ID format (ex: BH-A18Q.02TCGA -> TCGA-BH-A18Q)
    prefix = expr_wide["proteome_sample"].str.split(".").str[0]
    is_tcga_id = prefix.str.match(r"^[A-Z0-9]{2}-[A-Z0-9]{4}$")
    expr_wide["Complete TCGA ID"] = prefix.where(is_tcga_id, None).map(
        lambda x: f"TCGA-{x}" if pd.notna(x) else None
    )

    # Put ID columns first
    id_cols = ["proteome_sample", "Complete TCGA ID"]
    feature_cols = [c for c in expr_wide.columns if c not in id_cols]
    expr_wide = expr_wide[id_cols + feature_cols]

    #Merge sample-level expression matrix with clinical data
    merged_inner = expr_wide.merge(
        clin, 
        #merge both datasets using the "Complete TCGA ID" column (the one they have in common)
        on = "Complete TCGA ID",
        how = "inner",
    )
    return prot_meta, expr_wide, merged_inner

if __name__ == "__main__":
    prot_meta, expr_wide, merged_inner = build_metadata_and_wide_proteomics()
    print(prot_meta.head())
    print(expr_wide.head())
    print(merged_inner.head())
    print(merged_inner.keys())


    #check if the merge was successful
    prot_meta_columns = set(prot_meta.columns)
    expr_wide_columns = set(expr_wide.columns)
    if prot_meta_columns.issubset(merged_inner.columns) and expr_wide_columns.issubset(merged_inner.columns):
        print("Merged successfully")
    else:
        print("something is missing")
    

