# import pandas as pd

# #proteomics dataset
# # ds1 = pd.read_csv("./data/77_cancer_proteomes_CPTAC_itraq.csv")
# # #make a copy of the dataset
# # cancer_proteom_data_ds = ds1.copy()
# # #cinical dataset
# # ds2 = pd.read_csv("./data/clinical_data_breast_cancer.csv")

# # print(cancer_proteom_data_ds.keys())
# # #transpose the dataset of proteomics, because the columns there are represented by the core identifier
# # cancer_proteom_data_ds  = ds1.T
# # cancer_proteom_data_ds.index.name = "sampleID"
# # cancer_proteom_data_ds = cancer_proteom_data_ds.reset_index()


# # #after transposing the dataset, the original columns were transposed as well, so i will transpose those columns as well
# # #print(cancer_proteom_data_ds.head())
# # #transpose gene_symbol, gene_name, RefSeq_accession_number columns
# # cancer_proteom_data_ds_copy = cancer_proteom_data_ds.copy()

# # # Use the first column as row labels

# # print(cancer_proteom_data_ds_copy.keys())

# # #print(cancer_proteom_data_ds_copy["sampleID"])

# # #Remove the part that comes right after the "."

# #there is a solution which is we remove the three columns, we transpose the dataframe then we add join them with the those dropped columns
# # columns_to_be_dropped = ["RefSeq_accession_number","gene_symbol","gene_name"]
# # columns_to_be_dropped_copy = columns_to_be_dropped.copy()
# # new_dataset = cancer_proteom_data_ds.drop(columns = columns_to_be_dropped)

# # new_cancer_proteomics_ds = new_dataset.T
# # new_cancer_proteomics_ds.index.name = "sampleID"


# # print(new_cancer_proteomics_ds.head())
# #combine the three original columns with the current dataframe
# # full_protein_ds = new_cancer_proteomics_ds.join(columns_to_be_dropped_copy)

# # print(full_protein_ds.head())

# # prot_T = ds1.set_index(["RefSeq_accession_number","gene_symbol","gene_name"])
# # prot_T.index.name = "Proteomics_ID"
# # prot_T = prot_T.reset_index()

# # print(prot_T.keys())




# prot = pd.read_csv("./data/77_cancer_proteomes_CPTAC_itraq.csv")
# clin = pd.read_csv("./data/clinical_data_breast_cancer.csv")

# # 1. Use RefSeq_accession_number as unique feature ID (keep a lookup table for gene_symbol/gene_name)
# prot_meta = prot[["RefSeq_accession_number", "gene_symbol", "gene_name"]].drop_duplicates()

# sample_cols = prot.columns[3:]
# expr_wide = (
#     prot.set_index("RefSeq_accession_number")[sample_cols]
#     .T  # rows = proteome sample columns, cols = RefSeq_accession_number
#     .reset_index()
#     .rename(columns={"index": "proteome_sample"})
# )

# print(expr_wide.head())

# # 2. Extract TCGA patient ID where applicable
# prefix = expr_wide["proteome_sample"].str.split(".").str[0]
# expr_wide["TCGA_ID"] = prefix.where(
#     ~prefix.str.match(r"^[A-Z0-9]{2}-[A-Z0-9]{4}$"),
#     "TCGA-" + prefix,
# )

# # 3. Merge with clinical data (left join keeps all proteome samples; inner join keeps matched TCGA patients)
# merged = expr_wide.merge(
#     clin,
#     left_on="TCGA_ID",
#     right_on="Complete TCGA ID",
#     how="inner",
# )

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

    # 2. Transpose sample columns so each row is a sample and each column is a protein feature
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
    # prot_meta.to_csv("protein_feature_metadata.csv", index=False)
    # expr_wide.to_csv("transposed_proteomics_wide.csv", index=False)
    #merged_inner.to_csv("./data/full_dataset.csv", index = False)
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
    """the output is going to be something is missing because the original 
    prot_meta when added to the expr_wide the four columns in it are no longer column header"""
   

