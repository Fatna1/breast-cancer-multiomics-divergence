import pandas as pd


data = pd.read_csv("./data/full_dataset.csv")

# # print(ds.head())
# # print(ds.info())
# # print(ds.keys)

# ds2 = pd.read_csv("./data/PAM50_proteins.csv")
# ds3 = pd.read_csv("./data/77_cancer_proteomes_CPTAC_itraq.csv")

# # print(ds2.head())
# # print(ds2.info())
# # print(ds2.describe())
# # print(ds2.shape)

# #check how many null values in there
# # print(ds2.isna().values.any())
# # print(data.isna().values.any())
# print(ds3.isna().sum())
# print(ds3.keys())
# #print(data.isna().sum())

print(data.duplicated(subset = "Complete TCGA ID", keep = False))