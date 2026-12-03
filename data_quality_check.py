import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import kurtosis, skew


# my_data = pd.read_csv("./data/full_dataset.csv")

# print(my_data.isnull)
# print(my_data.isna)

# #check the median, mean and mode across the dataset
# for c in my_data.columns[3:]:
#     print("the column", c, my_data[c].median())

# my_data.plot()

prot = pd.read_csv("./data/77_cancer_proteomes_CPTAC_itraq.csv")

sample_columns = [
    c
    for c in prot.columns
    #we remove the three annotation columns, keep only the numerical sample columns
    if c not in {"RefSeq_accession_number" , "gene_symbol" , "gene_name"}
]

my_sample_data = prot[sample_columns]

#Analyse the global scale and distribution
#convert the sample columns to 2d arrays
vals = my_sample_data.to_numpy().ravel()
vals = vals[~np.isnan(vals)]

#calculate data samples percentiles
q1, q25, q50, q75, q99 = np.percentile(vals, [1, 25, 50, 75, 99])

print(f"non missing values:{len(vals): }")
print(f"{vals.min(): } / {vals.max()}")
print(
    f" Negative values, Positive values, Zeros"
    f"{(vals < 0).mean()*100:}%, {(vals > 0).mean()*100:}%, {(vals == 0).mean()*100}%")
print(f"Mean: {vals.mean()}")
print(f"standard deviation: {vals.std(ddof = 1)}")
print(f"Skewness: {skew(vals)}")

#Sample level location and spread check
sample_summary = pd.DataFrame({
    "non_na_count": my_sample_data.count(axis = 0),
    "mean": my_sample_data.mean(axis = 0), 
    "std": my_sample_data.std(axis = 0),
    "median": my_sample_data.median(axis = 0),
    "iqr": my_sample_data.quantile(0.75, axis = 0) - my_sample_data.quantile(0.25, axis = 0),
})

print(sample_summary[["mean", "std", "median", "iqr"]].describe())

print("\nLowest 3 sample medians (potential baseline shifts):")
print(sample_summary.sort_values("median").head(3)[["median", "iqr", "std"]].round(4))

print("\nHighest 3 sample medians:")
print(sample_summary.sort_values("median").tail(3)[["median", "iqr", "std"]].round(4))

print("\nLowest 3 sample medians (potential baseline shifts):")
print(sample_summary.sort_values("median").head(3)[["median", "iqr", "std"]].round(4))

print("\nHighest 3 sample medians:")
print(sample_summary.sort_values("median").tail(3)[["median", "iqr", "std"]].round(4))


#protein level varibility check
sample_summary = pd.DataFrame({
    "non_na_count": my_sample_data.count(axis=0),
    "mean": my_sample_data.mean(axis=0),
    "std": my_sample_data.std(axis=0),
    "median": my_sample_data.median(axis=0),
    "iqr": my_sample_data.quantile(0.75, axis=0) - my_sample_data.quantile(0.25, axis=0),
})


print(sample_summary[["mean", "std", "median", "iqr"]].describe())

print("\nLowest 3 sample medians (potential baseline shifts):")
print(sample_summary.sort_values("median").head(3)[["median", "iqr", "std"]])

print("\nHighest 3 sample medians:")
print(sample_summary.sort_values("median").tail(3)[["median", "iqr", "std"]])


#visual check
fig, axes = plt.subplots(1, 2, figsize= (12, 5))
axes[0].hist(vals, bins=80, color="steelblue", edgecolor="none", alpha=0.85)
axes[0].axvline(q50, color="crimson", linestyle="--", linewidth=1.5, label=f"Median ({q50:.2f})")
axes[0].set_title("Global Proteome Abundance Distribution")
axes[0].set_xlabel("Abundance Estimate")
axes[0].set_ylabel("Count of Measurements")
axes[0].legend()

axes[1].boxplot(
    [sample_summary["median"], sample_summary["iqr"]],
    tick_labels=["Sample Medians", "Sample IQRs"],
)
axes[1].set_title("Across-Sample Baseline & Spread")
axes[1].set_ylabel("Value")

plt.tight_layout()
plt.show()
