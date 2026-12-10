# `breast-cancer-multiomics-divergence`

A reproducible, leak-safe proteogenomics pipeline for measuring subtype-level and patient-level discordance between global mass-spectrometry proteomics (CPTAC/TCGA breast cancer cohort) and transcriptomic `PAM50 mRNA` / clinical receptor (`HER2`) classifications.

## Study overview

Breast cancer stratification uses transcriptomic subtyping (`PAM50 mRNA`) and clinical immunohistochemistry (`ER`, `PR`, `HER2`). Post-transcriptional regulation, protein turnover, and pathway activation can make tumor proteomes diverge from mRNA-defined subtypes. This seven-stage study uses **77 deduplicated CPTAC/TCGA breast cancer patients** and **12,500+ quantified protein isoforms** to assess how closely proteomic patterns recapitulate `PAM50 mRNA` labels and to identify discordant subtypes and individual patients.


## Cohort and leakage-prevention design

* Cohort: 77 unique patients (`18` Basal-like, `12` HER2-enriched, `23` Luminal A, `24` Luminal B) across `12,500+` protein features.
* Frozen stratified split (`80/20`):
  * The training cohort (`n = 61`) is used only for missingness thresholding, feature scaling and imputation fitting, unsupervised exploration, differential protein expression, pathway enrichment, and cross-validated model training.
  * The held-out test cohort (`n = 16`) stays untouched until the final Stage 6 evaluation and Stage 7 patient-level discordance scoring.
* Leak-safe preprocessing:
  * Retain proteins with `<= 40%` missingness, calculated on `X_train` only (`11,168 proteins retained`).
  * Apply row-wise sample median centering (`X - median(X_sample)`) to correct sample-level loading shifts.
  * Stage 4 statistical tests use observed values without imputation, avoiding distortion of rank distributions under MNAR missingness.
  * Stages 3 and 6 use median imputation, standard scaling, and within-fold ANOVA F-test feature selection (`SelectKBest(k=300)`), fit inside `scikit-learn` `Pipeline` objects.


## Seven-stage analytical pipeline and results

### Stages 1 and 2: Dataset auditing, deduplication, and stratified splitting
* The pipeline combines duplicate patient entries into 77 unique TCGA patient records and saves a reproducible stratified train/test manifest at `splits/pam50_stratified_split.json`.

### Stage 3: Exploratory unsupervised structure (`src/unsupervised_structure.py`)
* Variance distribution (train `n = 61`, `11,168` proteins): `PC1` explains **12.00%** and `PC2` explains **7.45%** (`19.44%` cumulative; `37.18%` across `PC1–PC6`), typical of high-dimensional proteomics.
* Clustering concordance: Ward hierarchical clustering (`k = 4`) had **`ARI = 0.159`** and **`NMI = 0.231`** against `PAM50 mRNA`. One cluster captured `9/14` training Basal-like tumors, while Luminal A, Luminal B, and HER2-enriched tumors showed substantial mixing.
* Outlier QC and sensitivity (`TCGA-C8-A12Z`): The analysis flagged `TCGA-C8-A12Z` (`HER2-enriched`) as a global PCA distance outlier (`PC1 = -100.25`, `PC2 = -38.01`, `pc12_dist = 107.21`). Its wider sample dynamic range (`IQR = 3.18` versus cohort median `1.58`) drove the outlier status, despite low missingness (`6.00%`). Excluding the sample (`n = 60`) slightly lowered clustering concordance (`ARI = 0.138`, `NMI = 0.206`), so it was retained as an authentic biological/technical leverage case.

### Stage 4: Differential protein expression (`src/04_differential_expression.py`)
* The analysis tested **11,168 proteins** across the 4 `PAM50 mRNA` subtypes on `X_train` with non-parametric **Kruskal-Wallis** tests and Benjamini-Hochberg FDR correction:
  * **1,184 proteins** passed at **`FDR < 0.05`** (`2,139` at `FDR < 0.10`; `1,597` at nominal `p < 0.01`).
  * Top subtype-associated proteins included `TBC1D9` (`FDR = 1.62e-04`), `GATA3` (`FDR = 9.38e-04`), `SLC9A3R1` (`FDR = 1.03e-03`), `FOXA3`, `RABEP1`, `ESR1` (`FDR = 1.03e-03`), and `AR` (`FDR = 1.03e-03`).
  * The canonical biomarkers `ESR1` (`KW = 29.91`, `FDR = 0.0010`) and `PGR` (`KW = 18.45`, `FDR = 0.0114`) separated subtypes sharply. `ERBB2` (`KW = 13.59`, `FDR = 0.0396`) showed weaker rank separation because of proteomic heterogeneity within `HER2-enriched` tumors.

### Stage 5: Functional and pathway enrichment (`src/05_pathway_enrichment.py`)
* Over-representation analysis using Fisher's exact test on **8,918 unique mapped background genes** and **948 `FDR < 0.05` hit genes** identified four significantly enriched pathways (`BH FDR < 0.05`):
  1. Estrogen and luminal transcriptional program: `13/15` genes (`8.15x` enrichment, `FDR = 1.76e-10`)
  2. Cell cycle, mitosis, and DNA replication: `8/14` genes (`5.38x` enrichment, `FDR = 1.32e-04`)
  3. Metabolic, oxidative, and lipid regulation: `5/11` genes (`4.28x` enrichment, `FDR = 0.0119`)
  4. HER2/ERBB2 and RTK downstream signaling: `4/10` genes (`3.76x` enrichment, `FDR = 0.0394`)

### Stage 6: Supervised subtype classification (`src/supervised_classify.py`)
* The leak-safe `L2-Regularized Logistic Regression` and `Random Forest` pipelines were evaluated with **5x10 Repeated Stratified Cross-Validation** (`n = 61`), then once on the **held-out test cohort (`n = 16`)**:

| Model | CV Accuracy | CV Macro-F1 | CV Macro-AUROC | Test Accuracy (`n=16`) | Test Macro-F1 | Test Macro-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg_L2** | `0.701 ± 0.106` | `0.684 ± 0.119` | `0.886` | `0.625` | `0.600` | `0.869` |
| **RandomForest** | `0.714 ± 0.105` | `0.679 ± 0.118` | `0.897` | `0.625` | `0.512` | `0.889` |

* Both classifiers ranked class probabilities well (`Macro-AUROC = 0.869–0.889` on test). Hard-threshold errors were concentrated in `HER2-enriched` tumors (`test support = 2`) and borderline `Luminal A / Luminal B` cases.

### Stage 7: Multi-omics divergence analysis (`src/multiom_diverge.py`)
* Patient-level proteomic divergence (`1 - P_true_subtype`) and prediction entropy were calculated for all **77 patients**, using out-of-fold training probabilities and held-out test predictions:

| `PAM50 mRNA` Subtype | Patients (`n`) | Mean Divergence (`1 - P_true`) | Median Divergence | Mean Entropy (bits) | `LogReg_L2` Mismatch Rate | `RandomForest` Mismatch Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HER2-enriched** | 12 | `0.550` | `0.546` | `1.175` | `41.7%` | `75.0%` |
| **Luminal A** | 23 | `0.402` | `0.279` | `0.826` | `30.4%` | `30.4%` |
| **Luminal B** | 24 | `0.401` | `0.334` | `0.974` | `29.2%` | `20.8%` |
| **Basal-like** | 18 | `0.237` | `0.141` | `0.739` | `16.7%` | `11.1%` |

* Discordance findings:
  * `HER2-enriched` had the greatest discordance between proteomic and transcriptomic subtypes. Several `PAM50 HER2-enriched` / clinical `HER2+` tumors (`TCGA-C8-A138`, `TCGA-C8-A130`, `TCGA-C8-A12T`) had strongly `Luminal B`-like proteomes (`divergence_score = 0.885–0.978`).
  * Cross-lineage proteomic shifts appeared in specific patients, including `TCGA-BH-A0C1` (`PAM50 Luminal A` $
ightarrow$ proteomic `Basal-like`, `divergence_score = 0.997`) and `TCGA-A2-A0EY` (`PAM50 Luminal B` with clinical `HER2+` status $
ightarrow$ proteomic `HER2-enriched`, `divergence_score = 0.904`).
  * The Stage 3 outlier `TCGA-C8-A12Z` was highly concordant in supervised subtype space despite its extreme global PCA distance (`PAM50 HER2-enriched`, clinical `HER2+`, proteomic `P(HER2-enriched) = 0.831`, `divergence_score = 0.169`).

---

## Repository structure

```text
breast-cancer-multiomics-divergence/
├── data/
    └── cptac_breast_cancer_dedup_77patients.csv     # Deduplicated 77-patient proteomic & clinical table
├── splits/
│   └── pam50_stratified_split.json              # Locked 80/20 stratified train/test patient IDs
├── src/                                         
│   ├── differential_expression.py              
│   ├── multiom_diverge.py                       
│   ├── pathway_enrich.py                        
│   ├── stratify_split_01.py                      
│   ├── stratify_split_02.py                      
|   ├── supervised_classify.py                    
|   └── unsupervised_structure.py                 
└── results/
    ├── stage3_unsupervised/
    │   ├── train_pca_clusters.csv
    │   ├── pca_train_overview.png
    │   └── sample_correlation_heatmap.png
    ├── stage4_dpe/
    │   ├── dpe_pam50_train.csv
    │   └── top30_dpe_heatmap.png
    ├── stage5_enrichment/
    │   ├── ora_pam50_fdr05.csv
    │   └── pathway_enrichment_bar.png
    ├── stage6_classification/
    │   ├── cv_performance_summary.csv
    │   ├── test_performance_summary.csv
    │   ├── train_oof_probabilities.csv
    │   ├── test_predictions.csv
    │   ├── top_features_logreg_l2.csv
    │   ├── top_features_randomforest.csv
    │   └── test_confusion_matrices.png
    └── stage7_divergence/
        ├── patient_multiomics_divergence.csv
        ├── subtype_divergence_summary.csv
        └── multiomics_divergence_overview.png
```
