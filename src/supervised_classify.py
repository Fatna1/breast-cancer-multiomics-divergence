import json
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, StandardScaler

#load deduplicated cohort and frozen split manifest
dataset = pd.read_csv("./data/cptac_breast_cancer_dedup_77patients.csv")
with open("./splits/pam50_stratified_split.json") as f:
  split = json.load(f)

prot_cols = [c for c in dataset.columns if re.search(r"\([A-Z]{2}_[0-9]+\)$", str(c))]

train_df = (
    dataset[dataset["Complete TCGA ID"].isin(split["train_ids"])]
    .copy()
    .reset_index(drop=True)
)
test_df = (
    dataset[dataset["Complete TCGA ID"].isin(split["test_ids"])]
    .copy()
    .reset_index(drop=True)
)

X_train = train_df[prot_cols].copy()
y_train = train_df["PAM50 mRNA"].astype(str).to_numpy()
ids_train = train_df["Complete TCGA ID"].astype(str).to_numpy()

X_test = test_df[prot_cols].copy()
y_test = test_df["PAM50 mRNA"].astype(str).to_numpy()
ids_test = test_df["Complete TCGA ID"].astype(str).to_numpy()

classes = sorted(np.unique(y_train))


class MissingnessFilter(BaseEstimator, TransformerMixin):

  def __init__(self, max_miss_rate=0.40):
    self.max_miss_rate = max_miss_rate

  def fit(self, X, y=None):
    miss_rates = pd.DataFrame(X).isna().mean(axis=0)
    self.keep_mask_ = (miss_rates <= self.max_miss_rate).values
    if hasattr(X, "columns"):
      self.kept_features_ = np.asarray(X.columns)[self.keep_mask_]
    else:
      self.kept_features_ = np.arange(self.keep_mask_.shape[0])[self.keep_mask_]
    return self

  def transform(self, X):
    return np.asarray(X, dtype=float)[:, self.keep_mask_]


class SampleMedianCenterer(BaseEstimator, TransformerMixin):

  def fit(self, X, y=None):
    return self

  def transform(self, X):
    arr = np.asarray(X, dtype=float)
    return arr - np.nanmedian(arr, axis=1, keepdims=True)


def build_pipeline(clf, k_best=300):
  return Pipeline([
      ("miss_filter", MissingnessFilter(max_miss_rate=0.40)),
      ("sample_center", SampleMedianCenterer()),
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
      ("select", SelectKBest(score_func=f_classif, k=k_best)),
      ("clf", clf),
  ])


models = {
    "LogReg_L2": build_pipeline(
        LogisticRegression(
            C=0.1,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        k_best=300,
    ),
    "RandomForest": build_pipeline(
        RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        k_best=300,
    ),
}

out_dir = Path("results/stage6_classification")
out_dir.mkdir(parents=True, exist_ok=True)

#Repeated Stratified 5-Fold CV on Training Split (n=61)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
lb = LabelBinarizer().fit(classes)

cv_summary_rows = []
test_summary_rows = []
oof_probs_store = {}
test_probs_store = {}

for name, pipe in models.items():
  fold_acc, fold_bal_acc, fold_f1, fold_auc = [], [], [], []
  oof_prob_accum = np.zeros((len(X_train), len(classes)), dtype=float)
  oof_counts = np.zeros(len(X_train), dtype=float)

  for tr_idx, va_idx in rskf.split(X_train, y_train):
    m = clone(pipe)
    m.fit(X_train.iloc[tr_idx], y_train[tr_idx])
    preds = m.predict(X_train.iloc[va_idx])
    probs = m.predict_proba(X_train.iloc[va_idx])

    # Align probability columns to sorted `classes`
    model_classes = list(m.named_steps["clf"].classes_)
    col_order = [model_classes.index(c) for c in classes]
    probs = probs[:, col_order]

    oof_prob_accum[va_idx] += probs
    oof_counts[va_idx] += 1.0

    fold_acc.append(accuracy_score(y_train[va_idx], preds))
    fold_bal_acc.append(balanced_accuracy_score(y_train[va_idx], preds))
    fold_f1.append(f1_score(y_train[va_idx], preds, average="macro"))
    try:
      y_va_bin = lb.transform(y_train[va_idx])
      fold_auc.append(
          roc_auc_score(y_va_bin, probs, average="macro", multi_class="ovr")
      )
    except ValueError:
      pass

  oof_probs = oof_prob_accum / oof_counts[:, None]
  oof_preds = np.array([classes[i] for i in np.argmax(oof_probs, axis=1)])
  oof_probs_store[name] = oof_probs

  cv_summary_rows.append({
      "model": name,
      "cv_accuracy_mean": np.mean(fold_acc),
      "cv_accuracy_sd": np.std(fold_acc),
      "cv_bal_acc_mean": np.mean(fold_bal_acc),
      "cv_macro_f1_mean": np.mean(fold_f1),
      "cv_macro_f1_sd": np.std(fold_f1),
      "cv_macro_auroc_mean": np.mean(fold_auc) if fold_auc else np.nan,
      "oof_pooled_macro_f1": f1_score(y_train, oof_preds, average="macro"),
  })

  # 3. Fit once on full X_train and evaluate on held-out X_test (n=16)
  final_model = clone(pipe)
  final_model.fit(X_train, y_train)
  test_preds = final_model.predict(X_test)
  test_probs = final_model.predict_proba(X_test)
  model_classes = list(final_model.named_steps["clf"].classes_)
  test_probs = test_probs[:, [model_classes.index(c) for c in classes]]
  test_probs_store[name] = test_probs

  y_test_bin = lb.transform(y_test)
  test_auc = roc_auc_score(
      y_test_bin, test_probs, average="macro", multi_class="ovr"
  )

  test_summary_rows.append({
      "model": name,
      "test_accuracy": accuracy_score(y_test, test_preds),
      "test_bal_acc": balanced_accuracy_score(y_test, test_preds),
      "test_macro_f1": f1_score(y_test, test_preds, average="macro"),
      "test_macro_auroc": test_auc,
  })

  print(f"\n=== {name} — Held-Out Test Classification Report (n={len(X_test)}) ===")
  print(classification_report(y_test, test_preds, digits=3, zero_division=0))

  # Extract top selected features from full-train fit
  kept_feats = final_model.named_steps["miss_filter"].kept_features_
  sel_mask = final_model.named_steps["select"].get_support()
  selected_prots = kept_feats[sel_mask]
  f_scores = final_model.named_steps["select"].scores_[sel_mask]

  feat_df = pd.DataFrame({
      "protein": selected_prots,
      "anova_f_score": f_scores,
  })
  if name == "LogReg_L2":
    coef_l2 = np.linalg.norm(final_model.named_steps["clf"].coef_, axis=0)
    feat_df["coef_l2_norm"] = coef_l2
    feat_df = feat_df.sort_values("coef_l2_norm", ascending=False)
  else:
    feat_df["rf_importance"] = final_model.named_steps["clf"].feature_importances_
    feat_df = feat_df.sort_values("rf_importance", ascending=False)

  feat_df.to_csv(out_dir / f"top_features_{name.lower()}.csv", index=False)

cv_df = pd.DataFrame(cv_summary_rows)
test_df_res = pd.DataFrame(test_summary_rows)
cv_df.to_csv(out_dir / "cv_performance_summary.csv", index=False)
test_df_res.to_csv(out_dir / "test_performance_summary.csv", index=False)

print("\n=== Repeated 5x10 Stratified CV Summary (Train n=61) ===")
print(cv_df.round(3).to_string(index=False))

print("\n=== Held-Out Test Performance Summary (Test n=16) ===")
print(test_df_res.round(3).to_string(index=False))

# 4. Save OOF training probabilities and held-out test probabilities for Stage 7
oof_out = pd.DataFrame({
    "Complete TCGA ID": ids_train,
    "split": "train_oof",
    "PAM50 mRNA": y_train,
})
test_out = pd.DataFrame({
    "Complete TCGA ID": ids_test,
    "split": "test_holdout",
    "PAM50 mRNA": y_test,
})

for name in models:
  for idx_c, c in enumerate(classes):
    tag = c.lower().replace(" ", "_").replace("-", "_")
    oof_out[f"{name}_prob_{tag}"] = oof_probs_store[name][:, idx_c]
    test_out[f"{name}_prob_{tag}"] = test_probs_store[name][:, idx_c]
  oof_out[f"{name}_pred"] = [
      classes[i] for i in np.argmax(oof_probs_store[name], axis=1)
  ]
  test_out[f"{name}_pred"] = [
      classes[i] for i in np.argmax(test_probs_store[name], axis=1)
  ]

oof_out.to_csv(out_dir / "train_oof_probabilities.csv", index=False)
test_out.to_csv(out_dir / "test_predictions.csv", index=False)

# 5. Plot side-by-side held-out test confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name in zip(axes, models.keys()):
  cm = confusion_matrix(y_test, test_out[f"{name}_pred"], labels=classes)
  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
  disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
  ax.set_title(f"{name} (Test n={len(X_test)})")

plt.tight_layout()
plt.savefig(out_dir / "test_confusion_matrices.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved Stage 6 models, predictions, and figures to: {out_dir}")