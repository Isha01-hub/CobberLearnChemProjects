from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class MajorityBaseline(BaseEstimator, ClassifierMixin):

  def fit(self, X, y):
    vals, counts = np.unique(y, return_counts=True)
    self.majority_class_ = int(vals[np.argmax(counts)])
    self.classes_ = np.array([0, 1])
    return self

  def predict(self, X):
    return np.full(len(X), self.majority_class_, dtype=int)

  def predict_proba(self, X):
    probs = np.zeros((len(X), 2), dtype=float)
    probs[:, self.majority_class_] = 1.0
    return probs


here = Path(__file__).resolve().parent
search_roots = [
    here,
    Path.home() / "Downloads",
    Path.home() / "Desktop",
    Path.home() / "Documents",
]

csv_path = None
for root in search_roots:
  if root.exists():
    matches = list(root.rglob("Master_BLA_8000*.csv"))
    if matches:
      csv_path = matches[0]
      break

if csv_path is None:
  raise FileNotFoundError("Could not find Master_BLA_8000*.csv.")

df = pd.read_csv(csv_path, dtype=object)
target_col = "HIT CALL_BLA_Ratio"
fp_col = "Morgan_Fingerprint"

non_null_fp = df[fp_col].dropna().astype(str).str.strip()
fp_len = int(non_null_fp.str.len().mode()[0])


def is_valid_bits(val):
  if pd.isna(val):
    return False
  s = str(val).strip()
  return len(s) == fp_len and set(s) <= {"0", "1"}


mask = df[fp_col].apply(is_valid_bits) & df[target_col].notna()
sub = df.loc[mask].copy().reset_index(drop=True)
fp_list = sub[fp_col].astype(str).str.strip().tolist()

X = np.frombuffer("".join(fp_list).encode("ascii"), dtype=np.uint8) - ord("0")
X = X.reshape(len(fp_list), fp_len).astype(np.float32)
y = (
    (sub[target_col].astype(str).str.strip().str.lower() == "active")
    .astype(int)
    .to_numpy()
)
groups = np.array(fp_list)

# 80/20 split keeping identical fingerprints grouped together
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print(
    f"Grouped 80/20 split -> Train: {len(y_train)} (Active={y_train.sum()},"
    f" {y_train.mean():.3f}) | Test: {len(y_test)} (Active={y_test.sum()},"
    f" {y_test.mean():.3f})\n"
)

models = {
    "Majority Baseline": MajorityBaseline(),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "SVM (SVC RBF)": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=42,
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "kNN (k=7)": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
}

sgkf = StratifiedGroupKFold(n_splits=5)
cv_rows = []

for name, clf in models.items():
  rocs, prs, precs, recs, f1s = [], [], [], [], []
  for tr_i, va_i in sgkf.split(X_train, y_train, groups=g_train):
    clf.fit(X_train[tr_i], y_train[tr_i])
    proba = clf.predict_proba(X_train[va_i])[:, 1]
    pred = clf.predict(X_train[va_i])
    y_va = y_train[va_i]
    rocs.append(roc_auc_score(y_va, proba) if len(np.unique(y_va)) > 1 else np.nan)
    prs.append(average_precision_score(y_va, proba))
    precs.append(precision_score(y_va, pred, zero_division=0))
    recs.append(recall_score(y_va, pred, zero_division=0))
    f1s.append(f1_score(y_va, pred, zero_division=0))
  cv_rows.append({
      "Model": name,
      "CV_ROC_AUC": np.nanmean(rocs),
      "CV_PR_AUC": np.mean(prs),
      "CV_Prec": np.mean(precs),
      "CV_Rec": np.mean(recs),
      "CV_F1": np.mean(f1s),
  })

cv_df = pd.DataFrame(cv_rows)
print("=== 5-Fold StratifiedGroupKFold CV on 80% Train ===")
print(cv_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# Evaluate top candidate (SVM SVC RBF) and baseline once on held-out 20% test set
cutoff = 0.50
for eval_name in ["Majority Baseline", "SVM (SVC RBF)", "Random Forest"]:
  clf = models[eval_name]
  clf.fit(X_train, y_train)
  proba_t = clf.predict_proba(X_test)[:, 1]
  pred_t = (proba_t >= cutoff).astype(int)
  tn, fp, fn, tp = confusion_matrix(y_test, pred_t, labels=[0, 1]).ravel()
  acc = accuracy_score(y_test, pred_t)
  bal_acc = balanced_accuracy_score(y_test, pred_t)
  prec = precision_score(y_test, pred_t, zero_division=0)
  rec = recall_score(y_test, pred_t, zero_division=0)
  spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
  f1 = f1_score(y_test, pred_t, zero_division=0)
  roc = roc_auc_score(y_test, proba_t) if len(np.unique(y_test)) > 1 else np.nan
  pr_auc = average_precision_score(y_test, proba_t)
  print(f"\n=== Held-Out 20% Test ({eval_name}, cutoff={cutoff:.2f}) ===")
  print(
      f"Acc={acc:.4f} | BalAcc={bal_acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f}"
      f" | Spec={spec:.4f} | F1={f1:.4f} | ROC={roc:.4f} | PR-AUC={pr_auc:.4f}"
  )
  print(
      f"TP (Actives found)={tp} | FN (Actives missed)={fn} | FP (False"
      f" alarms)={fp} | TN={tn}"
  )

# Save PR curve on held-out test set for SVM (SVC RBF) vs Random Forest
plt.figure(figsize=(6, 4.5))
for plot_name in ["SVM (SVC RBF)", "Random Forest"]:
  clf = models[plot_name]
  clf.fit(X_train, y_train)
  p_scores = clf.predict_proba(X_test)[:, 1]
  p_curve, r_curve, _ = precision_recall_curve(y_test, p_scores)
  ap = average_precision_score(y_test, p_scores)
  plt.plot(r_curve, p_curve, label=f"{plot_name} (AP={ap:.3f})")

plt.xlabel("Recall (Active)")
plt.ylabel("Precision (Active)")
plt.title("Held-Out 20% Precision-Recall Curve (HIT CALL_BLA_Ratio)")
plt.legend()
plt.tight_layout()
out_img = here / "pr_curve_test.png"
plt.savefig(out_img, dpi=200)
print(f"\nSaved PR curve figure to: {out_img}")
