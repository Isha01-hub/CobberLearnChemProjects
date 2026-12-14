from pathlib import Path
import time
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier

# ==========================================
# 1. CONFIGURATION
# ==========================================

START = time.time()
SEED = 42
CUTOFF = 0.50

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Results_v2"

DATA = OUTPUT / "modeling_dataset.csv"

TARGET = "HIT CALL_BLA_Ratio"
FP = "Morgan_Fingerprint"

df = pd.read_csv(DATA, dtype=str)

# ==========================================
# 2. PREPARE FEATURES AND LABELS
# ==========================================

fingerprints = df[FP].tolist()

X = np.frombuffer(
    "".join(fingerprints).encode("ascii"),
    dtype=np.uint8
) - ord("0")

X = X.reshape(-1, 2048).astype(np.float32)

y = (
    df[TARGET].str.lower() == "active"
).astype(int).to_numpy()

# Group identical fingerprints together.
# This also groups structures producing
# identical model input representations.

groups = np.array(fingerprints)

print("\n===== MODELING DATASET =====")
print("Records:", len(y))
print("Features:", X.shape[1])
print("Active:", y.sum())
print("Inactive:", len(y) - y.sum())

# ==========================================
# 3. STRATIFIED GROUPED 80/20 SPLIT
# ==========================================

outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

train_idx, test_idx = next(
    outer_split.split(X, y, groups)
)

X_train = X[train_idx]
y_train = y[train_idx]
g_train = groups[train_idx]

X_test = X[test_idx]
y_test = y[test_idx]

assert not (
    set(groups[train_idx])
    & set(groups[test_idx])
)

print("\n===== DATA SPLIT =====")

print(
    f"Training: {len(y_train)} | "
    f"Active: {y_train.sum()} | "
    f"Active fraction: {y_train.mean():.4f}"
)

print(
    f"Testing: {len(y_test)} | "
    f"Active: {y_test.sum()} | "
    f"Active fraction: {y_test.mean():.4f}"
)

print("Fingerprint leakage: None")

df["Data_Split"] = "Training"
df.loc[test_idx, "Data_Split"] = "Testing"

df.to_csv(
    OUTPUT / "dataset_with_splits.csv",
    index=False
)

# ==========================================
# 4. DEFINE CLASSIFIERS
# ==========================================

models = {
    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=150,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED
    ),

    "RBF SVM": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        probability=False,
        cache_size=1000,
        random_state=SEED
    ),

    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=4,
        random_state=SEED
    )
}


def configure_model(model, labels):
    model = clone(model)

    if isinstance(model, XGBClassifier):
        negatives = np.sum(labels == 0)
        positives = np.sum(labels == 1)

        model.set_params(
            scale_pos_weight=negatives / positives
        )

    return model


def activity_scores(model, features):
    if isinstance(model, SVC):
        return model.decision_function(features)

    return model.predict_proba(features)[:, 1]


def classify_scores(model, scores):
    threshold = (
        0.0 if isinstance(model, SVC)
        else CUTOFF
    )

    return (scores >= threshold).astype(int)


# ==========================================
# 5. PERFORMANCE METRICS
# ==========================================

def calculate_metrics(labels, predictions, scores):

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(
            labels, predictions
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            labels, predictions
        ),

        "Precision": precision_score(
            labels, predictions, zero_division=0
        ),

        "Recall": recall_score(
            labels, predictions, zero_division=0
        ),

        "Specificity": tn / (tn + fp),

        "F1": f1_score(
            labels, predictions, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(labels, scores),

        "Average_Precision": average_precision_score(
            labels, scores
        ),

        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn)
    }


# ==========================================
# 6. FIVE-FOLD CROSS-VALIDATION
# ==========================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

# Identical folds for every classifier
folds = list(
    cv.split(X_train, y_train, g_train)
)

cv_rows = []

for name, estimator in models.items():

    model_start = time.time()

    print(
        f"\n===== TRAINING {name} =====",
        flush=True
    )

    for fold, (tr, va) in enumerate(folds, 1):

        assert not (
            set(g_train[tr]) & set(g_train[va])
        )

        model = configure_model(
            estimator, y_train[tr]
        )

        model.fit(
            X_train[tr], y_train[tr]
        )

        scores = activity_scores(
            model, X_train[va]
        )

        predictions = classify_scores(
            model, scores
        )

        metrics = calculate_metrics(
            y_train[va],
            predictions,
            scores
        )

        cv_rows.append({
            "Model": name,
            "Fold": fold,
            **metrics
        })

        print(
            f"Fold {fold}/5 | "
            f"AP={metrics['Average_Precision']:.4f} | "
            f"Precision={metrics['Precision']:.4f} | "
            f"Recall={metrics['Recall']:.4f}",
            flush=True
        )

        # Save progress after each fold
        pd.DataFrame(cv_rows).to_csv(
            OUTPUT / "cv_fold_results.csv",
            index=False
        )

    print(
        f"Completed in "
        f"{time.time() - model_start:.1f} seconds",
        flush=True
    )

# ==========================================
# 7. CROSS-VALIDATION SUMMARY
# ==========================================

cv_df = pd.DataFrame(cv_rows)

metric_columns = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "Average_Precision"
]

summary = (
    cv_df.groupby("Model")[metric_columns]
    .mean()
    .sort_values(
        "Average_Precision",
        ascending=False
    )
)

std = cv_df.groupby("Model")[metric_columns].std()

summary["AP_SD"] = std["Average_Precision"]

summary.to_csv(
    OUTPUT / "cv_model_comparison.csv"
)

std.to_csv(
    OUTPUT / "cv_standard_deviations.csv"
)

print("\n===== CROSS-VALIDATION RESULTS =====")

print(
    summary.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)

# Select using validation performance only

ranked = summary.drop(
    index="Majority Baseline"
)

best_name = ranked.index[0]
runner_up = ranked.index[1]

print("\n===== MODEL SELECTION =====")
print("Selected model:", best_name)
print("Closest competitor:", runner_up)

# ==========================================
# 8. FINAL HOLDOUT EVALUATION
# ==========================================

test_rows = []
saved_scores = {}

for name in ["Majority Baseline", best_name]:

    model = configure_model(
        models[name], y_train
    )

    model.fit(X_train, y_train)

    scores = activity_scores(
        model, X_test
    )

    predictions = classify_scores(
        model, scores
    )

    metrics = calculate_metrics(
        y_test,
        predictions,
        scores
    )

    threshold = (
        0.0 if isinstance(model, SVC)
        else CUTOFF
    )

    test_rows.append({
        "Model": name,
        "Cutoff": threshold,
        **metrics
    })

    saved_scores[name] = scores

    print(f"\n===== HOLDOUT: {name} =====")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    cm_percent = (
        cm / cm.sum(axis=1, keepdims=True)
    ) * 100

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Inactive", "Active"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        include_values=False
    )

    for i in range(2):
        for j in range(2):

            color = (
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )

            ax.text(
                j, i,
                f"{cm[i, j]}\n"
                f"({cm_percent[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=13
            )

    ax.set_title(
        f"Holdout Confusion Matrix\n{name}"
    )

    fig.tight_layout()

    safe_name = name.replace(" ", "_")

    fig.savefig(
        OUTPUT / f"confusion_{safe_name}.png",
        dpi=300
    )

    plt.close(fig)

    # Save selected trained model
    if name == best_name:

        joblib.dump(
            model,
            OUTPUT / "selected_model.joblib"
        )

        metadata = {
            "model_name": name,
            "assay": "Tox21 ERalpha BLA antagonist ratio",
            "target": TARGET,
            "fingerprint_radius": 2,
            "fingerprint_bits": 2048,
            "cutoff": threshold,
            "random_seed": SEED,
            "score_type": (
                "decision_function"
                if isinstance(model, SVC)
                else "predict_proba"
            ),
            "training_records": len(y_train),
            "testing_records": len(y_test)
        }

        with open(
            OUTPUT / "model_metadata.json",
            "w"
        ) as f:
            json.dump(metadata, f, indent=4)

        predictions_df = df.iloc[test_idx].copy()

        predictions_df["Actual"] = y_test
        predictions_df["Predicted"] = predictions
        predictions_df["Activity_Score"] = scores

        predictions_df.to_csv(
            OUTPUT / "holdout_predictions.csv",
            index=False
        )

test_df = pd.DataFrame(test_rows)

test_df.to_csv(
    OUTPUT / "holdout_metrics.csv",
    index=False
)

# ==========================================
# 9. PRECISION-RECALL CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

for name, scores in saved_scores.items():

    precision, recall, _ = precision_recall_curve(
        y_test, scores
    )

    ap = average_precision_score(
        y_test, scores
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.3f})"
    )

ax.axhline(
    y_test.mean(),
    linestyle="--",
    color="gray",
    label="Positive prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Holdout Precision-Recall Curve")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "precision_recall_curve.png",
    dpi=300
)

plt.close(fig)

# ==========================================
# 10. MODEL COMPARISON FIGURE
# ==========================================

plot_data = summary.sort_values(
    "Average_Precision"
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    plot_data.index,
    plot_data["Average_Precision"],
    xerr=plot_data["AP_SD"],
    capsize=3
)

ax.set_xlabel("Mean Average Precision")
ax.set_title("Five-Fold Cross-Validation")
ax.set_xlim(0, 1)

fig.tight_layout()

fig.savefig(
    OUTPUT / "model_comparison.png",
    dpi=300
)

plt.close(fig)

print("\n===== ANALYSIS COMPLETE =====")
print("Selected model:", best_name)
print("Results saved to:", OUTPUT)
print(
    f"Total runtime: "
    f"{(time.time() - START) / 60:.2f} minutes"
)
