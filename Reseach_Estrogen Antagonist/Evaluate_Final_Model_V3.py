
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

START = time.time()

HERE = Path(__file__).resolve().parent

SOURCE = HERE / "Results_v2"
OUTPUT = HERE / "Results_v3"

FINAL = OUTPUT / "Final_Model"

FINAL.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
FP_SIZE = 2048
FP_RADIUS = 2

TARGET = "HIT CALL_BLA_Ratio"
FP = "Morgan_Fingerprint"

MODEL_NAME = "RBF SVM"

# Locked using development data only.
OPTIMIZED_CUTOFF = -0.5992929570030026

ORIGINAL_CUTOFF = 0.0
BASELINE_CUTOFF = 0.5

# ==========================================
# 2. VERIFY SELECTED CONFIGURATION
# ==========================================

selection = pd.read_csv(
    OUTPUT / "optimized_threshold_metrics.csv"
)

selection = selection.sort_values(
    ["F2", "Recall", "Precision"],
    ascending=False
)

selected = selection.iloc[0]

if selected["Model"] != MODEL_NAME:

    raise ValueError(
        "Selected model does not match "
        "the locked configuration."
    )

if not np.isclose(
    float(selected["Cutoff"]),
    OPTIMIZED_CUTOFF,
    rtol=0,
    atol=1e-12
):

    raise ValueError(
        "Saved cutoff does not match "
        "the locked threshold."
    )

print("\n===== LOCKED MODEL CONFIGURATION =====")

print("Model:", MODEL_NAME)
print("Original cutoff:", ORIGINAL_CUTOFF)
print("Optimized cutoff:", OPTIMIZED_CUTOFF)
print("Development F2:", selected["F2"])
print("Development recall:", selected["Recall"])
print("Development precision:", selected["Precision"])

# ==========================================
# 3. LOAD ORIGINAL DATA PARTITION
# ==========================================

df = pd.read_csv(
    SOURCE / "dataset_with_splits.csv",
    dtype=str
)

required_columns = [
    "DTXSID",
    TARGET,
    FP,
    "Data_Split"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

if set(df["Data_Split"]) != {
    "Training", "Testing"
}:

    raise ValueError(
        "Unexpected partition labels."
    )

if not df[TARGET].isin(
    ["active", "inactive"]
).all():

    raise ValueError(
        "Invalid target labels."
    )

development = df.loc[
    df["Data_Split"] == "Training"
].copy()

holdout = df.loc[
    df["Data_Split"] == "Testing"
].copy()

development.reset_index(
    drop=True,
    inplace=True
)

holdout.reset_index(
    drop=True,
    inplace=True
)

assert len(df) == 7873
assert len(development) == 6299
assert len(holdout) == 1574

# ==========================================
# 4. VERIFY GROUP SEPARATION
# ==========================================

development_groups = set(
    development[FP]
)

holdout_groups = set(
    holdout[FP]
)

overlap = (
    development_groups
    & holdout_groups
)

if overlap:

    raise ValueError(
        "Identical fingerprints detected "
        "across development and holdout."
    )

identifier_overlap = (
    set(development["DTXSID"])
    & set(holdout["DTXSID"])
)

if identifier_overlap:

    raise ValueError(
        "Overlapping DTXSID identifiers."
    )

print("\n===== PARTITION INTEGRITY =====")

print("Total records:", len(df))
print("Development records:", len(development))
print("Holdout records:", len(holdout))
print("Fingerprint overlap:", len(overlap))
print("DTXSID overlap:", len(identifier_overlap))

# ==========================================
# 5. PREPARE FEATURES AND LABELS
# ==========================================

def prepare_features(frame):

    fingerprints = frame[FP].tolist()

    for value in fingerprints:

        if (
            not isinstance(value, str)
            or len(value) != FP_SIZE
            or not set(value) <= {"0", "1"}
        ):

            raise ValueError(
                "Invalid molecular fingerprint."
            )

    matrix = np.frombuffer(
        "".join(fingerprints).encode("ascii"),
        dtype=np.uint8
    ) - ord("0")

    return matrix.reshape(
        -1,
        FP_SIZE
    ).astype(np.float32)


X_development = prepare_features(
    development
)

X_holdout = prepare_features(
    holdout
)

y_development = (
    development[TARGET] == "active"
).astype(int).to_numpy()

y_holdout = (
    holdout[TARGET] == "active"
).astype(int).to_numpy()

assert y_development.sum() == 800
assert (y_development == 0).sum() == 5499

assert y_holdout.sum() == 199
assert (y_holdout == 0).sum() == 1375

print("\n===== CLASS DISTRIBUTION =====")

print("Development active:", y_development.sum())
print("Development inactive:", (y_development == 0).sum())

print("Holdout active:", y_holdout.sum())
print("Holdout inactive:", (y_holdout == 0).sum())

print("Holdout prevalence:", y_holdout.mean())

# ==========================================
# 6. TRAIN FINAL SVM
# ==========================================

print("\n===== TRAINING FINAL RBF SVM =====")

model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced",
    probability=False,
    cache_size=1000,
    random_state=SEED
)

model.fit(
    X_development,
    y_development
)

assert np.array_equal(
    model.classes_,
    np.array([0, 1])
)

print("Final SVM training complete.")

# ==========================================
# 7. TRAIN MAJORITY BASELINE
# ==========================================

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(
    X_development,
    y_development
)

print("Majority baseline training complete.")

# ==========================================
# 8. GENERATE HOLDOUT SCORES
# ==========================================

svm_scores = model.decision_function(
    X_holdout
)

baseline_scores = baseline.predict_proba(
    X_holdout
)[:, 1]

assert np.isfinite(svm_scores).all()
assert np.isfinite(baseline_scores).all()

svm_original_predictions = (
    svm_scores >= ORIGINAL_CUTOFF
).astype(int)

svm_optimized_predictions = (
    svm_scores >= OPTIMIZED_CUTOFF
).astype(int)

baseline_predictions = (
    baseline_scores >= BASELINE_CUTOFF
).astype(int)

# ==========================================
# 9. PERFORMANCE METRICS
# ==========================================

def evaluate(
    name,
    actual,
    scores,
    predictions,
    cutoff
):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    return {
        "Model": name,
        "Cutoff": float(cutoff),

        "Accuracy": accuracy_score(
            actual,
            predictions
        ),

        "Balanced_Accuracy":
            balanced_accuracy_score(
                actual,
                predictions
            ),

        "Precision": precision_score(
            actual,
            predictions,
            zero_division=0
        ),

        "Recall": recall,

        "Specificity": specificity,

        "False_Negative_Rate": 1 - recall,

        "False_Positive_Rate":
            1 - specificity,

        "F1": f1_score(
            actual,
            predictions,
            zero_division=0
        ),

        "F2": fbeta_score(
            actual,
            predictions,
            beta=2,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            actual,
            scores
        ),

        "Average_Precision":
            average_precision_score(
                actual,
                scores
            ),

        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),

        "Predicted_Active": int(tp + fp),

        "Predicted_Inactive": int(tn + fn)
    }


results = pd.DataFrame([

    evaluate(
        "Majority Baseline",
        y_holdout,
        baseline_scores,
        baseline_predictions,
        BASELINE_CUTOFF
    ),

    evaluate(
        "RBF SVM - Original",
        y_holdout,
        svm_scores,
        svm_original_predictions,
        ORIGINAL_CUTOFF
    ),

    evaluate(
        "RBF SVM - Optimized",
        y_holdout,
        svm_scores,
        svm_optimized_predictions,
        OPTIMIZED_CUTOFF
    )

])

results.to_csv(
    FINAL / "final_holdout_metrics.csv",
    index=False
)

print("\n===== FINAL HOLDOUT METRICS =====")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ==========================================
# 10. VERIFY THRESHOLD BEHAVIOR
# ==========================================

original = results.loc[
    results["Model"] == "RBF SVM - Original"
].iloc[0]

optimized = results.loc[
    results["Model"] == "RBF SVM - Optimized"
].iloc[0]

assert optimized["TP"] >= original["TP"]
assert optimized["FN"] <= original["FN"]
assert optimized["FP"] >= original["FP"]
assert optimized["TN"] <= original["TN"]

# Ranking metrics must remain unchanged.

assert np.isclose(
    original["Average_Precision"],
    optimized["Average_Precision"]
)

assert np.isclose(
    original["ROC_AUC"],
    optimized["ROC_AUC"]
)

# ==========================================
# 11. COMPARE ORIGINAL HOLDOUT RESULTS
# ==========================================

previous_metrics = pd.read_csv(
    SOURCE / "holdout_metrics.csv"
)

previous_svm = previous_metrics.loc[
    previous_metrics["Model"] == "RBF SVM"
]

if len(previous_svm) != 1:

    raise ValueError(
        "Could not identify the original "
        "SVM holdout result."
    )

previous_svm = previous_svm.iloc[0]

reproducibility_rows = []

for metric in [
    "TP",
    "FN",
    "FP",
    "TN",
    "Average_Precision",
    "ROC_AUC"
]:

    previous_value = float(
        previous_svm[metric]
    )

    current_value = float(
        original[metric]
    )

    matches = np.isclose(
        previous_value,
        current_value,
        rtol=0,
        atol=1e-8
    )

    reproducibility_rows.append({
        "Metric": metric,
        "Original_Result": previous_value,
        "Reproduced_Result": current_value,
        "Difference":
            current_value - previous_value,
        "Match": bool(matches)
    })

reproducibility = pd.DataFrame(
    reproducibility_rows
)

reproducibility.to_csv(
    FINAL / "holdout_reproducibility_check.csv",
    index=False
)

print("\n===== HOLDOUT REPRODUCIBILITY =====")

print(
    reproducibility.to_string(
        index=False
    )
)

if not reproducibility["Match"].all():

    raise RuntimeError(
        "Original holdout results were not "
        "fully reproduced. Review the report "
        "before exporting the final model."
    )

# ==========================================
# 12. SAVE INDIVIDUAL HOLDOUT PREDICTIONS
# ==========================================

identifier_columns = [

    column for column in [

        "DTXSID",
        "CASRN",
        "PREFERRED NAME",
        "Canonical_SMILES",
        "HIT CALL_BLA_Ratio",
        "HIT CALL_BLA_Viability",
        "Viability_Flag"

    ]

    if column in holdout.columns
]

predictions = holdout[
    identifier_columns
].copy()

predictions["Actual"] = y_holdout

predictions["Activity_Score"] = svm_scores

predictions["Original_Cutoff"] = (
    ORIGINAL_CUTOFF
)

predictions["Optimized_Cutoff"] = (
    OPTIMIZED_CUTOFF
)

predictions["Original_Prediction"] = (
    svm_original_predictions
)

predictions["Optimized_Prediction"] = (
    svm_optimized_predictions
)

predictions["Baseline_Prediction"] = (
    baseline_predictions
)

predictions.to_csv(
    FINAL / "final_holdout_predictions.csv",
    index=False
)

# ==========================================
# 13. THRESHOLD COMPARISON SUMMARY
# ==========================================

comparison_metrics = [

    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "False_Negative_Rate",
    "False_Positive_Rate",
    "F1",
    "F2",
    "ROC_AUC",
    "Average_Precision",
    "TP",
    "FN",
    "FP",
    "TN",
    "Predicted_Active"
]

comparison_rows = []

for metric in comparison_metrics:

    old = original[metric]
    new = optimized[metric]

    comparison_rows.append({
        "Metric": metric,
        "Original_SVM": old,
        "Optimized_SVM": new,
        "Difference": new - old
    })

comparison = pd.DataFrame(
    comparison_rows
)

comparison.to_csv(
    FINAL / "holdout_threshold_comparison.csv",
    index=False
)

print("\n===== HOLDOUT THRESHOLD COMPARISON =====")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ==========================================
# 14. CONFUSION MATRIX FUNCTION
# ==========================================

def draw_confusion_matrix(
    ax,
    actual,
    predicted,
    title
):

    counts = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    normalized = (
        counts
        / counts.sum(
            axis=1,
            keepdims=True
        )
    )

    ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    cell_labels = [
        ["TN", "FP"],
        ["FN", "TP"]
    ]

    for i in range(2):

        for j in range(2):

            value = normalized[i, j]

            color = (
                "white"
                if value > 0.60
                else "black"
            )

            ax.text(
                j,
                i,

                f"{cell_labels[i][j]}\n"
                f"{counts[i, j]:,}\n"
                f"({value:.2%})",

                ha="center",
                va="center",
                fontsize=11,
                color=color
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Inactive",
        "Active"
    ])

    ax.set_yticklabels([
        "Inactive",
        "Active"
    ])

    ax.set_xlabel(
        "Predicted classification"
    )

    ax.set_ylabel(
        "Actual classification"
    )

    ax.set_title(
        title,
        fontweight="bold",
        fontsize=11
    )


matrix_configurations = [

    (
        baseline_predictions,
        "Majority Baseline\nCutoff = 0.5",
        "holdout_confusion_baseline"
    ),

    (
        svm_original_predictions,
        "RBF SVM - Original\nCutoff = 0",
        "holdout_confusion_svm_original"
    ),

    (
        svm_optimized_predictions,
        "RBF SVM - Optimized\n"
        "Cutoff = -0.5993",
        "holdout_confusion_svm_optimized"
    )

]

# ==========================================
# 15. INDIVIDUAL CONFUSION MATRICES
# ==========================================

for predicted, title, filename in (
    matrix_configurations
):

    fig, ax = plt.subplots(
        figsize=(5.5, 5.2)
    )

    draw_confusion_matrix(
        ax,
        y_holdout,
        predicted,
        title
    )

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FINAL / f"{filename}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)

# ==========================================
# 16. COMBINED CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14, 5)
)

for i, configuration in enumerate(
    matrix_configurations
):

    predicted, title, _ = configuration

    draw_confusion_matrix(
        axes[i],
        y_holdout,
        predicted,
        title
    )

    axes[i].text(
        -0.12,
        1.08,
        chr(65 + i),
        transform=axes[i].transAxes,
        fontsize=14,
        fontweight="bold"
    )

fig.suptitle(
    "Holdout Classification Performance",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.92]
)

for extension in ["png", "pdf"]:

    fig.savefig(
        FINAL /
        f"holdout_confusion_comparison.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ==========================================
# 17. HOLDOUT PRECISION-RECALL CURVE
# ==========================================

precision, recall, _ = (
    precision_recall_curve(
        y_holdout,
        svm_scores
    )
)

ap = average_precision_score(
    y_holdout,
    svm_scores
)

prevalence = y_holdout.mean()

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.step(
    recall[::-1],
    precision[::-1],
    where="pre",
    linewidth=1.8,
    label=f"RBF SVM (AP = {ap:.4f})"
)

ax.axhline(
    prevalence,
    color="gray",
    linestyle="--",
    label=(
        "No-skill baseline "
        f"(AP = {prevalence:.4f})"
    )
)

ax.scatter(
    original["Recall"],
    original["Precision"],
    marker="o",
    s=90,
    edgecolor="black",
    label="Original cutoff = 0",
    zorder=5
)

ax.scatter(
    optimized["Recall"],
    optimized["Precision"],
    marker="D",
    s=90,
    edgecolor="black",
    label="Optimized cutoff = -0.5993",
    zorder=5
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Holdout Precision-Recall Curve\n"
    "Original and Optimized Operating Points"
)

ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)

ax.grid(alpha=0.2)
ax.legend(fontsize=9)

fig.tight_layout()

for extension in ["png", "pdf"]:

    fig.savefig(
        FINAL /
        f"final_holdout_precision_recall.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ==========================================
# 18. DEVELOPMENT VS HOLDOUT PERFORMANCE
# ==========================================

metrics_to_compare = [
    "Precision",
    "Recall",
    "Specificity",
    "Balanced_Accuracy",
    "F2"
]

generalization_rows = []

for metric in metrics_to_compare:

    generalization_rows.append({
        "Metric": metric,

        "Optimized_Development":
            float(selected[metric]),

        "Optimized_Holdout":
            float(optimized[metric]),

        "Difference":
            float(optimized[metric])
            - float(selected[metric])
    })

generalization = pd.DataFrame(
    generalization_rows
)

generalization.to_csv(
    FINAL / "development_holdout_comparison.csv",
    index=False
)

print("\n===== DEVELOPMENT VS HOLDOUT =====")

print(
    generalization.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

positions = np.arange(
    len(metrics_to_compare)
)

width = 0.35

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars1 = ax.bar(
    positions - width / 2,
    generalization["Optimized_Development"],
    width,
    label="Development OOF"
)

bars2 = ax.bar(
    positions + width / 2,
    generalization["Optimized_Holdout"],
    width,
    label="Holdout"
)

ax.bar_label(
    bars1,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

ax.bar_label(
    bars2,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

ax.set_xticks(positions)

ax.set_xticklabels([
    "Precision",
    "Recall",
    "Specificity",
    "Balanced\naccuracy",
    "F2"
])

ax.set_ylabel("Performance metric")

ax.set_title(
    "Optimized SVM: Development and Holdout"
)

ax.set_ylim(0, 1.12)

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

for extension in ["png", "pdf"]:

    fig.savefig(
        FINAL /
        f"development_holdout_comparison.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ==========================================
# 19. EXPORT FINAL MODEL
# ==========================================

model_path = FINAL / "selected_model.joblib"

joblib.dump(
    model,
    model_path,
    compress=3
)

# Verify that the saved model reproduces
# the original decision scores.

reloaded_model = joblib.load(
    model_path
)

reloaded_scores = (
    reloaded_model.decision_function(
        X_holdout
    )
)

if not np.allclose(
    svm_scores,
    reloaded_scores,
    rtol=0,
    atol=1e-12
):

    raise RuntimeError(
        "Saved model verification failed."
    )

print("\nSaved model verification passed.")

# ==========================================
# 20. EXPORT MODEL METADATA
# ==========================================

metadata = {

    "model_version": "v3",

    "model_name": MODEL_NAME,

    "assay":
        "Tox21 ER alpha BLA antagonist ratio",

    "target": TARGET,

    "fingerprint_type":
        "Morgan bit fingerprint",

    "fingerprint_radius": FP_RADIUS,

    "fingerprint_bits": FP_SIZE,

    "fingerprint_use_chirality": False,

    "score_type": "decision_function",

    "score_label": "Predicted activity score",

    "score_is_probability": False,

    "cutoff": OPTIMIZED_CUTOFF,

    "original_cutoff": ORIGINAL_CUTOFF,

    "classification_rule":
        "Active if decision score >= cutoff",

    "class_mapping": {
        "0": "inactive",
        "1": "active"
    },

    "selection_criterion":
        "Maximum pooled out-of-fold F2",

    "random_seed": SEED,

    "training_records": len(development),

    "testing_records": len(holdout),

    "validation_folds": 5,

    "development_active_records":
        int(y_development.sum()),

    "holdout_active_records":
        int(y_holdout.sum()),

    "hyperparameters": {

        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "probability": False,
        "cache_size": 1000,
        "random_state": SEED
    },

    "development_performance": {

        "F2": float(selected["F2"]),

        "Recall": float(selected["Recall"]),

        "Precision":
            float(selected["Precision"]),

        "Mean_Fold_AP":
            float(selected["Mean_Fold_AP"]),

        "Pooled_OOF_AP":
            float(selected["Pooled_OOF_AP"])
    },

    "holdout_performance": {

        metric: float(optimized[metric])

        for metric in [

            "Accuracy",
            "Balanced_Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1",
            "F2",
            "ROC_AUC",
            "Average_Precision"
        ]
    },

    "software_versions": {

        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__
    },

    "limitations": [

        "Activity scores are not calibrated "
        "probabilities.",

        "Predictions represent assay activity "
        "rather than confirmed receptor-specific "
        "antagonism or environmental risk.",

        "The holdout partition was previously "
        "examined during the original analysis.",

        "The revised cutoff was selected using "
        "development out-of-fold scores only.",

        "Optimized development metrics may "
        "contain selection optimism.",

        "Viability was retained as contextual "
        "information and not a predictive feature."
    ]
}

with open(
    FINAL / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        allow_nan=False
    )

# ==========================================
# 21. FINAL SUMMARY
# ==========================================

print("\n===== FINAL SCREENING MODEL =====")

print("Classifier:", MODEL_NAME)
print("Locked cutoff:", OPTIMIZED_CUTOFF)

for metric in [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "F2",
    "ROC_AUC",
    "Average_Precision"
]:

    print(
        f"{metric}: "
        f"{optimized[metric]:.6f}"
    )

print("\nConfusion counts:")

for metric in ["TP", "FN", "FP", "TN"]:

    print(
        f"{metric}: "
        f"{int(optimized[metric])}"
    )

print(
    "\nAdditional true positives:",
    int(optimized["TP"] - original["TP"])
)

print(
    "False negatives reduced:",
    int(original["FN"] - optimized["FN"])
)

print(
    "Additional false positives:",
    int(optimized["FP"] - original["FP"])
)

print("\n==========================================")
print("FINAL MODEL EVALUATION COMPLETE")
print("==========================================")

print("Original Results_v2 preserved.")
print("Development-selected cutoff preserved.")
print("No threshold adjustment using holdout.")
print("Final model exported and verified.")
print("Model metadata exported.")

print(
    f"Total runtime: "
    f"{(time.time() - START) / 60:.2f} minutes"
)

print("\nResults saved to:")
print(FINAL)
