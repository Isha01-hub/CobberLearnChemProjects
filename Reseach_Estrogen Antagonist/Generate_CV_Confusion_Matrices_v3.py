
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

# ==========================================
# 1. CONFIGURATION
# ==========================================

HERE = Path(__file__).resolve().parent

SOURCE = HERE / "Results_v2"
OUTPUT = HERE / "Results_v3"

OUTPUT.mkdir(exist_ok=True)

FIGURES = OUTPUT / "CV_Confusion_Matrices"
FIGURES.mkdir(exist_ok=True)

MODEL_ORDER = [
    "Majority Baseline",
    "Logistic Regression",
    "Random Forest",
    "Extra Trees",
    "RBF SVM",
    "XGBoost"
]

# ==========================================
# 2. LOAD CROSS-VALIDATION RESULTS
# ==========================================

df = pd.read_csv(
    SOURCE / "cv_fold_results.csv"
)

required_columns = [
    "Model", "Fold", "TP", "FN", "FP", "TN"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

if set(df["Model"]) != set(MODEL_ORDER):

    raise ValueError(
        "Unexpected classifier names."
    )

if df.duplicated(["Model", "Fold"]).any():

    raise ValueError(
        "Duplicate model-fold records detected."
    )

for name in MODEL_ORDER:

    model_folds = df.loc[
        df["Model"] == name, "Fold"
    ]

    if set(model_folds) != {1, 2, 3, 4, 5}:

        raise ValueError(
            f"Missing validation folds for {name}"
        )

count_columns = ["TP", "FN", "FP", "TN"]

for column in count_columns:

    values = pd.to_numeric(
        df[column], errors="raise"
    )

    if (
        values.isna().any()
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values % 1 != 0).any()
    ):

        raise ValueError(
            f"Invalid counts in {column}"
        )

    df[column] = values.astype(int)

# ==========================================
# 3. AGGREGATE CONFUSION MATRIX COUNTS
# ==========================================

counts = (
    df.groupby("Model")[count_columns]
    .sum()
    .reindex(MODEL_ORDER)
)

counts["Total"] = counts[
    count_columns
].sum(axis=1)

counts["Actual_Active"] = (
    counts["TP"] + counts["FN"]
)

counts["Actual_Inactive"] = (
    counts["TN"] + counts["FP"]
)

# Verify all classifiers evaluated
# the same development population

assert (counts["Total"] == 6299).all()

assert (
    counts["Actual_Active"] == 800
).all()

assert (
    counts["Actual_Inactive"] == 5499
).all()

print("\n===== AGGREGATED CV COUNTS =====")
print(counts.to_string())

counts.to_csv(
    OUTPUT / "cv_confusion_matrix_counts.csv"
)

# ==========================================
# 4. CALCULATE POOLED PERFORMANCE METRICS
# ==========================================

def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator


metrics_rows = []

for name, row in counts.iterrows():

    tp = row["TP"]
    fn = row["FN"]
    fp = row["FP"]
    tn = row["TN"]

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    specificity = safe_divide(
        tn, tn + fp
    )

    accuracy = safe_divide(
        tp + tn, tp + tn + fp + fn
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    f2 = safe_divide(
        5 * precision * recall,
        4 * precision + recall
    )

    metrics_rows.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced_accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "False_Negative_Rate": 1 - recall,
        "False_Positive_Rate": 1 - specificity,
        "F1": f1,
        "F2": f2,
        "Predicted_Active": tp + fp,
        "Predicted_Inactive": tn + fn
    })

metrics = pd.DataFrame(metrics_rows)

metrics.to_csv(
    OUTPUT / "cv_pooled_metrics.csv",
    index=False
)

print("\n===== POOLED CV METRICS =====")

print(
    metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ==========================================
# 5. CONFUSION MATRIX PLOTTING FUNCTION
# ==========================================

def plot_matrix(name, ax):

    row = counts.loc[name]

    cm = np.array([
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ], dtype=int)

    percentages = (
        cm / cm.sum(axis=1, keepdims=True)
    ) * 100

    display = ConfusionMatrixDisplay(
        confusion_matrix=percentages,
        display_labels=["Inactive", "Active"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        include_values=False,
        im_kw={
            "vmin": 0,
            "vmax": 100
        }
    )

    cell_names = [
        ["TN", "FP"],
        ["FN", "TP"]
    ]

    for i in range(2):

        for j in range(2):

            color = (
                "white"
                if percentages[i, j] >= 55
                else "black"
            )

            ax.text(
                j,
                i,
                f"{cell_names[i][j]}\n"
                f"{cm[i, j]:,}\n"
                f"({percentages[i, j]:.2f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11
            )

    cutoff = (
        0.0 if name == "RBF SVM"
        else 0.5
    )

    ax.set_title(
        f"{name}\nCutoff = {cutoff:g}",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_xlabel("Predicted classification")
    ax.set_ylabel("Actual classification")

# ==========================================
# 6. INDIVIDUAL CONFUSION MATRICES
# ==========================================

for name in MODEL_ORDER:

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    plot_matrix(name, ax)

    fig.tight_layout()

    safe_name = name.replace(" ", "_")

    fig.savefig(
        FIGURES / f"CV_{safe_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"CV_{safe_name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved confusion matrix: {name}")

# ==========================================
# 7. COMBINED SIX-PANEL FIGURE
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

for i, name in enumerate(MODEL_ORDER):

    ax = axes.flat[i]

    plot_matrix(name, ax)

    ax.text(
        -0.18,
        1.12,
        chr(65 + i),
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold"
    )

fig.suptitle(
    "Five-Fold Cross-Validation Confusion Matrices",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig.savefig(
    FIGURES / "CV_All_Models.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "CV_All_Models.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 8. COMPLETION
# ==========================================

print("\n==========================================")
print("CONFUSION MATRIX ANALYSIS COMPLETE")
print("==========================================")

print("Models evaluated:", len(MODEL_ORDER))
print("Development records per model: 6299")
print("Actual active records: 800")
print("Actual inactive records: 5499")

print("Original classification thresholds retained.")
print("No classifiers were retrained.")
print("Holdout dataset was not accessed.")

print("\nResults saved to:")
print(OUTPUT)

print("\nFigures saved to:")
print(FIGURES)
