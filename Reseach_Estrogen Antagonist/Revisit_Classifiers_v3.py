
from pathlib import Path
import time
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

from xgboost import XGBClassifier

# ==========================================
# 1. CONFIGURATION
# ==========================================

START = time.time()

SEED = 42
FP_SIZE = 2048

HERE = Path(__file__).resolve().parent

SOURCE = HERE / "Results_v2"
OUTPUT = HERE / "Results_v3"

OUTPUT.mkdir(exist_ok=True)

TARGET = "HIT CALL_BLA_Ratio"
FP = "Morgan_Fingerprint"

RECALL_TARGETS = [0.70, 0.80, 0.90]

MODEL_ORDER = [
    "Majority Baseline",
    "Logistic Regression",
    "Random Forest",
    "Extra Trees",
    "RBF SVM",
    "XGBoost"
]

# ==========================================
# 2. LOAD ORIGINAL SAVED PARTITION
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
        "Unexpected data partition labels."
    )

# Use development records only.
# No holdout predictions are generated.

development = df.loc[
    df["Data_Split"] == "Training"
].copy()

development["Original_Row_Index"] = (
    development.index
)

development.reset_index(
    drop=True,
    inplace=True
)

del df

# ==========================================
# 3. PREPARE DEVELOPMENT DATA
# ==========================================

fingerprints = development[FP].tolist()

for value in fingerprints:

    if (
        not isinstance(value, str)
        or len(value) != FP_SIZE
        or not set(value) <= {"0", "1"}
    ):

        raise ValueError(
            "Invalid molecular fingerprint."
        )

if not development[TARGET].isin(
    ["active", "inactive"]
).all():

    raise ValueError(
        "Invalid activity labels."
    )

X = np.frombuffer(
    "".join(fingerprints).encode("ascii"),
    dtype=np.uint8
) - ord("0")

X = X.reshape(
    -1, FP_SIZE
).astype(np.float32)

y = (
    development[TARGET] == "active"
).astype(int).to_numpy()

groups = np.array(fingerprints)

assert len(y) == 6299
assert y.sum() == 800
assert (y == 0).sum() == 5499

print("\n===== DEVELOPMENT DATASET =====")

print("Records:", len(y))
print("Features:", X.shape[1])
print("Active:", y.sum())
print("Inactive:", (y == 0).sum())
print("Active prevalence:", y.mean())

# ==========================================
# 4. ORIGINAL CLASSIFIER CONFIGURATIONS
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


def configure_model(estimator, labels):

    model = clone(estimator)

    if isinstance(model, XGBClassifier):

        negatives = np.sum(labels == 0)
        positives = np.sum(labels == 1)

        model.set_params(
            scale_pos_weight=(
                negatives / positives
            )
        )

    return model


def activity_scores(model, features):

    if isinstance(model, SVC):

        return model.decision_function(
            features
        )

    return model.predict_proba(
        features
    )[:, 1]


def original_cutoff(name):

    if name == "RBF SVM":
        return 0.0

    return 0.5


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ==========================================
# 5. PERFORMANCE METRICS
# ==========================================

def calculate_metrics(
    labels,
    scores,
    cutoff
):

    predictions = (
        scores >= cutoff
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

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
        tp + tn,
        tp + tn + fp + fn
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    f2 = safe_divide(
        5 * precision * recall,
        4 * precision + recall
    )

    return {
        "Cutoff": float(cutoff),
        "Accuracy": accuracy,
        "Balanced_Accuracy":
            (recall + specificity) / 2,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "False_Negative_Rate": 1 - recall,
        "False_Positive_Rate": 1 - specificity,
        "F1": f1,
        "F2": f2,
        "ROC_AUC": roc_auc_score(
            labels, scores
        ),
        "Average_Precision":
            average_precision_score(
                labels, scores
            ),
        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),
        "Predicted_Active": int(tp + fp),
        "Predicted_Inactive": int(tn + fn)
    }


# ==========================================
# 6. RECREATE ORIGINAL VALIDATION FOLDS
# ==========================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

folds = list(
    cv.split(X, y, groups)
)

fold_assignment = np.zeros(
    len(y),
    dtype=int
)

validation_count = np.zeros(
    len(y),
    dtype=int
)

fold_summary = []

for fold, (tr, va) in enumerate(folds, 1):

    assert not (
        set(groups[tr])
        & set(groups[va])
    )

    fold_assignment[va] = fold
    validation_count[va] += 1

    fold_summary.append({
        "Fold": fold,
        "Training_Records": len(tr),
        "Validation_Records": len(va),
        "Training_Active": int(y[tr].sum()),
        "Validation_Active": int(y[va].sum()),
        "Validation_Prevalence":
            y[va].mean()
    })

assert (validation_count == 1).all()

pd.DataFrame(fold_summary).to_csv(
    OUTPUT / "revisited_fold_summary.csv",
    index=False
)

print("\n===== VALIDATION FOLDS =====")

print(
    pd.DataFrame(
        fold_summary
    ).to_string(index=False)
)

# ==========================================
# 7. GENERATE OUT-OF-FOLD SCORES
# ==========================================

oof_rows = []
fold_rows = []
score_dictionary = {}

for name in MODEL_ORDER:

    model_start = time.time()

    print(
        f"\n===== TRAINING {name} =====",
        flush=True
    )

    oof_scores = np.full(
        len(y),
        np.nan,
        dtype=float
    )

    for fold, (tr, va) in enumerate(
        folds, 1
    ):

        model = configure_model(
            models[name],
            y[tr]
        )

        model.fit(
            X[tr],
            y[tr]
        )

        scores = activity_scores(
            model,
            X[va]
        )

        if not np.isfinite(scores).all():

            raise ValueError(
                f"Non-finite scores: {name}"
            )

        oof_scores[va] = scores

        metrics = calculate_metrics(
            y[va],
            scores,
            original_cutoff(name)
        )

        fold_rows.append({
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

        pd.DataFrame(fold_rows).to_csv(
            OUTPUT / "revisited_cv_fold_results.csv",
            index=False
        )

    assert np.isfinite(oof_scores).all()

    score_dictionary[name] = oof_scores

    predictions = (
        oof_scores >= original_cutoff(name)
    ).astype(int)

    model_oof = pd.DataFrame({
        "Model": name,
        "DTXSID": development["DTXSID"],
        "Original_Row_Index":
            development["Original_Row_Index"],
        "Fold": fold_assignment,
        "Actual": y,
        "Activity_Score": oof_scores,
        "Original_Cutoff":
            original_cutoff(name),
        "Original_Prediction": predictions
    })

    oof_rows.append(model_oof)

    pd.concat(
        oof_rows,
        ignore_index=True
    ).to_csv(
        OUTPUT / "out_of_fold_predictions.csv",
        index=False
    )

    print(
        f"Completed in "
        f"{time.time() - model_start:.1f} seconds",
        flush=True
    )

# ==========================================
# 8. VERIFY ORIGINAL CV REPRODUCIBILITY
# ==========================================

original = pd.read_csv(
    SOURCE / "cv_fold_results.csv"
)

revisited = pd.DataFrame(fold_rows)

compare_columns = [
    "TP", "FN", "FP", "TN",
    "Average_Precision", "ROC_AUC"
]

comparison = original[
    ["Model", "Fold"] + compare_columns
].merge(
    revisited[
        ["Model", "Fold"] + compare_columns
    ],
    on=["Model", "Fold"],
    suffixes=("_Original", "_Revisited"),
    validate="one_to_one"
)

assert len(comparison) == 30

all_counts_match = True

print("\n===== REPRODUCIBILITY CHECK =====")

for column in ["TP", "FN", "FP", "TN"]:

    matches = (
        comparison[f"{column}_Original"]
        ==
        comparison[f"{column}_Revisited"]
    )

    comparison[f"{column}_Match"] = matches

    print(
        f"{column} matches: "
        f"{matches.sum()}/{len(matches)}"
    )

    if not matches.all():

        all_counts_match = False

for column in [
    "Average_Precision",
    "ROC_AUC"
]:

    comparison[f"{column}_Difference"] = (
        comparison[f"{column}_Revisited"]
        -
        comparison[f"{column}_Original"]
    )

    print(
        f"Maximum absolute {column} difference: "
        f"{comparison[f'{column}_Difference'].abs().max():.8f}"
    )

comparison.to_csv(
    OUTPUT / "cv_reproducibility_check.csv",
    index=False
)

if not all_counts_match:

    raise RuntimeError(
        "Original confusion counts were not "
        "fully reproduced. Review the saved "
        "reproducibility report before continuing."
    )

print("Original confusion counts reproduced.")

# ==========================================
# 9. ORIGINAL THRESHOLD PERFORMANCE
# ==========================================

default_rows = []

for name in MODEL_ORDER:

    metrics = calculate_metrics(
        y,
        score_dictionary[name],
        original_cutoff(name)
    )

    default_rows.append({
        "Model": name,
        **metrics
    })

default_results = pd.DataFrame(
    default_rows
)

default_results.to_csv(
    OUTPUT / "original_threshold_metrics.csv",
    index=False
)

# ==========================================
# 10. EVALUATE ALL UNIQUE SCORE THRESHOLDS
# ==========================================

def threshold_table(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            labels,
            scores
        )
    )

    # The last PR point has no threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate exact confusion counts
    # efficiently for every threshold.

    order = np.argsort(
        scores,
        kind="mergesort"
    )

    sorted_scores = scores[order]
    sorted_labels = labels[order]

    cumulative_positive = np.concatenate(
        [
            [0],
            np.cumsum(sorted_labels)
        ]
    )

    total_positive = int(labels.sum())

    total_negative = (
        len(labels) - total_positive
    )

    first_positive_prediction = (
        np.searchsorted(
            sorted_scores,
            thresholds,
            side="left"
        )
    )

    tp = (
        total_positive
        -
        cumulative_positive[
            first_positive_prediction
        ]
    )

    predicted_active = (
        len(labels)
        -
        first_positive_prediction
    )

    fp = predicted_active - tp

    fn = total_positive - tp
    tn = total_negative - fp

    specificity = tn / total_negative

    f2_denominator = (
        4 * precision + recall
    )

    f2 = np.divide(
        5 * precision * recall,
        f2_denominator,
        out=np.zeros_like(precision),
        where=f2_denominator != 0
    )

    return pd.DataFrame({
        "Cutoff": thresholds,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "False_Negative_Rate": 1 - recall,
        "False_Positive_Rate": 1 - specificity,
        "Balanced_Accuracy":
            (recall + specificity) / 2,
        "F2": f2,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Predicted_Active": predicted_active
    })


all_thresholds = []
optimized_rows = []
recall_target_rows = []

# Exclude majority baseline from optimization.

for name in MODEL_ORDER[1:]:

    scores = score_dictionary[name]

    table = threshold_table(
        y,
        scores
    )

    table.insert(
        0, "Model", name
    )

    all_thresholds.append(table)

    # Maximize F2.
    # Break ties using higher recall,
    # then higher precision.

    best = table.sort_values(
        ["F2", "Recall", "Precision", "Cutoff"],
        ascending=[False, False, False, False]
    ).iloc[0]

    best_metrics = calculate_metrics(
        y,
        scores,
        float(best["Cutoff"])
    )

    optimized_rows.append({
        "Model": name,
        "Original_Cutoff":
            original_cutoff(name),
        **best_metrics
    })

    # Compare operating points achieving
    # each minimum recall target.

    for target_recall in RECALL_TARGETS:

        eligible = table[
            table["Recall"] >= target_recall
        ]

        if eligible.empty:
            continue

        # Prefer fewer false positives
        # while meeting the recall target.

        selected = eligible.sort_values(
            ["FP", "Recall", "Precision", "Cutoff"],
            ascending=[True, False, False, False]
        ).iloc[0]

        target_metrics = calculate_metrics(
            y,
            scores,
            float(selected["Cutoff"])
        )

        recall_target_rows.append({
            "Model": name,
            "Recall_Target": target_recall,
            **target_metrics
        })

# ==========================================
# 11. SAVE THRESHOLD COMPARISONS
# ==========================================

threshold_results = pd.concat(
    all_thresholds,
    ignore_index=True
)

threshold_results.to_csv(
    OUTPUT / "all_threshold_results.csv",
    index=False
)

optimized_results = pd.DataFrame(
    optimized_rows
).sort_values(
    ["F2", "Recall", "Precision"],
    ascending=False
)

optimized_results.to_csv(
    OUTPUT / "optimized_threshold_metrics.csv",
    index=False
)

recall_results = pd.DataFrame(
    recall_target_rows
)

recall_results.to_csv(
    OUTPUT / "recall_target_comparison.csv",
    index=False
)

# ==========================================
# 12. MEAN FOLD AP AND POOLED AP
# ==========================================

mean_ap = (
    revisited.groupby("Model")[
        "Average_Precision"
    ].mean()
)

ap_sd = (
    revisited.groupby("Model")[
        "Average_Precision"
    ].std()
)

optimized_results["Mean_Fold_AP"] = (
    optimized_results["Model"].map(mean_ap)
)

optimized_results["Fold_AP_SD"] = (
    optimized_results["Model"].map(ap_sd)
)

optimized_results.rename(
    columns={
        "Average_Precision": "Pooled_OOF_AP"
    },
    inplace=True
)

optimized_results.to_csv(
    OUTPUT / "optimized_threshold_metrics.csv",
    index=False
)

# ==========================================
# 13. ORIGINAL VS OPTIMIZED COMPARISON
# ==========================================

comparison_rows = []

for name in MODEL_ORDER[1:]:

    original_row = default_results.loc[
        default_results["Model"] == name
    ].iloc[0]

    optimized_row = optimized_results.loc[
        optimized_results["Model"] == name
    ].iloc[0]

    comparison_rows.append({
        "Model": name,
        "Original_Cutoff":
            original_row["Cutoff"],
        "Optimized_Cutoff":
            optimized_row["Cutoff"],
        "Original_Precision":
            original_row["Precision"],
        "Optimized_Precision":
            optimized_row["Precision"],
        "Original_Recall":
            original_row["Recall"],
        "Optimized_Recall":
            optimized_row["Recall"],
        "Original_F2":
            original_row["F2"],
        "Optimized_F2":
            optimized_row["F2"],
        "Original_FN":
            original_row["FN"],
        "Optimized_FN":
            optimized_row["FN"],
        "False_Negatives_Reduced":
            original_row["FN"]
            - optimized_row["FN"],
        "Original_FP":
            original_row["FP"],
        "Optimized_FP":
            optimized_row["FP"],
        "Additional_False_Positives":
            optimized_row["FP"]
            - original_row["FP"]
    })

threshold_comparison = pd.DataFrame(
    comparison_rows
)

threshold_comparison.to_csv(
    OUTPUT / "original_vs_optimized.csv",
    index=False
)

# ==========================================
# 14. PRINT RESULTS
# ==========================================

display_columns = [
    "Model",
    "Cutoff",
    "Precision",
    "Recall",
    "Specificity",
    "F2",
    "TP",
    "FN",
    "FP",
    "TN"
]

print("\n===== ORIGINAL THRESHOLDS =====")

print(
    default_results[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== F2-OPTIMIZED THRESHOLDS =====")

print(
    optimized_results[
        display_columns + [
            "Mean_Fold_AP",
            "Pooled_OOF_AP"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== RECALL TARGET COMPARISON =====")

print(
    recall_results[
        [
            "Model",
            "Recall_Target",
            "Cutoff",
            "Precision",
            "Recall",
            "Specificity",
            "F2",
            "FN",
            "FP",
            "Predicted_Active"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== ORIGINAL VS OPTIMIZED =====")

print(
    threshold_comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ==========================================
# 15. OUT-OF-FOLD PRECISION-RECALL CURVES
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for name in MODEL_ORDER[1:]:

    scores = score_dictionary[name]

    precision, recall, _ = (
        precision_recall_curve(y, scores)
    )

    ap = average_precision_score(
        y, scores
    )

    line = ax.step(
        recall[::-1],
        precision[::-1],
        where="pre",
        linewidth=1.7,
        label=f"{name} (AP={ap:.3f})"
    )[0]

    selected = optimized_results.loc[
        optimized_results["Model"] == name
    ].iloc[0]

    ax.scatter(
        selected["Recall"],
        selected["Precision"],
        color=line.get_color(),
        s=55,
        edgecolor="black",
        zorder=5
    )

ax.axhline(
    y.mean(),
    linestyle="--",
    color="gray",
    label=f"No-skill baseline ({y.mean():.3f})"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Out-of-Fold Precision-Recall Curves\n"
    "Markers indicate F2-optimized operating points"
)

ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)

ax.grid(alpha=0.2)
ax.legend(fontsize=9)

fig.tight_layout()

fig.savefig(
    OUTPUT / "oof_precision_recall_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 16. ORIGINAL VS OPTIMIZED RECALL
# ==========================================

plot_data = threshold_comparison.copy()

positions = np.arange(
    len(plot_data)
)

width = 0.36

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(
    positions - width / 2,
    plot_data["Original_Recall"],
    height=width,
    label="Original cutoff"
)

ax.barh(
    positions + width / 2,
    plot_data["Optimized_Recall"],
    height=width,
    label="F2-optimized cutoff"
)

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_data["Model"]
)

ax.set_xlabel("Recall")
ax.set_xlim(0, 1.05)

ax.set_title(
    "Effect of Threshold Optimization on Recall"
)

ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "recall_before_after.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 17. FALSE POSITIVE / FALSE NEGATIVE TRADE-OFF
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for name in MODEL_ORDER[1:]:

    table = threshold_results[
        threshold_results["Model"] == name
    ]

    line = ax.plot(
        table["FP"],
        table["FN"],
        linewidth=1.6,
        label=name
    )[0]

    selected = optimized_results.loc[
        optimized_results["Model"] == name
    ].iloc[0]

    ax.scatter(
        selected["FP"],
        selected["FN"],
        color=line.get_color(),
        edgecolor="black",
        s=60,
        zorder=5
    )

ax.set_xlabel(
    "False positives (additional screening burden)"
)

ax.set_ylabel(
    "False negatives (missed active records)"
)

ax.set_title(
    "Cross-Validation Classification Trade-Offs"
)

ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT / "false_positive_negative_tradeoff.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 18. F2-OPTIMIZED MODEL COMPARISON
# ==========================================

plot_data = optimized_results.sort_values(
    "F2"
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

bars = ax.barh(
    plot_data["Model"],
    plot_data["F2"]
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=4
)

ax.set_xlabel("Pooled out-of-fold F2-score")

ax.set_title(
    "Classifier Comparison After Threshold Optimization"
)

ax.set_xlim(0, 1.05)
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "optimized_f2_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 19. PROVISIONAL MODEL RANKING
# ==========================================

best = optimized_results.iloc[0]

print("\n===== PROVISIONAL F2-BASED SELECTION =====")

print("Model:", best["Model"])
print("Cutoff:", best["Cutoff"])
print("F2:", best["F2"])
print("Recall:", best["Recall"])
print("Precision:", best["Precision"])
print("False negatives:", best["FN"])
print("False positives:", best["FP"])

print(
    "\nSelection remains provisional until "
    "screening trade-offs are reviewed."
)

# ==========================================
# 20. COMPLETION
# ==========================================

print("\n==========================================")
print("CLASSIFIER REVISIT COMPLETE")
print("==========================================")

print("Development records:", len(y))
print("Validation folds:", len(folds))
print("Models evaluated:", len(MODEL_ORDER))

print(
    "Original out-of-fold confusion "
    "counts reproduced."
)

print("Original Results_v2 preserved.")
print("No holdout predictions generated.")
print("No final model exported yet.")

print(
    f"Total runtime: "
    f"{(time.time() - START) / 60:.2f} minutes"
)

print("\nResults saved to:")
print(OUTPUT)
