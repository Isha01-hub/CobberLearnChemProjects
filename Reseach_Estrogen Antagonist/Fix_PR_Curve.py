
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

# Locate results folder
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Results_v2"

# Read only the required columns
# Avoid importing molecular fingerprint strings
df = pd.read_csv(
    OUTPUT / "holdout_predictions.csv",
    usecols=["Actual", "Activity_Score"],
    dtype={
        "Actual": int,
        "Activity_Score": float
    }
)

y = df["Actual"].to_numpy()
scores = df["Activity_Score"].to_numpy()

# Calculate precision and recall
precision, recall, _ = precision_recall_curve(
    y, scores
)

ap = average_precision_score(y, scores)
prevalence = y.mean()

# Generate corrected figure
fig, ax = plt.subplots(figsize=(7, 5))

ax.step(
    recall[::-1],
    precision[::-1],
    where="pre",
    color="#2166AC",
    linewidth=1.8,
    label=f"RBF SVM (AP = {ap:.4f})"
)

# Horizontal no-skill baseline
ax.axhline(
    prevalence,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    label=f"No-skill baseline (AP = {prevalence:.4f})"
)

ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)

ax.set_title(
    "Holdout Precision-Recall Curve",
    fontsize=13
)

ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)

ax.legend(loc="upper right")
ax.grid(alpha=0.15)

fig.tight_layout()

# Save publication-quality figure
fig.savefig(
    OUTPUT / "precision_recall_corrected.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\n===== COMPLETE =====")
print("Corrected precision-recall curve saved.")
print(f"SVM average precision: {ap:.4f}")
print(f"Baseline average precision: {prevalence:.4f}")
print("Saved to:", OUTPUT)
