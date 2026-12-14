
from pathlib import Path
import pandas as pd

# ==========================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================

HERE = Path(__file__).resolve().parent

SOURCE = HERE / "Results_v2"
OUTPUT = HERE / "Results_v3"

OUTPUT.mkdir(exist_ok=True)

TARGET = "HIT CALL_BLA_Ratio"
VIABILITY = "HIT CALL_BLA_Viability"
STRUCTURE = "Canonical_SMILES"
FP = "Morgan_Fingerprint"
FP_SIZE = 2048

# ==========================================
# 2. LOAD EXISTING DATASETS
# ==========================================

full = pd.read_csv(
    SOURCE / "full_assay_audit.csv",
    dtype=str
)

df = pd.read_csv(
    SOURCE / "modeling_dataset.csv",
    dtype=str
)

# ==========================================
# 3. VERIFY FINGERPRINT INTEGRITY
# ==========================================

def valid_fingerprint(value):

    if pd.isna(value):
        return False

    value = str(value)

    return (
        len(value) == FP_SIZE
        and set(value) <= {"0", "1"}
    )


valid_fp = df[FP].apply(valid_fingerprint)

if not valid_fp.all():
    raise ValueError(
        "Invalid Morgan fingerprints detected."
    )

if df[STRUCTURE].isna().any():
    raise ValueError(
        "Missing canonical structures detected."
    )

if not df[TARGET].isin(
    ["active", "inactive"]
).all():
    raise ValueError(
        "Invalid activity labels detected."
    )

print("\n===== FINGERPRINT VALIDATION =====")
print("Valid fingerprints:", valid_fp.sum())
print("Invalid fingerprints:", (~valid_fp).sum())
print("Fingerprint length:", FP_SIZE)

# ==========================================
# 4. DATASET OVERVIEW
# ==========================================

eligible = (
    full[STRUCTURE].notna()
    & full[TARGET].isin(["active", "inactive"])
)

expected = full.loc[eligible].reset_index(drop=True)

if len(expected) != len(df):
    raise ValueError(
        "Modeling dataset size does not match "
        "original eligibility criteria."
    )

for column in ["DTXSID", STRUCTURE, TARGET, VIABILITY]:

    if not expected[column].equals(
        df[column].reset_index(drop=True)
    ):
        raise ValueError(
            f"Dataset mismatch in column: {column}"
        )

overview = {
    "Original_Records": len(full),
    "Original_Assay_Columns": len(full.columns) - 4,
    "Eligible_Records": len(df),
    "Excluded_Records": len(full) - len(df),
    "Eligible_Percentage": len(df) / len(full) * 100,
    "Excluded_Percentage":
        (len(full) - len(df)) / len(full) * 100,
    "Predictive_Features": FP_SIZE,
    "Missing_or_Invalid_Structures":
        full[STRUCTURE].isna().sum(),
    "Invalid_or_Missing_Outcomes":
        (~full[TARGET].isin(
            ["active", "inactive"]
        )).sum()
}

print("\n===== DATASET OVERVIEW =====")

for key, value in overview.items():
    print(f"{key}: {value}")

pd.DataFrame([overview]).to_csv(
    OUTPUT / "dataset_overview.csv",
    index=False
)

# ==========================================
# 5. REPEATED MOLECULAR REPRESENTATIONS
# ==========================================

summary = []

for column in [STRUCTURE, FP]:

    groups = df.groupby(column).agg(
        Record_Count=(TARGET, "size"),
        Unique_Labels=(TARGET, "nunique"),
        Unique_Structures=(STRUCTURE, "nunique")
    )

    repeated = groups[
        groups["Record_Count"] > 1
    ]

    conflicting = groups[
        groups["Unique_Labels"] > 1
    ]

    different_structures = groups[
        groups["Unique_Structures"] > 1
    ]

    result = {
        "Representation": column,
        "Total_Records": len(df),
        "Unique_Representations":
            df[column].nunique(),
        "Repeated_Entries":
            df[column].duplicated().sum(),
        "Repeated_Groups": len(repeated),
        "Records_in_Repeated_Groups":
            repeated["Record_Count"].sum(),
        "Conflicting_Label_Groups":
            len(conflicting),
        "Records_in_Conflicting_Groups":
            conflicting["Record_Count"].sum(),
        "Groups_with_Different_Structures":
            len(different_structures)
    }

    summary.append(result)

    print(f"\n===== {column} =====")

    for key, value in result.items():
        print(f"{key}: {value}")

    # Export records with repeated representations
    repeated_records = df[
        df[column].isin(repeated.index)
    ].sort_values(column)

    repeated_records.to_csv(
        OUTPUT / f"repeated_{column}.csv",
        index=False
    )

    # Export records with conflicting activity labels
    conflicting_records = df[
        df[column].isin(conflicting.index)
    ].sort_values(column)

    conflicting_records.to_csv(
        OUTPUT / f"conflicting_{column}.csv",
        index=False
    )

    # Export group-level summary
    groups.to_csv(
        OUTPUT / f"group_summary_{column}.csv"
    )

    # Export different structures sharing fingerprints
    if column == FP:

        different_structure_records = df[
            df[column].isin(
                different_structures.index
            )
        ].sort_values(column)

        different_structure_records.to_csv(
            OUTPUT /
            "different_structures_same_fingerprint.csv",
            index=False
        )

# Save combined representation audit

pd.DataFrame(summary).to_csv(
    OUTPUT / "representation_audit.csv",
    index=False
)

# ==========================================
# 6. CHEMICAL IDENTIFIER AUDIT
# ==========================================

identifier_results = []

for column in ["DTXSID", "CASRN"]:

    if column not in full.columns:

        print(f"\nColumn not found: {column}")
        continue

    values = full[column].str.strip()

    values = values.replace("", pd.NA)

    nonmissing = values.dropna()

    result = {
        "Identifier": column,
        "Total_Records": len(full),
        "Missing": values.isna().sum(),
        "Unique": nonmissing.nunique(),
        "Repeated_Entries":
            nonmissing.duplicated().sum()
    }

    identifier_results.append(result)

    print(f"\n===== {column} =====")

    for key, value in result.items():
        print(f"{key}: {value}")

    duplicate_mask = (
        values.notna()
        & values.duplicated(keep=False)
    )

    duplicate_records = full.loc[
        duplicate_mask
    ]

    duplicate_records.to_csv(
        OUTPUT / f"duplicate_{column}.csv",
        index=False
    )

pd.DataFrame(identifier_results).to_csv(
    OUTPUT / "identifier_audit.csv",
    index=False
)

# ==========================================
# 7. MISSING DATA AUDIT
# ==========================================

missing = pd.DataFrame({
    "Original_Missing": full.isna().sum(),
    "Modeling_Missing": df.isna().sum()
})

missing["Original_Missing_Percentage"] = (
    missing["Original_Missing"]
    / len(full) * 100
)

missing["Modeling_Missing_Percentage"] = (
    missing["Modeling_Missing"]
    / len(df) * 100
)

missing.to_csv(
    OUTPUT / "missing_data_audit.csv"
)

print("\n===== KEY MISSING DATA =====")

for column in [
    "SMILES",
    FP,
    TARGET,
    VIABILITY
]:

    print(
        f"{column}: "
        f"{full[column].isna().sum()} missing"
    )

# ==========================================
# 8. ORIGINAL ASSAY DISTRIBUTIONS
# ==========================================

print("\n===== ORIGINAL ANTAGONIST ACTIVITY =====")

print(
    full[TARGET].value_counts(dropna=False)
)

print("\n===== ORIGINAL CELL VIABILITY =====")

print(
    full[VIABILITY].value_counts(dropna=False)
)

# ==========================================
# 9. MODELING DATASET DISTRIBUTIONS
# ==========================================

print("\n===== MODELING ANTAGONIST ACTIVITY =====")

print(
    df[TARGET].value_counts(dropna=False)
)

print("\n===== ANTAGONIST CLASS PERCENTAGES =====")

print(
    (
        df[TARGET].value_counts(
            normalize=True,
            dropna=False
        ) * 100
    ).round(2)
)

print("\n===== MODELING CELL VIABILITY =====")

print(
    df[VIABILITY].value_counts(dropna=False)
)

print("\n===== VIABILITY FLAGS =====")

print(
    df["Viability_Flag"].value_counts(
        dropna=False
    )
)

# Save activity distributions

activity_distribution = pd.DataFrame({
    "Original_Count":
        full[TARGET].value_counts(dropna=False),
    "Modeling_Count":
        df[TARGET].value_counts(dropna=False)
})

activity_distribution.to_csv(
    OUTPUT / "activity_distribution.csv"
)

viability_distribution = pd.DataFrame({
    "Original_Count":
        full[VIABILITY].value_counts(dropna=False),
    "Modeling_Count":
        df[VIABILITY].value_counts(dropna=False)
})

viability_distribution.to_csv(
    OUTPUT / "viability_distribution.csv"
)

# ==========================================
# 10. ACTIVITY AND VIABILITY RELATIONSHIP
# ==========================================

viability_counts = pd.crosstab(
    df[TARGET],
    df["Viability_Flag"]
)

viability_percentages = (
    viability_counts.div(
        viability_counts.sum(axis=1),
        axis=0
    ) * 100
)

print("\n===== VIABILITY COUNTS =====")
print(viability_counts)

print("\n===== VIABILITY PERCENTAGES =====")
print(viability_percentages.round(2))

viability_counts.to_csv(
    OUTPUT / "viability_counts.csv"
)

viability_percentages.to_csv(
    OUTPUT / "viability_percentages.csv"
)

# Calculate descriptive viability-hit prevalence

active = df[df[TARGET] == "active"]

inactive = df[df[TARGET] == "inactive"]

active_known = active[
    active[VIABILITY].isin(
        ["active", "inactive"]
    )
]

inactive_known = inactive[
    inactive[VIABILITY].isin(
        ["active", "inactive"]
    )
]

active_viability_rate = (
    active_known[VIABILITY] == "active"
).mean()

inactive_viability_rate = (
    inactive_known[VIABILITY] == "active"
).mean()

if inactive_viability_rate > 0:

    prevalence_ratio = (
        active_viability_rate
        / inactive_viability_rate
    )

else:
    prevalence_ratio = float("nan")

viability_summary = {
    "Active_Records_with_Known_Viability":
        len(active_known),
    "Inactive_Records_with_Known_Viability":
        len(inactive_known),
    "Active_Group_Viability_Hit_Percentage":
        active_viability_rate * 100,
    "Inactive_Group_Viability_Hit_Percentage":
        inactive_viability_rate * 100,
    "Viability_Hit_Prevalence_Ratio":
        prevalence_ratio
}

print("\n===== VIABILITY ASSOCIATION =====")

for key, value in viability_summary.items():
    print(f"{key}: {value:.4f}")

pd.DataFrame([viability_summary]).to_csv(
    OUTPUT / "viability_association.csv",
    index=False
)

# ==========================================
# 11. PAIRED TOXCAST COLUMN AUDIT
# ==========================================

column_pairs = [
    (
        "TOXCAST ACTIVE_BLA_Ratio",
        "TOXCAST ACTIVE_BLA_Viability"
    ),
    (
        "TOXCAST TOTAL_BLA_Ratio",
        "TOXCAST TOTAL_BLA_Viability"
    ),
    (
        "% TOXCAST ACTIVE_BLA_Ratio",
        "% TOXCAST ACTIVE_BLA_Viability"
    )
]

paired_results = []

print("\n===== PAIRED TOXCAST COLUMNS =====")

for ratio_col, viability_col in column_pairs:

    if (
        ratio_col not in full.columns
        or viability_col not in full.columns
    ):
        print(f"Missing column pair: {ratio_col}")
        continue

    left = full[ratio_col]
    right = full[viability_col]

    both_missing = left.isna() & right.isna()

    comparable = left.notna() & right.notna()

    identical = (
        comparable
        & left.eq(right).fillna(False)
    )

    different = (
        comparable & ~identical
    )

    one_missing = left.isna() ^ right.isna()

    result = {
        "Ratio_Column": ratio_col,
        "Viability_Column": viability_col,
        "Total_Records": len(full),
        "Identical_Nonmissing_Records":
            identical.sum(),
        "Different_Nonmissing_Records":
            different.sum(),
        "Both_Missing": both_missing.sum(),
        "One_Missing": one_missing.sum(),
        "Identical_Percentage":
            identical.sum() / len(full) * 100
    }

    paired_results.append(result)

    print(f"\n{ratio_col}")
    print(f"Identical records: {identical.sum()}")
    print(f"Different records: {different.sum()}")
    print(f"Both missing: {both_missing.sum()}")
    print(f"One missing: {one_missing.sum()}")

pd.DataFrame(paired_results).to_csv(
    OUTPUT / "paired_toxcast_column_audit.csv",
    index=False
)

# ==========================================
# 12. COMPLETION
# ==========================================

print("\n==========================================")
print("DATASET AUDIT COMPLETE")
print("==========================================")

print("Original datasets preserved.")
print("No classifiers were retrained.")
print("Results saved to:")
print(OUTPUT)
