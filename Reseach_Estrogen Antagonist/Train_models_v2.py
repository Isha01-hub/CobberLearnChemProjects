from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.error")

# 1. Load dataset
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Results_v2"
OUTPUT.mkdir(exist_ok=True)

CSV_PATH = Path(
    HERE / "Master_BLA_8000(in) (1).csv"
)

df = pd.read_csv(CSV_PATH, dtype=str)

TARGET = "HIT CALL_BLA_Ratio"
VIABILITY = "HIT CALL_BLA_Viability"
SMILES = "SMILES"
FP = "Morgan_Fingerprint"

print("\n===== ORIGINAL DATASET =====")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# 2. Normalize assay labels
df[TARGET] = df[TARGET].str.strip().str.lower()
df[VIABILITY] = df[VIABILITY].str.strip().str.lower()

print("\n===== ANTAGONIST ACTIVITY =====")
print(df[TARGET].value_counts(dropna=False))

print("\n===== CELL VIABILITY =====")
print(df[VIABILITY].value_counts(dropna=False))

print("\n===== MISSING DATA =====")
print("Missing SMILES:", df[SMILES].isna().sum())
print("Missing fingerprints:", df[FP].isna().sum())
print("Missing outcomes:", df[TARGET].isna().sum())
print("Missing viability:", df[VIABILITY].isna().sum())

# 3. Validate molecular structures
def canonicalize(smiles):
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)

df["Canonical_SMILES"] = df[SMILES].apply(canonicalize)

# 4. Validate existing fingerprints
def valid_fingerprint(value):
    if pd.isna(value):
        return False
    value = str(value).strip()
    return len(value) == 2048 and set(value) <= {"0", "1"}

df["Valid_Fingerprint"] = df[FP].apply(valid_fingerprint)

df["Valid_Outcome"] = df[TARGET].isin(
    ["active", "inactive"]
)

# 5. Flag viability results
df["Viability_Flag"] = df[VIABILITY].map({
    "active": "Potential cytotoxicity",
    "inactive": "No active viability hit"
}).fillna("Unknown viability")

# 6. Define eligible records
eligible = (
    df["Canonical_SMILES"].notna()
    & df["Valid_Outcome"]
)

clean = df.loc[eligible].copy()

# 7. Identify repeated structures
duplicates = clean["Canonical_SMILES"].duplicated().sum()

conflicts = (
    clean.groupby("Canonical_SMILES")[TARGET]
    .nunique()
)

conflicts = conflicts[conflicts > 1]

print("\n===== STRUCTURE QUALITY CONTROL =====")
print("Missing or invalid structures:",
      df["Canonical_SMILES"].isna().sum())
print("Valid existing fingerprints:",
      df["Valid_Fingerprint"].sum())
print("Repeated structures:", duplicates)
print("Structures with conflicting labels:",
      len(conflicts))

# 8. Regenerate consistent Morgan fingerprints
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)

def generate_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return generator.GetFingerprint(mol).ToBitString()

clean[FP] = clean["Canonical_SMILES"].apply(
    generate_fingerprint
)

# 9. Final dataset summary
print("\n===== MODELING DATASET =====")
print("Eligible records:", len(clean))
print("Excluded records:", len(df) - len(clean))

print("\nClass distribution:")
print(clean[TARGET].value_counts())

print("\nClass percentages:")
print(
    clean[TARGET].value_counts(normalize=True) * 100
)

print("\nViability flags:")
print(clean["Viability_Flag"].value_counts())

print("\n===== ACTIVITY VS VIABILITY =====")
cross_table = pd.crosstab(
    clean[TARGET],
    clean["Viability_Flag"]
)

print(cross_table)

# 10. Save audited datasets
df.to_csv(
    OUTPUT / "full_assay_audit.csv",
    index=False
)

clean.to_csv(
    OUTPUT / "modeling_dataset.csv",
    index=False
)

cross_table.to_csv(
    OUTPUT / "activity_viability_table.csv"
)

print("\n===== COMPLETE =====")
print("Files saved to:", OUTPUT)

