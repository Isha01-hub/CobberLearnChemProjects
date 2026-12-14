
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_WORKBOOK = (
    PROJECT_DIR / "Environmental_candidate_panel (2).xlsx"
)

ASSAY_FILE = (
    PROJECT_DIR / "Results_v2" / "full_assay_audit.csv"
)

MODELING_FILE = (
    PROJECT_DIR / "Results_v2" / "modeling_dataset.csv"
)

MODEL_DIR = PROJECT_DIR / "Results_v3" / "Final_Model"

MODEL_FILE = MODEL_DIR / "selected_model.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.json"

OUTPUT_DIR = (
    PROJECT_DIR / "Results_v3" / "Candidate_Screening"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_WORKBOOK = (
    OUTPUT_DIR / "Environmental_candidate_screening_v3.xlsx"
)

OUTPUT_CSV = (
    OUTPUT_DIR / "candidate_screening_results.csv"
)


# ============================================================
# 2. VERIFY REQUIRED FILES
# ============================================================

print("\n===== REQUIRED FILES =====")

for path in [
    INPUT_WORKBOOK,
    ASSAY_FILE,
    MODELING_FILE,
    MODEL_FILE,
    METADATA_FILE
]:

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    print(f"Found: {path.name}")


# ============================================================
# 3. LOAD FINAL MODEL AND METADATA
# ============================================================

model = joblib.load(MODEL_FILE)

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

cutoff = float(metadata["cutoff"])
radius = int(metadata["fingerprint_radius"])
n_bits = int(metadata["fingerprint_bits"])
use_chirality = metadata["fingerprint_use_chirality"]

if metadata["model_version"] != "v3":
    raise ValueError("Unexpected model version.")

if metadata["score_type"] != "decision_function":
    raise ValueError("Unexpected model score type.")

if model.n_features_in_ != n_bits:
    raise ValueError("Fingerprint dimension mismatch.")

if list(model.classes_) != [0, 1]:
    raise ValueError("Unexpected model class mapping.")

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=radius,
    fpSize=n_bits,
    includeChirality=use_chirality
)

print("\n===== FINAL MODEL =====")

print("Model:", metadata["model_name"])
print("Version:", metadata["model_version"])
print("Cutoff:", cutoff)
print("Fingerprint radius:", radius)
print("Fingerprint bits:", n_bits)


# ============================================================
# 4. LOAD DATASETS
# ============================================================

assay = pd.read_csv(
    ASSAY_FILE,
    dtype=str,
    keep_default_na=False
)

modeling = pd.read_csv(
    MODELING_FILE,
    dtype=str,
    keep_default_na=False
)

panel = pd.read_excel(
    INPUT_WORKBOOK,
    sheet_name="Student panel",
    dtype=str,
    keep_default_na=False
)

identities = pd.read_excel(
    INPUT_WORKBOOK,
    sheet_name="Identities",
    dtype=str,
    keep_default_na=False
)

for df in [assay, modeling, panel, identities]:
    df.columns = df.columns.str.strip()

if len(panel) != 20:
    raise ValueError(
        f"Expected 20 candidates, found {len(panel)}."
    )

if len(identities) != 20:
    raise ValueError(
        f"Expected 20 identities, found {len(identities)}."
    )

if len(assay) != 8305:
    raise ValueError("Unexpected full assay dataset size.")

if len(modeling) != 7873:
    raise ValueError("Unexpected modeling dataset size.")

print("\n===== DATASETS =====")

print("Full assay records:", len(assay))
print("Modeling records:", len(modeling))
print("Candidate records:", len(panel))
print("Identity records:", len(identities))


# ============================================================
# 5. REQUIRED DATASET COLUMNS
# ============================================================

TARGET = metadata["target"]

# Explicit binary viability column.
# Do not use the continuous hit-call column.

VIABILITY = "HIT CALL_BLA_Viability"

FP = "Morgan_Fingerprint"

required_assay_columns = [
    "DTXSID",
    "CASRN",
    TARGET,
    VIABILITY
]

for column in required_assay_columns:

    if column not in assay.columns:

        raise ValueError(
            f"Required assay column missing: {column}\n"
            f"Available columns: {list(assay.columns)}"
        )

if FP not in modeling.columns:

    raise ValueError(
        f"Required fingerprint column missing: {FP}\n"
        f"Available columns: {list(modeling.columns)}"
    )

required_panel_columns = [
    "Candidate",
    "CAS RN",
    "EPA DTXSID",
    "Environmental basis",
    "Evidence source",
    "Selected endpoint / ID",
    "Endpoint record status",
    "Observed assay call",
    "Paired viability",
    "Model structure overlap",
    "Model score",
    "Model rank",
    "Recommend?",
    "Justification / source"
]

for column in required_panel_columns:

    if column not in panel.columns:
        raise ValueError(
            f"Required workbook column missing: {column}"
        )

required_identity_columns = [
    "Candidate",
    "PubChem connectivity SMILES"
]

for column in required_identity_columns:

    if column not in identities.columns:
        raise ValueError(
            f"Required identity column missing: {column}"
        )

print("\n===== DATASET COLUMNS =====")

print("Activity:", TARGET)
print("Viability:", VIABILITY)
print("Fingerprint:", FP)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def clean(value):

    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def normalized(value):

    return clean(value).upper()


def candidate_key(value):

    return clean(value).casefold()


def valid_dtxsid(value):

    return bool(
        re.fullmatch(
            r"DTXSID\d+",
            normalized(value)
        )
    )


def valid_cas(value):

    value = clean(value)

    if not re.fullmatch(
        r"\d{2,7}-\d{2}-\d",
        value
    ):
        return False

    digits = value.replace("-", "")

    checksum = sum(
        int(digit) * position
        for position, digit in enumerate(
            reversed(digits[:-1]),
            start=1
        )
    )

    return checksum % 10 == int(digits[-1])


def interpret_hit(value):

    value = normalized(value)

    if value in {"1", "1.0", "ACTIVE"}:
        return "ACTIVE"

    if value in {"0", "0.0", "INACTIVE"}:
        return "INACTIVE"

    return "UNKNOWN"


def valid_fingerprint(value):

    value = clean(value)

    return (
        len(value) == n_bits
        and set(value) <= {"0", "1"}
    )


def make_fingerprint(smiles):

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError("Invalid SMILES.")

    if molecule.GetNumAtoms() == 0:
        raise ValueError("Empty molecular structure.")

    canonical = Chem.MolToSmiles(
        molecule,
        canonical=True
    )

    molecule = Chem.MolFromSmiles(canonical)

    fingerprint = generator.GetFingerprint(molecule)

    bit_string = fingerprint.ToBitString()

    if not valid_fingerprint(bit_string):
        raise ValueError("Invalid generated fingerprint.")

    array = np.array(
        [int(bit) for bit in bit_string],
        dtype=np.float32
    ).reshape(1, -1)

    return canonical, bit_string, array


# ============================================================
# 7. VERIFY EXISTING FINGERPRINTS
# ============================================================

valid_fp = modeling[FP].apply(valid_fingerprint)

if not valid_fp.all():

    raise ValueError(
        "Invalid fingerprints detected in modeling dataset."
    )

known_fingerprints = set(modeling[FP])

print("\n===== FINGERPRINT INTEGRITY =====")

print("Valid fingerprints:", int(valid_fp.sum()))
print("Unique fingerprints:", len(known_fingerprints))


# ============================================================
# 8. PREPARE IDENTIFIER LOOKUPS
# ============================================================

assay_dtxsid = assay["DTXSID"].map(normalized)
assay_cas = assay["CASRN"].map(clean)

identities["_candidate_key"] = (
    identities["Candidate"].map(candidate_key)
)

panel["_candidate_key"] = (
    panel["Candidate"].map(candidate_key)
)

if identities["_candidate_key"].duplicated().any():

    raise ValueError(
        "Duplicate candidate names in Identities sheet."
    )

if panel["_candidate_key"].duplicated().any():

    raise ValueError(
        "Duplicate candidate names in Student panel."
    )

if set(panel["_candidate_key"]) != set(
    identities["_candidate_key"]
):

    raise ValueError(
        "Candidate names do not match between worksheets."
    )

identity_lookup = identities.set_index(
    "_candidate_key"
)


# ============================================================
# 9. SCREEN ALL CANDIDATES
# ============================================================

results = []

print("\n===== CANDIDATE SCREENING =====")

for _, row in panel.iterrows():

    name = clean(row["Candidate"])
    dtxsid = normalized(row["EPA DTXSID"])
    cas = clean(row["CAS RN"])
    key = candidate_key(name)

    result = {
        "Candidate": name,
        "CAS RN": cas,
        "EPA DTXSID": dtxsid,
        "Selected endpoint / ID": metadata["assay"],
        "Endpoint record status": "",
        "Observed assay call": "",
        "Paired viability": "",
        "Model structure overlap": "Not assessed",
        "Model score": None,
        "Model rank": None,
        "Predicted classification": "",
        "Canonical SMILES": "",
        "Identity review": "Pending",
        "Recommend?": "Pending review",
        "Justification / source": "",
        "Screening notes": ""
    }

    dtx_matches = set(
        assay.index[assay_dtxsid == dtxsid]
    ) if valid_dtxsid(dtxsid) else set()

    cas_matches = set(
        assay.index[assay_cas == cas]
    ) if valid_cas(cas) else set()

    matches = dtx_matches | cas_matches

    # --------------------------------------------------------
    # CASE A: AMBIGUOUS IDENTIFIER MATCH
    # --------------------------------------------------------

    if len(matches) > 1:

        result["Endpoint record status"] = (
            "Ambiguous identifier match"
        )

        result["Screening notes"] = (
            "Multiple assay records matched. "
            "Manual identity review required."
        )

    # --------------------------------------------------------
    # CASE B: EXISTING ASSAY RECORD
    # --------------------------------------------------------

    elif len(matches) == 1:

        record = assay.loc[next(iter(matches))]

        conflicting_dtx = (
            valid_dtxsid(dtxsid)
            and valid_dtxsid(record["DTXSID"])
            and dtxsid != normalized(record["DTXSID"])
        )

        conflicting_cas = (
            valid_cas(cas)
            and valid_cas(record["CASRN"])
            and cas != clean(record["CASRN"])
        )

        if conflicting_dtx or conflicting_cas:

            result["Endpoint record status"] = (
                "Conflicting identifiers"
            )

            result["Screening notes"] = (
                "Candidate identifiers disagree with "
                "the matched assay record."
            )

        else:

            result["Endpoint record status"] = (
                "Measured record found"
            )

            result["Observed assay call"] = (
                interpret_hit(record[TARGET])
            )

            result["Paired viability"] = (
                interpret_hit(record[VIABILITY])
            )

            result["Identity review"] = (
                "Local identifier match"
            )

            result["Recommend?"] = (
                "Not eligible - existing record"
            )

            result["Screening notes"] = (
                "Measured record retrieved. "
                "No model prediction generated."
            )

    # --------------------------------------------------------
    # CASE C: NO LOCAL ASSAY RECORD
    # --------------------------------------------------------

    else:

        result["Endpoint record status"] = (
            "No record in local assay dataset"
        )

        if not (
            valid_dtxsid(dtxsid)
            or valid_cas(cas)
        ):

            result["Screening notes"] = (
                "No valid chemical identifier. "
                "Manual review required."
            )

        elif key not in identity_lookup.index:

            result["Screening notes"] = (
                "No corresponding identity record."
            )

        else:

            identity = identity_lookup.loc[key]

            smiles = clean(
                identity["PubChem connectivity SMILES"]
            )

            if not smiles:

                result["Screening notes"] = (
                    "Missing molecular structure."
                )

            else:

                try:

                    canonical, bit_string, array = (
                        make_fingerprint(smiles)
                    )

                    result["Canonical SMILES"] = canonical

                    if bit_string in known_fingerprints:

                        result["Model structure overlap"] = (
                            "Identical fingerprint found"
                        )

                        result["Recommend?"] = (
                            "Pending overlap review"
                        )

                        result["Screening notes"] = (
                            "Fingerprint overlaps with "
                            "the existing modeling dataset. "
                            "Excluded from provisional ranking."
                        )

                    else:

                        result["Model structure overlap"] = (
                            "No identical fingerprint found"
                        )

                        score = float(
                            model.decision_function(array)[0]
                        )

                        if not np.isfinite(score):
                            raise ValueError(
                                "Non-finite model score."
                            )

                        result["Model score"] = score

                        result["Predicted classification"] = (
                            "ACTIVE"
                            if score >= cutoff
                            else "INACTIVE"
                        )

                        result["Identity review"] = (
                            "Structure parsed; identity "
                            "verification pending"
                        )

                        result["Screening notes"] = (
                            "Provisional prediction. "
                            "Confirm chemical identity and "
                            "endpoint coverage before selection."
                        )

                except Exception as error:

                    result["Screening notes"] = (
                        f"Prediction failed: {error}"
                    )

    results.append(result)

    print(
        f"{name}: "
        f"{result['Endpoint record status']} | "
        f"Score: {result['Model score']}"
    )


# ============================================================
# 10. PROVISIONAL RANKING
# ============================================================

results_df = pd.DataFrame(results)

eligible = results_df[
    results_df["Model score"].notna()
].sort_values(
    "Model score",
    ascending=False,
    kind="stable"
)

for rank, index in enumerate(
    eligible.index,
    start=1
):

    results_df.loc[index, "Model rank"] = rank

ranked = results_df[
    results_df["Model score"].notna()
].sort_values("Model rank")

print("\n===== PROVISIONAL RANKING =====")

if ranked.empty:

    print("No provisionally eligible candidates.")

else:

    print(
        ranked[
            [
                "Model rank",
                "Candidate",
                "Model score",
                "Predicted classification"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 11. EXPORT CSV RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# 12. COMPLETE COPY OF ORIGINAL WORKBOOK
# ============================================================

workbook = load_workbook(INPUT_WORKBOOK)

sheet = workbook["Student panel"]

headers = {
    clean(cell.value): cell.column
    for cell in sheet[1]
    if cell.value is not None
}

update_columns = [
    "Selected endpoint / ID",
    "Endpoint record status",
    "Observed assay call",
    "Paired viability",
    "Model structure overlap",
    "Model score",
    "Model rank",
    "Recommend?",
    "Justification / source"
]

extra_columns = [
    "Predicted classification",
    "Canonical SMILES",
    "Identity review",
    "Screening notes"
]

for column in extra_columns:

    if column not in headers:

        column_number = sheet.max_column + 1

        sheet.cell(
            row=1,
            column=column_number,
            value=column
        )

        headers[column] = column_number

result_lookup = {
    candidate_key(item["Candidate"]): item
    for item in results
}

rank_lookup = {
    candidate_key(item["Candidate"]): item["Model rank"]
    for _, item in results_df.iterrows()
}

for row_number in range(2, sheet.max_row + 1):

    name = sheet.cell(
        row=row_number,
        column=headers["Candidate"]
    ).value

    key = candidate_key(name)

    if key not in result_lookup:
        continue

    result = result_lookup[key]

    for column in update_columns + extra_columns:

        if column == "Model rank":

            value = rank_lookup[key]

        else:

            value = result.get(column)

        if value is not None and pd.isna(value):
            value = None

        if column == "Model rank" and value is not None:
            value = int(value)

        if column == "Justification / source" and not value:
            continue

        cell = sheet.cell(
            row=row_number,
            column=headers[column]
        )

        cell.value = value

        if column == "Model score":

            cell.number_format = "0.000000"


# ============================================================
# 13. CREATE RANKED CANDIDATE WORKSHEET
# ============================================================

if "Provisional ranking" in workbook.sheetnames:

    del workbook["Provisional ranking"]

rank_sheet = workbook.create_sheet(
    "Provisional ranking"
)

rank_columns = [
    "Model rank",
    "Candidate",
    "CAS RN",
    "EPA DTXSID",
    "Model score",
    "Predicted classification",
    "Environmental basis",
    "Evidence source",
    "Identity review",
    "Screening notes"
]

rank_sheet.append(rank_columns)

panel_lookup = panel.set_index(
    "_candidate_key"
)

for _, item in ranked.iterrows():

    original = panel_lookup.loc[
        candidate_key(item["Candidate"])
    ]

    rank_sheet.append([
        int(item["Model rank"]),
        item["Candidate"],
        item["CAS RN"],
        item["EPA DTXSID"],
        float(item["Model score"]),
        item["Predicted classification"],
        original["Environmental basis"],
        original["Evidence source"],
        item["Identity review"],
        item["Screening notes"]
    ])

for cell in rank_sheet["E"][1:]:

    cell.number_format = "0.000000"


# ============================================================
# 14. WORKBOOK FORMATTING
# ============================================================

for ws in [sheet, rank_sheet]:

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            "solid",
            fgColor="17365D"
        )

        cell.alignment = Alignment(
            wrap_text=True,
            vertical="center"
        )

        ws.column_dimensions[
            cell.column_letter
        ].width = 25

    ws.row_dimensions[1].height = 32

    for row in ws.iter_rows(min_row=2):

        for cell in row:

            cell.alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

workbook.save(OUTPUT_WORKBOOK)
workbook.close()


# ============================================================
# 15. VERIFY EXPORTED WORKBOOK
# ============================================================

verification = load_workbook(
    OUTPUT_WORKBOOK,
    read_only=True,
    data_only=True
)

if verification["Student panel"].max_row != 21:

    verification.close()

    raise ValueError(
        "Unexpected exported candidate row count."
    )

print("\nExported workbook verification passed.")

verification.close()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n===== SCREENING SUMMARY =====")

print("Total candidates:", len(results_df))

print(
    results_df["Endpoint record status"]
    .value_counts()
    .to_string()
)

print(
    "\nProvisionally ranked candidates:",
    len(ranked)
)

print(
    "Predicted active:",
    int(
        (
            ranked["Predicted classification"]
            == "ACTIVE"
        ).sum()
    )
)

print(
    "Predicted inactive:",
    int(
        (
            ranked["Predicted classification"]
            == "INACTIVE"
        ).sum()
    )
)

print(
    "Identical fingerprint overlaps:",
    int(
        (
            results_df["Model structure overlap"]
            == "Identical fingerprint found"
        ).sum()
    )
)

print("\nFinal recommendations: Pending evidence review.")

print("\n===== OUTPUT FILES =====")

print(OUTPUT_WORKBOOK)
print(OUTPUT_CSV)

print("\n==========================================")
print("CANDIDATE SCREENING COMPLETE")
print("==========================================")

print("Original workbook preserved.")
print("Original Results_v2 preserved.")
print("Final model unchanged.")
print("Locked classification cutoff unchanged.")
