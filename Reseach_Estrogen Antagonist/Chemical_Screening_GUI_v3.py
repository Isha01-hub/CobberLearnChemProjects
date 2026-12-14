# ============================================================
# CHEMICAL SCREENING GUI - VERSION 3
# Tox21 ER alpha BLA Antagonist Activity
# ============================================================

import json
import re
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ASSAY_FILE = (
    BASE_DIR / "Results_v2" / "full_assay_audit.csv"
)

MODEL_DIR = BASE_DIR / "Results_v3" / "Final_Model"

MODEL_FILE = MODEL_DIR / "selected_model.joblib"

METADATA_FILE = MODEL_DIR / "model_metadata.json"


# ============================================================
# 2. LOAD DATA AND FINAL MODEL
# ============================================================

def load_resources():

    for path in [ASSAY_FILE, MODEL_FILE, METADATA_FILE]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found:\n{path}"
            )

    assay_data = pd.read_csv(
        ASSAY_FILE,
        dtype=str,
        low_memory=False
    )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    model = joblib.load(MODEL_FILE)

    required_columns = [
        "DTXSID",
        "CASRN",
        metadata["target"],
        "HIT CALL_BLA_Viability"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in assay_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing assay columns: {missing_columns}"
        )

    if metadata["score_type"] != "decision_function":

        raise ValueError(
            "Unexpected model score type."
        )

    if model.n_features_in_ != metadata["fingerprint_bits"]:

        raise ValueError(
            "Model and fingerprint dimensions do not match."
        )

    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected model class mapping."
        )

    return assay_data, model, metadata


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def normalize_identifier(value):

    if pd.isna(value):
        return ""

    return str(value).strip().upper()


def validate_identifier(identifier, identifier_type):
    identifier = normalize_identifier(identifier)
    if not identifier:
        return False, "Enter a DTXSID or CASRN."
    if identifier_type == "DTXSID":
        if not re.fullmatch(r"DTXSID[0-9]{7,}", identifier):
            return False, "Invalid DTXSID format. Example: DTXSID0020232"
    elif identifier_type == "CASRN":
        if not re.fullmatch(r"[0-9]{2,7}-[0-9]{2}-[0-9]", identifier):
            return False, "Invalid CASRN format. Example: 58-08-2"
        digits = identifier.replace("-", "")
        checksum = sum(i * int(d) for i, d in enumerate(reversed(digits[:-1]), 1)) % 10
        if checksum != int(digits[-1]):
            return False, "Invalid CASRN check digit. Verify the identifier."
    else:
        return False, "Unsupported identifier type."
    return True, ""


def display_value(value):

    if pd.isna(value):
        return "Not available"

    value = str(value).strip()

    return value if value else "Not available"


def get_record_value(record, possible_columns):

    for column in possible_columns:

        if column in record.index:

            value = display_value(record[column])

            if value != "Not available":
                return value

    return "Not available"


# ============================================================
# 4. SEARCH FULL ASSAY DATASET
# ============================================================

def search_assay(identifier, identifier_type):

    identifier = normalize_identifier(identifier)

    matches = ASSAY_DATA[
        ASSAY_DATA[identifier_type]
        .map(normalize_identifier)
        == identifier
    ]

    return matches


# ============================================================
# 5. RETRIEVE STRUCTURE FROM PUBCHEM
# ============================================================

def retrieve_pubchem_smiles(identifier):

    encoded_identifier = quote(
        identifier.strip(),
        safe=""
    )

    base_url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    )

    cid_url = (
        f"{base_url}/compound/name/"
        f"{encoded_identifier}/cids/JSON"
    )

    try:

        with urlopen(cid_url, timeout=10) as response:

            cid_data = json.loads(
                response.read().decode("utf-8")
            )

        cids = cid_data.get(
            "IdentifierList", {}
        ).get("CID", [])

        if len(cids) != 1:

            return None, (
                "No unique PubChem compound was resolved. "
                "Provide a verified SMILES structure."
            )

        cid = cids[0]

        property_url = (
            f"{base_url}/compound/cid/{cid}/"
            "property/CanonicalSMILES,IsomericSMILES/JSON"
        )

        with urlopen(
            property_url,
            timeout=10
        ) as response:

            property_data = json.loads(
                response.read().decode("utf-8")
            )

        properties = property_data[
            "PropertyTable"
        ]["Properties"][0]

        smiles = (
            properties.get("SMILES")
            or properties.get("IsomericSMILES")
            or properties.get("ConnectivitySMILES")
            or properties.get("CanonicalSMILES")
        )

        if not smiles:

            return None, (
                "PubChem did not return a usable SMILES."
            )

        return smiles, f"PubChem CID: {cid}"

    except Exception as error:

        return None, (
            f"Automatic structure retrieval failed: {error}"
        )


# ============================================================
# 6. GENERATE MOLECULAR FINGERPRINT
# ============================================================

def generate_fingerprint(smiles):

    if not smiles or not smiles.strip():

        raise ValueError(
            "No SMILES structure was provided."
        )

    molecule = Chem.MolFromSmiles(
        smiles.strip()
    )

    if molecule is None:

        raise ValueError(
            "The supplied SMILES could not be parsed."
        )

    if molecule.GetNumAtoms() == 0:

        raise ValueError(
            "The supplied structure contains no atoms."
        )

    canonical_smiles = Chem.MolToSmiles(
        molecule,
        canonical=True
    )

    molecule = Chem.MolFromSmiles(
        canonical_smiles
    )

    generator = (
        rdFingerprintGenerator.GetMorganGenerator(
            radius=METADATA["fingerprint_radius"],
            fpSize=METADATA["fingerprint_bits"],
            includeChirality=METADATA[
                "fingerprint_use_chirality"
            ]
        )
    )

    fingerprint = generator.GetFingerprint(
        molecule
    )

    features = np.zeros(
        METADATA["fingerprint_bits"],
        dtype=np.int32
    )

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        features
    )

    features = features.astype(
        np.float32
    ).reshape(1, -1)

    return features, canonical_smiles


# ============================================================
# 7. PREDICT ACTIVITY
# ============================================================

def predict_activity(smiles):

    features, canonical_smiles = (
        generate_fingerprint(smiles)
    )

    score = float(
        MODEL.decision_function(features)[0]
    )

    if not np.isfinite(score):

        raise ValueError(
            "The model returned a non-finite score."
        )

    cutoff = float(METADATA["cutoff"])

    classification = (
        "Active" if score >= cutoff
        else "Inactive"
    )

    return score, classification, canonical_smiles


# ============================================================
# 8. GUI CLASS
# ============================================================

class ChemicalScreeningGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Tox21 Chemical Screening Tool - Version 3"
        )

        self.root.geometry("900x780")
        self.root.minsize(760, 650)

        self.root.configure(bg="#F1F5F9")

        self.identifier_type = tk.StringVar(
            value="DTXSID"
        )

        self.identifier = tk.StringVar()

        self.smiles = tk.StringVar()

        self.status = tk.StringVar(
            value="Ready for chemical screening."
        )

        self.create_interface()


    # --------------------------------------------------------
    # CREATE INTERFACE
    # --------------------------------------------------------

    def create_interface(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=8
        )

        style.configure(
            "TLabel",
            font=("Segoe UI", 10)
        )

        style.configure(
            "TLabelframe.Label",
            font=("Segoe UI", 11, "bold")
        )

        header = tk.Frame(
            self.root,
            bg="#16324F",
            padx=20,
            pady=20
        )

        header.pack(fill="x")

        tk.Label(
            header,
            text="Chemical Screening Tool",
            font=("Segoe UI", 23, "bold"),
            fg="white",
            bg="#16324F"
        ).pack(anchor="w")

        tk.Label(
            header,
            text=(
                "Tox21 Estrogen Receptor Alpha "
                "BLA Antagonist Assay"
            ),
            font=("Segoe UI", 12),
            fg="#DCE7F2",
            bg="#16324F"
        ).pack(anchor="w", pady=(4, 0))

        main = ttk.Frame(
            self.root,
            padding=15
        )

        main.pack(
            fill="both",
            expand=True
        )

        input_frame = ttk.LabelFrame(
            main,
            text="Chemical Identification",
            padding=12
        )

        input_frame.pack(
            fill="x",
            pady=(0, 10)
        )

        ttk.Label(
            input_frame,
            text="Identifier type:"
        ).grid(
            row=0,
            column=0,
            sticky="w",
            pady=5
        )

        ttk.Combobox(
            input_frame,
            textvariable=self.identifier_type,
            values=["DTXSID", "CASRN"],
            state="readonly",
            width=14
        ).grid(
            row=0,
            column=1,
            sticky="w",
            padx=10
        )

        ttk.Label(
            input_frame,
            text="Chemical identifier:"
        ).grid(
            row=1,
            column=0,
            sticky="w",
            pady=5
        )

        identifier_entry = ttk.Entry(
            input_frame,
            textvariable=self.identifier
        )

        identifier_entry.grid(
            row=1,
            column=1,
            sticky="ew",
            padx=10
        )

        ttk.Label(
            input_frame,
            text="Verified SMILES (optional):"
        ).grid(
            row=2,
            column=0,
            sticky="w",
            pady=5
        )

        ttk.Entry(
            input_frame,
            textvariable=self.smiles
        ).grid(
            row=2,
            column=1,
            sticky="ew",
            padx=10
        )

        input_frame.columnconfigure(
            1,
            weight=1
        )

        ttk.Label(
            input_frame,
            text=(
                "SMILES is only used for chemicals "
                "without a measured assay record."
            ),
            foreground="#475569",
            wraplength=700
        ).grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(6, 0)
        )

        button_frame = ttk.Frame(main)

        button_frame.pack(
            fill="x",
            pady=(0, 10)
        )

        ttk.Button(
            button_frame,
            text="Screen Chemical",
            command=self.screen_chemical
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            button_frame,
            text="Clear",
            command=self.clear
        ).pack(side="left", padx=8)

        ttk.Button(
            button_frame,
            text="Model Information",
            command=self.show_model_information
        ).pack(side="left", padx=8)

        results_frame = ttk.LabelFrame(
            main,
            text="Screening Results",
            padding=8
        )

        results_frame.pack(
            fill="both",
            expand=True
        )

        self.results = ScrolledText(
            results_frame,
            wrap="word",
            font=("Segoe UI", 11),
            padx=12,
            pady=12,
            bg="white",
            fg="#1E293B"
        )

        self.results.pack(
            fill="both",
            expand=True
        )

        self.results.configure(
            state="disabled"
        )

        ttk.Label(
            main,
            textvariable=self.status,
            foreground="#475569",
            wraplength=750
        ).pack(
            anchor="w",
            pady=(8, 0)
        )

        identifier_entry.focus()

        self.root.bind(
            "<Return>",
            lambda event: self.screen_chemical()
        )

        self.write_results(
            "Welcome to the Tox21 Chemical Screening Tool.\n\n"
            "Enter a DTXSID or CASRN to retrieve a measured "
            "assay result or predict activity for an "
            "unmeasured chemical.\n\n"
            "The model is intended for preliminary "
            "screening and prioritization."
        )


    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    def write_results(self, text):

        self.results.configure(
            state="normal"
        )

        self.results.delete("1.0", tk.END)

        self.results.insert(tk.END, text)

        self.results.configure(
            state="disabled"
        )


    # --------------------------------------------------------
    # CLEAR INTERFACE
    # --------------------------------------------------------

    def clear(self):

        self.identifier.set("")
        self.smiles.set("")

        self.write_results("")

        self.status.set(
            "Ready for chemical screening."
        )


    # --------------------------------------------------------
    # MEASURED ASSAY RESULT
    # --------------------------------------------------------

    def display_measured(self, record):

        name = get_record_value(
            record,
            [
                "PREFERRED_NAME",
                "Preferred_Name",
                "Preferred Name",
                "PREFERRED NAME",
                "Name"
            ]
        )

        activity = display_value(
            record[METADATA["target"]]
        )

        viability = display_value(
            record["HIT CALL_BLA_Viability"]
        )

        if viability.lower() == "active":

            viability_flag = (
                "Potential cytotoxicity. "
                "Interpret antagonist activity cautiously."
            )

        elif viability.lower() == "inactive":

            viability_flag = (
                "No active viability hit reported."
            )

        else:

            viability_flag = (
                "Viability information unavailable."
            )

        result = (
            "RESULT SOURCE: EXPERIMENTALLY MEASURED\n"
            "========================================\n\n"
            f"Chemical name: {name}\n"
            f"DTXSID: {display_value(record['DTXSID'])}\n"
            f"CASRN: {display_value(record['CASRN'])}\n\n"
            f"Assay: {METADATA['assay']}\n\n"
            f"Measured antagonist activity: "
            f"{activity.upper()}\n\n"
            f"Measured viability hit: "
            f"{viability.upper()}\n\n"
            f"Viability interpretation:\n"
            f"{viability_flag}\n\n"
            "Interpretation:\n"
            "This result was retrieved from the original "
            "assay dataset. No model prediction was made.\n\n"
            "An assay hit does not establish confirmed "
            "receptor-specific antagonism or environmental "
            "risk."
        )

        self.write_results(result)

        self.status.set(
            "Measured assay record retrieved successfully."
        )


    # --------------------------------------------------------
    # PREDICTED ASSAY RESULT
    # --------------------------------------------------------

    def display_prediction(
        self,
        identifier,
        smiles,
        structure_source
    ):

        score, classification, canonical = (
            predict_activity(smiles)
        )

        cutoff = METADATA["cutoff"]

        if classification == "Active":

            interpretation = (
                "The decision score meets or exceeds the "
                "screening threshold. This chemical may "
                "warrant further experimental evaluation."
            )

        else:

            interpretation = (
                "The decision score is below the screening "
                "threshold. This does not establish that "
                "the chemical is inactive or safe."
            )

        result = (
            "RESULT SOURCE: MODEL PREDICTION\n"
            "========================================\n\n"
            f"Identifier: {identifier}\n"
            f"Structure source: {structure_source}\n\n"
            f"Canonical SMILES:\n{canonical}\n\n"
            f"Model: {METADATA['model_name']}\n"
            f"Model version: {METADATA['model_version']}\n\n"
            f"{METADATA['score_label']}: "
            f"{score:.6f}\n"
            f"Classification threshold: "
            f"{cutoff:.6f}\n\n"
            f"Predicted classification: "
            f"{classification.upper()}\n\n"
            "Measured antagonist activity: Not available\n"
            "Measured viability: Not available\n\n"
            f"Interpretation:\n{interpretation}\n\n"
            "Important limitations:\n"
            "The predicted activity score is an SVM "
            "decision-function value, not a calibrated "
            "probability.\n\n"
            "Predicted assay activity is not evidence of "
            "confirmed toxicity, receptor-specific "
            "antagonism, or environmental risk."
        )

        self.write_results(result)

        self.status.set(
            "Model prediction completed successfully."
        )


    # --------------------------------------------------------
    # SCREENING WORKFLOW
    # --------------------------------------------------------

    def screen_chemical(self):

        identifier = (
            self.identifier.get().strip()
        )

        identifier_type = (
            self.identifier_type.get()
        )

        supplied_smiles = (
            self.smiles.get().strip()
        )

        self.write_results("")
        identifier = normalize_identifier(identifier)
        is_valid, validation_message = validate_identifier(identifier, identifier_type)
        if not is_valid:
            self.write_results(
                "NO SCREENING PERFORMED\n\n"
                f"{validation_message}\n\n"
                "No model prediction was generated."
            )
            self.status.set("Invalid chemical identifier.")
            messagebox.showwarning("Invalid identifier", validation_message)
            return

        self.status.set(
            "Searching the full assay dataset..."
        )

        self.root.update_idletasks()

        try:

            matches = search_assay(
                identifier,
                identifier_type
            )

            # Always prioritize measured assay records.

            if len(matches) == 1:

                self.display_measured(
                    matches.iloc[0]
                )

                return

            if len(matches) > 1:

                self.write_results(
                    "Multiple assay records were found.\n\n"
                    "The chemical identifier must be "
                    "resolved before screening."
                )

                self.status.set(
                    "Ambiguous assay identifier."
                )

                return

            # No measured assay record exists.

            if supplied_smiles:

                self.display_prediction(
                    identifier,
                    supplied_smiles,
                    "User-supplied verified SMILES"
                )

                return

            self.status.set(
                "No measured record found. "
                "Searching PubChem..."
            )

            self.root.update_idletasks()

            retrieved_smiles, source = (
                retrieve_pubchem_smiles(identifier)
            )

            if retrieved_smiles is None:

                self.write_results(
                    "NO PREDICTION GENERATED\n"
                    "================================\n\n"
                    f"Identifier: {identifier}\n\n"
                    "No measured assay record was found.\n\n"
                    f"{source}\n\n"
                    "Enter a verified SMILES structure "
                    "and screen the chemical again."
                )

                self.status.set(
                    "Chemical structure could not be resolved."
                )

                return

            confirmed = messagebox.askyesno(
                "Confirm chemical structure",
                f"Identifier: {identifier}\n"
                f"Source: {source}\n\n"
                f"SMILES:\n{retrieved_smiles}\n\n"
                "Proceed only if you have verified that "
                "this structure matches the requested "
                "chemical.\n\n"
                "Use this structure for prediction?"
            )

            if not confirmed:

                self.status.set(
                    "Prediction cancelled pending "
                    "structure verification."
                )

                return

            self.display_prediction(
                identifier,
                retrieved_smiles,
                source
            )

        except Exception as error:

            self.write_results(
                "SCREENING COULD NOT BE COMPLETED\n\n"
                f"{error}\n\n"
                "No unsupported prediction was generated."
            )

            self.status.set(
                "Screening failed. Review the input."
            )


    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    def show_model_information(self):

        performance = METADATA[
            "holdout_performance"
        ]

        limitations = "\n".join(
            f"- {item}"
            for item in METADATA["limitations"]
        )

        information = (
            "FINAL SCREENING MODEL\n"
            "========================================\n\n"
            f"Classifier: {METADATA['model_name']}\n"
            f"Version: {METADATA['model_version']}\n"
            f"Assay: {METADATA['assay']}\n\n"
            f"Training records: "
            f"{METADATA['training_records']:,}\n"
            f"Holdout records: "
            f"{METADATA['testing_records']:,}\n"
            f"Full assay records: "
            f"{len(ASSAY_DATA):,}\n\n"
            f"Fingerprint: "
            f"{METADATA['fingerprint_type']}\n"
            f"Radius: "
            f"{METADATA['fingerprint_radius']}\n"
            f"Fingerprint bits: "
            f"{METADATA['fingerprint_bits']}\n\n"
            f"Selection criterion: "
            f"{METADATA['selection_criterion']}\n"
            f"Classification cutoff: "
            f"{METADATA['cutoff']:.12f}\n\n"
            "HOLDOUT PERFORMANCE\n"
            "----------------------------------------\n"
            f"Accuracy: "
            f"{performance['Accuracy']:.4f}\n"
            f"Balanced accuracy: "
            f"{performance['Balanced_Accuracy']:.4f}\n"
            f"Precision: "
            f"{performance['Precision']:.4f}\n"
            f"Recall: "
            f"{performance['Recall']:.4f}\n"
            f"Specificity: "
            f"{performance['Specificity']:.4f}\n"
            f"F1-score: "
            f"{performance['F1']:.4f}\n"
            f"F2-score: "
            f"{performance['F2']:.4f}\n"
            f"ROC AUC: "
            f"{performance['ROC_AUC']:.4f}\n"
            f"Average precision: "
            f"{performance['Average_Precision']:.4f}\n\n"
            f"LIMITATIONS\n"
            f"----------------------------------------\n"
            f"{limitations}"
        )

        self.write_results(information)

        self.status.set(
            "Final model information displayed."
        )


# ============================================================
# 9. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    root.withdraw()

    try:

        ASSAY_DATA, MODEL, METADATA = (
            load_resources()
        )

        print("=" * 50)
        print("CHEMICAL SCREENING GUI - VERSION 3")
        print("=" * 50)

        print("Assay records:", len(ASSAY_DATA))

        print("Model:", METADATA["model_name"])

        print("Model version:", METADATA["model_version"])

        print("Locked cutoff:", METADATA["cutoff"])

        print(
            "Fingerprint radius:",
            METADATA["fingerprint_radius"]
        )

        print(
            "Fingerprint bits:",
            METADATA["fingerprint_bits"]
        )

        print("Resources loaded successfully.")
        print("Launching graphical user interface...")

        app = ChemicalScreeningGUI(root)

        root.deiconify()

        root.mainloop()

    except Exception as error:

        messagebox.showerror(
            "Application startup failed",
            str(error)
        )

        root.destroy()

        raise
