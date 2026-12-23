
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

from Bio.PDB import PDBParser, PDBIO, Superimposer
from Bio.SeqUtils import seq1

folder = Path(__file__).resolve().parent

# Select experimental and predicted PDB files
root = tk.Tk()
root.withdraw()

experimental_path = filedialog.askopenfilename(
    title="Select Experimental PDB",
    initialdir=folder,
    filetypes=[("PDB files", "*.pdb")]
)

predicted_path = filedialog.askopenfilename(
    title="Select AlphaFold Prediction",
    initialdir=folder,
    filetypes=[("PDB files", "*.pdb")]
)

root.destroy()

if not experimental_path or not predicted_path:
    raise SystemExit("Both PDB files are required.")

# Load protein structures
parser = PDBParser(QUIET=True)

experimental = parser.get_structure(
    "Experimental", experimental_path
)

predicted = parser.get_structure(
    "AlphaFold", predicted_path
)

# Extract protein residues containing alpha-carbon atoms
def get_residues(structure):
    return [
        residue
        for residue in structure[0].get_residues()
        if residue.id[0] == " " and "CA" in residue
    ]

exp_residues = get_residues(experimental)
pred_residues = get_residues(predicted)

exp_sequence = "".join(
    seq1(r.resname) for r in exp_residues
)

pred_sequence = "".join(
    seq1(r.resname) for r in pred_residues
)

print("CHAPTER 20 - STRUCTURE COMPARISON")
print("=" * 50)

print("\nExperimental structure:")
print("Sequence:", exp_sequence)
print("Residues:", len(exp_residues))
print("Atoms:", len(list(experimental.get_atoms())))

print("\nAlphaFold structure:")
print("Sequence:", pred_sequence)
print("Residues:", len(pred_residues))
print("Atoms:", len(list(predicted.get_atoms())))

# Verify that the sequences match
if exp_sequence != pred_sequence:
    raise ValueError("Protein sequences do not match.")

print("\nProtein sequences match.")

# Extract corresponding alpha-carbon atoms
exp_atoms = [r["CA"] for r in exp_residues]
pred_atoms = [r["CA"] for r in pred_residues]

# Superimpose predicted structure onto experimental
superimposer = Superimposer()
superimposer.set_atoms(exp_atoms, pred_atoms)
superimposer.apply(list(predicted.get_atoms()))

rmsd = superimposer.rms

# Calculate per-residue distances
exp_coords = np.array(
    [atom.coord for atom in exp_atoms]
)

pred_coords = np.array(
    [atom.coord for atom in pred_atoms]
)

distances = np.linalg.norm(
    exp_coords - pred_coords, axis=1
)

# Extract AlphaFold confidence scores
plddt = np.array([
    atom.bfactor for atom in pred_atoms
])

positions = np.arange(1, len(distances) + 1)

# Extension: confidence-distance correlation
correlation = np.corrcoef(plddt, distances)[0, 1]

max_index = int(np.argmax(distances))

if rmsd < 1.0:
    interpretation = "Excellent match"
elif rmsd <= 3.0:
    interpretation = "Good match"
else:
    interpretation = "Notable structural differences"

summary = (
    f"Matched residues: {len(positions)}\n"
    f"C-alpha RMSD: {rmsd:.4f} Angstrom\n"
    f"Interpretation: {interpretation}\n"
    f"Mean pLDDT: {np.mean(plddt):.2f}\n"
    f"Minimum pLDDT: {np.min(plddt):.2f}\n"
    f"Maximum pLDDT: {np.max(plddt):.2f}\n"
    f"Mean residue distance: "
    f"{np.mean(distances):.4f} Angstrom\n"
    f"Largest difference at residue: "
    f"{max_index + 1}\n"
    f"Maximum distance: "
    f"{distances[max_index]:.4f} Angstrom\n"
    f"pLDDT at this residue: "
    f"{plddt[max_index]:.2f}\n"
    f"Confidence-distance correlation: "
    f"{correlation:.4f}\n"
)

print("\nSTRUCTURAL COMPARISON RESULTS")
print(summary)

(folder / "StructureComparison_Results.txt").write_text(
    summary, encoding="utf-8"
)

# Save per-residue results
with open(
    folder / "Residue_Analysis.csv",
    "w",
    newline=""
) as file:
    writer = csv.writer(file)
    writer.writerow([
        "Position", "Amino Acid",
        "Distance (Angstrom)", "pLDDT"
    ])

    for i in range(len(positions)):
        writer.writerow([
            positions[i],
            exp_sequence[i],
            distances[i],
            plddt[i]
        ])

# Plot 1: Per-residue distances
plt.figure(figsize=(10, 5))
plt.plot(positions, distances, "o-", color="purple")
plt.xlabel("Residue Position")
plt.ylabel("C-alpha Distance (Angstrom)")
plt.title("Per-Residue Structural Differences")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / "Residue_Distances.png", dpi=300)
plt.close()

# Plot 2: AlphaFold confidence
plt.figure(figsize=(10, 5))
plt.plot(positions, plddt, "o-", color="blue")
plt.axhline(70, linestyle="--", color="orange")
plt.axhline(90, linestyle="--", color="green")
plt.ylim(0, 105)
plt.xlabel("Residue Position")
plt.ylabel("pLDDT Score")
plt.title("AlphaFold Per-Residue Confidence")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / "AlphaFold_Confidence.png", dpi=300)
plt.close()

# Plot 3: Confidence-distance correlation
plt.figure(figsize=(8, 5))
plt.scatter(plddt, distances, color="teal")
plt.xlabel("pLDDT Confidence")
plt.ylabel("C-alpha Distance (Angstrom)")
plt.title(
    f"Confidence vs Structural Difference (r = {correlation:.3f})"
)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / "Confidence_Correlation.png", dpi=300)
plt.close()

# Plot 4: Aligned 3D backbone overlay
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    *exp_coords.T,
    "o-", color="blue",
    label="Experimental"
)

ax.plot(
    *pred_coords.T,
    "o-", color="red",
    label="AlphaFold"
)

ax.set_xlabel("X (Angstrom)")
ax.set_ylabel("Y (Angstrom)")
ax.set_zlabel("Z (Angstrom)")
ax.set_title(f"Aligned Structures - RMSD = {rmsd:.3f} A")
ax.set_box_aspect(
    np.ptp(np.vstack([exp_coords, pred_coords]), axis=0)
)
ax.legend()

plt.tight_layout()
plt.savefig(folder / "Structure_Overlay.png", dpi=300)

# Save aligned PDB structures
io = PDBIO()

exp_aligned = folder / "Experimental_Aligned.pdb"
pred_aligned = folder / "AlphaFold_Aligned.pdb"

io.set_structure(experimental)
io.save(str(exp_aligned))

io.set_structure(predicted)
io.save(str(pred_aligned))

# Generate PyMOL visualization script
pymol_script = """
load Experimental_Aligned.pdb, experimental
load AlphaFold_Aligned.pdb, alphafold
hide everything
show cartoon
color blue, experimental
color red, alphafold
bg_color white
orient
zoom
"""

(folder / "visualize_alignment.pml").write_text(
    pymol_script, encoding="utf-8"
)

# Generate browser-based NGLView visualization
try:
    import nglview as nv

    view = nv.NGLWidget()

    exp_component = view.add_component(str(exp_aligned))
    pred_component = view.add_component(str(pred_aligned))

    exp_component.clear_representations()
    pred_component.clear_representations()

    exp_component.add_representation(
        "cartoon", color="blue"
    )

    pred_component.add_representation(
        "cartoon", color="red"
    )

    view.center()

    nv.write_html(
        str(folder / "Structure_Visualization.html"),
        [view]
    )

    print("NGLView HTML visualization saved.")

except Exception as error:
    print("NGLView export failed:", error)

print("\nAnalysis complete.")
print("Output folder:", folder)

plt.show()
