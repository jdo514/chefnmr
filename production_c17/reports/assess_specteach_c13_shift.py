import h5py
import numpy as np
import pandas as pd
from rdkit import Chem
from pathlib import Path

BASE = Path("data/external_evaluation/specteach_chefnmr_graph_v1")
SB_FILE = Path("data/molecules.h5")
OUTPUT = Path("reports/specteach_spectrabase_c13_binshift_v3.csv")

SHIFTS = [-2, -1, 0, 1, 2]
LABELS = {-2: "minus2", -1: "minus1", 0: "zero",
          1: "plus1", 2: "plus2"}

# Fixed solvent-region exclusion for sensitivity analysis.
MASK = np.ones(80, dtype=bool)
MASK[23:28] = False


def canonical(smiles):
    if smiles is None or pd.isna(smiles):
        return None

    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def shift_array(a, shift):
    result = np.zeros_like(a, dtype=bool)

    if shift > 0:
        result[shift:] = a[:-shift]
    elif shift < 0:
        result[:shift] = a[-shift:]
    else:
        result[:] = a

    return result


def f1(a, b):
    denominator = int(a.sum() + b.sum())

    if denominator == 0:
        return np.nan

    return 2 * np.count_nonzero(a & b) / denominator


print("=== LOADING DATA ===")

manifest = pd.read_csv(
    BASE / "manifest.csv",
    dtype={"source_molecule_id": str}
)

specteach = np.load(BASE / "spectra/c13_80.npy")

print("SpecTeach shape:", specteach.shape)
print("Manifest rows:", len(manifest))

assert specteach.shape == (len(manifest), 80)

positions = manifest["pilot_position"].astype(int).to_numpy()

assert sorted(positions.tolist()) == list(range(len(manifest)))

expected = manifest["c13_occupied_bins"].astype(int).to_numpy()
observed = (specteach[positions] > 0).sum(axis=1)

assert np.array_equal(expected, observed)

print("Manifest alignment: PASS")


records = []
missing_ids = []
structure_mismatches = []
invalid_spectra = []

print("\n=== MATCHING MOLECULES ===")

with h5py.File(SB_FILE, "r") as h5:

    for _, row in manifest.iterrows():

        mol_id = str(row["source_molecule_id"]).zfill(7)

        if mol_id not in h5:
            missing_ids.append(mol_id)
            continue

        group = h5[mol_id]

        sb_smiles = canonical(group.attrs.get("smiles"))
        st_smiles = canonical(row["canonical_smiles"])

        if sb_smiles is None or st_smiles is None:
            structure_mismatches.append(mol_id)
            continue

        if sb_smiles != st_smiles:
            structure_mismatches.append(mol_id)
            continue

        # Correct SpecTeach position.
        idx = int(row["pilot_position"])
        st = np.asarray(specteach[idx]) > 0

        # SpectraBase: reference spectrum is variant 0.
        ds = group["spectra"]["c_80"]
        raw = np.asarray(ds)

        if raw.shape != (11, 80):
            invalid_spectra.append((mol_id, raw.shape))
            continue

        sb = raw[0] > 0

        result = {
            "molecule_id": mol_id,
            "smiles": st_smiles,
            "st_peaks": int(st.sum()),
            "sb_peaks": int(sb.sum())
        }

        for shift in SHIFTS:

            shifted = shift_array(st, shift)

            # Full spectrum.
            result[f"raw_{LABELS[shift]}"] = f1(
                shifted, sb
            )

            # Solvent-region-excluded sensitivity analysis.
            result[f"masked_{LABELS[shift]}"] = f1(
                shifted[MASK], sb[MASK]
            )

        records.append(result)


df = pd.DataFrame(records)

print("SpecTeach molecules:", len(manifest))
print("Shared molecular IDs:",
      len(manifest) - len(missing_ids))
print("Structure-verified, usable pairs:", len(df))
print("Missing IDs:", missing_ids)
print("Structure mismatches:", structure_mismatches)
print("Invalid spectral shapes:", invalid_spectra[:20])

if df.empty:
    raise RuntimeError("No valid molecular pairs found")


def summarize(mode):

    print(f"\n=== {mode.upper()} ALIGNMENT ===")

    columns = [
        f"{mode}_{LABELS[s]}"
        for s in SHIFTS
    ]

    for shift, col in zip(SHIFTS, columns):
        print(
            f"Shift {shift:+d}: "
            f"mean F1={df[col].mean():.4f}, "
            f"median F1={df[col].median():.4f}"
        )

    scores = df[columns].to_numpy(dtype=float)

    valid = np.isfinite(scores).all(axis=1)
    scores = scores[valid]

    print("\nValid comparisons:", len(scores))

    if len(scores) == 0:
        return

    best = scores.max(axis=1)

    winners = np.isclose(
        scores,
        best[:, None],
        atol=1e-10
    )

    unique = winners.sum(axis=1) == 1

    print("\nUnique best shifts:")

    for i, shift in enumerate(SHIFTS):
        count = int((winners[:, i] & unique).sum())
        print(f"  Shift {shift:+d}: {count}")

    print("Tied best shifts:", int((~unique).sum()))

    zero = scores[:, SHIFTS.index(0)]
    plus1 = scores[:, SHIFTS.index(1)]

    delta = plus1 - zero

    print("\n=== +1 BIN VS NO SHIFT ===")

    print("Mean F1 improvement:",
          round(float(delta.mean()), 5))

    print("Median F1 improvement:",
          round(float(np.median(delta)), 5))

    print("Improved:", int((delta > 1e-9).sum()))
    print("Worsened:", int((delta < -1e-9).sum()))
    print("Unchanged:", int((abs(delta) <= 1e-9).sum()))


summarize("raw")
summarize("masked")

df.to_csv(OUTPUT, index=False)

print("\n=== SAVED RESULTS ===")
print(OUTPUT)
print("Total molecular comparisons:", len(df))
