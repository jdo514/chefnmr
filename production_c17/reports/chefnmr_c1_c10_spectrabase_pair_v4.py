#!/usr/bin/env python3
"""Prepare or score a paired SpecTeach and SpectraBase evaluation at C1 and C10.

Run from ~/spec2mol-chefnmr with ./venv/bin/python. Use inspect to
locate inputs. prepare requires the identity manifests of every ancestral
training cohort and prepares two DAGs, with --submit to submit them. summarize
uses both completed simulated runs and the existing corrected SpecTeach predictions.
repair-checksums restores in-directory structure files and the evaluator checksum list.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem

C1 = Path("logs/experimental_comparisons/c1_specteach_c13_rebinned_20261111")
C10 = Path("logs/experimental_comparisons/paired_c10_aug5986_ref6009_c13harmonized_cfg012_v2")
LAUNCHER = Path("launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py")
LABEL = "c1_c10_specteach_spectrabase_reference_pair"
CHECKPOINTS = {
    "C1": ((723, 741888), (728, 725089)),
    "C10": ((5986, 5984465), (6009, 5985175)),
}
OUTPUT_ROOT = Path("logs/simulated_comparisons")
ARRAYS = ("h1_10000.npy", "c13_80.npy", "condition_10080.npy")
ARMS = ("augmented", "reference")
GUIDANCE = (0, 1, 2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=170000)
def canonical(smiles):
    if isinstance(smiles, bytes):
        smiles = smiles.decode("utf-8")
    mol = Chem.MolFromSmiles(str(smiles))
    require(mol is not None and mol.GetNumAtoms() > 0, f"Invalid SMILES {smiles!r}")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def archive_identity(group):
    for key in ("canonical_smiles", "smiles", "SMILES"):
        if key in group.attrs:
            return canonical(group.attrs[key])
    raise ValueError(f"No molecular SMILES attribute at {group.name}")


def model_config(run, stage):
    require((run / "comparison/finished.json").is_file(), f"{stage} is incomplete: {run}")
    config = json.loads((run / "run_manifest.json").read_text())
    params = config["parameters"]
    for key, expected in dict(seed=42, candidates=10, steps=50, atom_orders="shuffled").items():
        require(params[key] == expected, f"Unexpected {stage} parameter {key}: {params[key]}")
    require(set(params["guidance"]) == set(GUIDANCE), f"{stage} CFG settings differ")
    require("experimental" in params["modes"], "Missing measured condition")
    observed = tuple((config["checkpoints"][arm]["epoch"], config["checkpoints"][arm]["global_step"]) for arm in ARMS)
    require(observed == CHECKPOINTS[stage], f"Wrong {stage} checkpoint pair: {observed}")
    return config


def verified_numeric_ids(path, archive, values):
    """Decode stable IDs from the two frozen selection manifests."""
    root = Path("selections").resolve()
    pilot = root / "strict_clean_conformers_v1/train.npy"
    extended = root / "benchmark_molecule_disjoint_v1/train.npy"
    require(path in (pilot, extended),
            f"{path}: integer arrays require verified ID semantics. Export a canonical_smiles CSV for any additional cohort.")
    manifest = json.loads((extended.parent / "manifest.json").read_text())
    require(manifest["selection_name"] == extended.parent.name, "Wrong extended split manifest")
    if path == pilot:
        expected_hash = manifest["previous_training_ids_sha256"]
        n = manifest["previous_training_molecules"]
    else:
        expected_hash = manifest["split_file_sha256"]["train"]
        n = manifest["train_molecules"]
    require(digest(path) == expected_hash, f"Frozen training-file SHA-256 mismatch: {path}")
    require(values.ndim == 1 and len(values) == n and len(np.unique(values)) == n,
            f"Unexpected training ID count or duplicates: {path}")
    paired_ids = np.intersect1d(archive["valid_indices_h"][:], archive["valid_indices_c"][:])
    require(len(paired_ids) == manifest["eligible_master_ids"] and np.isin(values, paired_ids).all(),
            f"{path}: IDs do not match the paired-index arrays in {archive.filename}")
    return [f"{int(value):07d}" for value in values]


def split_identities(specifications, simulated_archive):
    """Read verified numeric IDs, string IDs, or a canonical_smiles CSV."""
    seen = set()
    provenance = []
    identities_by_archive_id = {}
    with ExitStack() as stack:
        archives = {simulated_archive.filename: simulated_archive}
        for source in specifications:
            split_text, separator, archive_text = source.partition("=")
            path = Path(split_text).resolve()
            if path.suffix == ".csv":
                rows, header = read_csv(path)
                require("canonical_smiles" in header, f"{path}: provide canonical_smiles column")
                identities = [canonical(row["canonical_smiles"]) for row in rows]
            else:
                archive_path = str(Path(archive_text).resolve()) if separator else simulated_archive.filename
                if archive_path not in archives:
                    archives[archive_path] = stack.enter_context(h5py.File(archive_path, "r"))
                archive = archives[archive_path]
                values = np.load(path, allow_pickle=False)
                if values.dtype.kind in "iu":
                    ids = verified_numeric_ids(path, archive, values)
                else:
                    require(values.ndim == 1 and values.dtype.kind in "US",
                            f"{path}: expected molecule IDs or a canonical_smiles CSV")
                    ids = [v.decode() if isinstance(v, bytes) else str(v) for v in values]
                identities = []
                for mid in ids:
                    key = (archive_path, mid)
                    if key not in identities_by_archive_id:
                        require(mid in archive, f"{path}: training ID {mid} absent from {archive.filename}")
                        identities_by_archive_id[key] = archive_identity(archive[mid])
                    identities.append(identities_by_archive_id[key])
            require(identities, f"Empty training cohort: {path}")
            seen.update(identities)
            provenance.append(dict(path=str(path), sha256=digest(path), rows=len(identities),
                                   identity_archive=None if path.suffix == ".csv" else archive.filename))
    return seen, provenance


def write_evaluator_checksums(inputs, hashes):
    """Check frozen inputs and publish the Stage A checksum sidecar."""
    require({"manifest.csv", *(f"spectra/{name}" for name in ARRAYS)} <= hashes.keys(),
            "Missing frozen fingerprints for evaluator inputs")
    for name, expected in sorted(hashes.items()):
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, f"Invalid input path: {name}")
        require("\n" not in name and "\r" not in name, f"Invalid input path: {name!r}")
        path = inputs / relative
        require(path.resolve().is_relative_to(inputs), f"Evaluator input resolves outside cohort: {name}")
        require(digest(path) == expected, f"Frozen input checksum mismatch: {name}")

    body = "".join(f"{expected}  {name}\n" for name, expected in sorted(hashes.items()))
    target = inputs / "checksums.sha256"
    if target.exists():
        require(target.read_text() == body, f"Existing checksum list differs: {target}")
    else:
        with target.open("x") as handle:
            handle.write(body)
    print(f"Verified {len(hashes)} frozen files and checksum list: {target}", flush=True)


def materialize_structure_links(inputs, hashes):
    """Replace legacy structure symlinks with hash-identical local files."""
    links = []
    for name, expected in sorted(hashes.items()):
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, f"Invalid input path: {name}")
        path = inputs / relative
        require(path.parent.resolve().is_relative_to(inputs), f"Input directory escapes cohort: {name}")
        require(digest(path) == expected, f"Frozen input checksum mismatch: {name}")
        if path.is_symlink():
            require(relative.parts[0] == "structures" and path.suffix.lower() == ".sdf",
                    f"Unexpected linked input: {name}")
            links.append((path, expected))
        else:
            require(path.resolve().is_relative_to(inputs), f"Input resolves outside cohort: {name}")

    for path, expected in links:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".structure-", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(path, temporary)
            require(digest(temporary) == expected, f"Copied structure fingerprint differs: {path}")
            shutil.copymode(path, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Materialized {len(links)} structure files inside {inputs}", flush=True)


def repair_checksums(args):
    inputs = (OUTPUT_ROOT / (LABEL + "_inputs")).resolve()
    datasets = []
    for stage in CHECKPOINTS:
        run = OUTPUT_ROOT / f"{LABEL}_{stage}"
        manifest = json.loads((run / "run_manifest.json").read_text())
        data = manifest["datasets"]["specteach"]
        require(Path(data["directory"]).resolve() == inputs, f"{stage} uses another cohort")
        require(data["n_molecules"] == 209, f"{stage} does not record the 209-molecule cohort")
        datasets.append(data["file_sha256"])
    require(datasets[0] == datasets[1], "C1 and C10 input fingerprints differ")
    materialize_structure_links(inputs, datasets[0])
    write_evaluator_checksums(inputs, datasets[0])



def prepare(args):
    runs = {"C1": args.c1.resolve(), "C10": args.c10.resolve()}
    inputs = (OUTPUT_ROOT / (LABEL + "_inputs")).resolve()
    outputs = {stage: (OUTPUT_ROOT / f"{LABEL}_{stage}").resolve() for stage in runs}
    require(args.audit_only or not any(path.exists() for path in (inputs, *outputs.values())),
            f"Choose a fresh report location. One or more endpoint paths already exist under {OUTPUT_ROOT}")
    configs = {stage: model_config(run, stage) for stage, run in runs.items()}
    cohorts = {stage: cfg["datasets"]["specteach"] for stage, cfg in configs.items()}
    cohort = cohorts["C10"]
    prepared = Path(cohort["directory"]).resolve()
    for stage, source in cohorts.items():
        require(source["file_sha256"] == cohort["file_sha256"],
                f"{stage} and C10 do not record the same corrected SpecTeach input files")
        for relative, expected in source["file_sha256"].items():
            require(digest(Path(source["directory"]) / relative) == expected,
                    f"{stage} SpecTeach source file changed: {relative}")
    rows, fields = read_csv(prepared / "manifest.csv")
    require(len(rows) == 213, "Expected the corrected 213-molecule SpecTeach manifest")
    require([int(row["pilot_position"]) for row in rows] == list(range(len(rows))), "Manifest order differs")
    eligible, audit, proton, carbon = [], [], [], []
    retained_identities = set()
    with h5py.File(args.spectrabase.resolve(), "r") as archive:
        training, lineage = split_identities(args.train, archive)
        for row in rows:
            identifier = row["source_molecule_id"].zfill(7)
            key = canonical(row["canonical_smiles"])
            if identifier not in archive:
                status = "no_spectrabase_match"
            elif archive_identity(archive[identifier]) != key:
                raise ValueError(f"Identity disagreement for {identifier}")
            elif key in training:
                status = "in_ancestral_training"
            elif key in retained_identities:
                status = "duplicate_connectivity"
            else:
                status = "eligible"
                retained_identities.add(key)
                group = archive[identifier]["spectra"]
                h = np.asarray(group["h_10k"][0], dtype=np.float32)
                c = np.asarray(group["c_80"][0], dtype=np.float32)
                require(h.shape == (10000,) and c.shape == (80,) and np.isfinite(h).all()
                        and np.isin(c, [0, 1]).all(), f"Invalid SpectraBase reference arrays for {identifier}")
                proton.append(h)
                carbon.append(c)
                eligible.append(row)
            audit.append(dict(dataset_id=row["dataset_id"], source_molecule_id=identifier, status=status))
    n = len(eligible)
    require(sum(row["status"] != "no_spectrabase_match" for row in audit) == 209,
            "Archive does not reproduce the known set of 209 shared entries")
    overlap = sum(row["status"] == "in_ancestral_training" for row in audit)
    duplicates = sum(row["status"] == "duplicate_connectivity" for row in audit)
    print(f"Eligible={n}; shared_training_overlap={overlap}; duplicate_connectivities={duplicates}; unmatched=4", flush=True)
    if args.audit_only:
        return
    for stage, config in configs.items():
        for arm, checkpoint in config["checkpoints"].items():
            path = Path(checkpoint["path"])
            observed = path.stat()
            require((observed.st_size, observed.st_mtime_ns) == (checkpoint["size"], checkpoint["mtime_ns"]),
                    f"{stage} {arm}: checkpoint file differs from the recorded evaluation: {path}")
    inputs.mkdir(parents=True)
    write_csv(inputs / "cohort_audit.csv", audit)
    require(n > 0, f"No shared molecules remain after screening. See {inputs / 'cohort_audit.csv'}")
    eligible_by_id = {row["dataset_id"]: canonical(row["canonical_smiles"]) for row in eligible}
    measured_hashes = {}
    for stage, run in runs.items():
        measured_hashes[stage] = {}
        for arm, cfg in itertools.product(ARMS, GUIDANCE):
            candidate_outcomes(run, arm, cfg, eligible_by_id, False)
            relative = f"results/specteach_{arm}_cfg{cfg}/candidates.csv"
            measured_hashes[stage][relative] = digest(run / relative)
    (inputs / "spectra").mkdir()
    for i, row in enumerate(eligible):
        row["pilot_position"] = str(i)
        name = next(row[key] for key in ("reference_structure", "structure_file") if row.get(key))
        target = inputs / name
        require(target.resolve().is_relative_to(inputs), f"Invalid relative structure path: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile((prepared / name).resolve(), target)
    write_csv(inputs / "manifest.csv", eligible)
    (inputs / "provenance.json").write_text(json.dumps(dict(
        specteach_runs={stage: str(run) for stage, run in runs.items()}, spectrum_archive=str(args.spectrabase.resolve()),
        spectral_variant=0, training=lineage, n_eligible=n, measured_candidate_sha256=measured_hashes), indent=2) + "\n")
    spectra = (np.asarray(proton), np.asarray(carbon))
    for name, array in zip(ARRAYS, (*spectra, np.concatenate(spectra, axis=1))):
        np.save(inputs / "spectra" / name, array, allow_pickle=False)

    for stage, out in outputs.items():
        prepare_endpoint(stage, out, configs[stage], prepared, inputs, eligible)
    # Validate both staged runs before submitting either.
    for out in outputs.values():
        command = [sys.executable, str(LAUNCHER), "submit", "--run-dir", str(out)]
        print(f"To submit: {shlex.join(command)}", flush=True)
        if args.submit:
            subprocess.run(command, check=True)


def prepare_endpoint(stage, out, original, prepared, inputs, eligible):
    n = len(eligible)
    command = [sys.executable, str(LAUNCHER), "run", "--prepare-only",
               "--output-root", str(OUTPUT_ROOT), "--label", out.name,
               "--datasets", "specteach", "--specteach", str(prepared), "--guidance", "0,1,2",
               "--modes", "experimental", "--seed", "42", "--steps", "50", "--candidates", "10"]
    for arm in ARMS:
        command.extend([f"--{arm}", original["checkpoints"][arm]["path"]])
    subprocess.run(command, check=True)
    path = out / "run_manifest.json"
    new = json.loads(path.read_text())
    require(len(new["jobs"]) == 6 and not (out / "submitted.json").exists(), "Unexpected prepared DAG")
    for arm in ARMS:
        for key in ("path", "epoch", "global_step", "size", "mtime_ns"):
            require(new["checkpoints"][arm][key] == original["checkpoints"][arm][key],
                    f"{stage} checkpoint fingerprint mismatch: {arm}/{key}")
    for key in ("evaluator_sha256", "seed_wrapper_sha256"):
        require(new["script_hashes"][key] == original["script_hashes"][key],
                f"Live inference implementation differs from {stage}: {key}")
    names = ["manifest.csv", *[f"spectra/{name}" for name in ARRAYS]]
    names.extend(next(row[k] for k in ("reference_structure", "structure_file") if row.get(k)) for row in eligible)
    frozen_hashes = {name: digest(inputs / name) for name in names}
    write_evaluator_checksums(inputs, frozen_hashes)
    new["datasets"]["specteach"].update(
        directory=str(inputs), n_molecules=n, file_sha256=frozen_hashes,
        ids_first=eligible[0]["dataset_id"], ids_last=eligible[-1]["dataset_id"])
    new["interpretation_limits"] = ["Simulated reference spectra from SpectraBase row zero.",
        "The evaluator uses experimental mode to supply spectra. These inputs are simulated.",
        "Eligibility is based on exact stereo-insensitive connectivity across supplied training cohorts."]
    new["paired_spectra_provenance"] = str(inputs / "provenance.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(new, indent=2) + "\n")
    tmp.replace(path)


def candidate_outcomes(run, arm, cfg, eligible, require_exact_ids):
    path = run / "results" / f"specteach_{arm}_cfg{cfg}" / "candidates.csv"
    rows, _ = read_csv(path)
    by_id = {}
    for row in rows:
        if row["condition"] != "experimental":
            continue
        mid = row["molecule_id"]
        if mid not in eligible:
            require(not require_exact_ids, f"Extra simulated evaluation ID {mid}")
            continue
        require(int(row["steps"]) == 50 and row["atom_order"] == "shuffled"
                and float(row["guidance"]) == cfg and row["dataset"] == "specteach",
                f"Evaluation settings mismatch for {mid} in {path}")
        rank = int(row["candidate"])
        hit = int(row["exact_graph_match"])
        valid = int(row["valid_full"])
        require(hit in (0, 1) and valid in (0, 1) and hit <= valid, f"Invalid outcome for {mid}")
        draws = by_id.setdefault(mid, {})
        require(rank not in draws, f"Duplicate draw {mid}/{rank} in {path}")
        draws[rank] = (hit, canonical(row["target_canonical"]))
    require(set(by_id) == set(eligible), f"Missing evaluation IDs in {path}")
    out = []
    for mid, target in eligible.items():
        draws = by_id[mid]
        require(set(draws) == set(range(1, 11)), f"Expected ten candidate ranks in {path} for {mid}")
        require(all(key == target for _, key in draws.values()), f"Target identity changed in {path} for {mid}")
        out.append((draws[1][0], max(hit for hit, _ in draws.values())))
    return np.array(out, dtype=np.int8)


def statistics(cells, cfg):
    rows = []
    n = len(cells["measured", "augmented"])
    rng = np.random.default_rng(42)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    for i, name in enumerate(("top1", "oracle10")):
        vectors = {key: value[:, i] for key, value in cells.items()}
        gaps = {kind: vectors[kind, "augmented"] - vectors[kind, "reference"]
                for kind in ("simulated", "measured")}
        gap_diff = gaps["measured"] - gaps["simulated"]
        lows, highs = np.quantile(100 * (counts @ gap_diff) / n, [.025, .975])
        rows.append(dict(cfg=cfg, metric=name, n_paired=n,
            **{f"{kind}_{arm}_pct": 100 * x.mean() for (kind, arm), x in vectors.items()},
            simulated_gap_pp=100 * gaps["simulated"].mean(), measured_gap_pp=100 * gaps["measured"].mean(),
            measured_minus_simulated_advantage_pp=100 * gap_diff.mean(),
            pointwise_95_ci_low_pp=lows, pointwise_95_ci_high_pp=highs))
    return rows


def summarize(args):
    inputs = (OUTPUT_ROOT / (LABEL + "_inputs")).resolve()
    provenance = inputs / "provenance.json"
    prov = json.loads(provenance.read_text())
    rows, _ = read_csv(inputs / "manifest.csv")
    eligible = {row["dataset_id"]: canonical(row["canonical_smiles"]) for row in rows}
    require(len(eligible) == len(rows) == prov["n_eligible"], "Paired ID count changed")
    output = []
    for stage in CHECKPOINTS:
        run = (OUTPUT_ROOT / f"{LABEL}_{stage}").resolve()
        require((run / "comparison/finished.json").is_file(), f"Simulated {stage} evaluation is incomplete: {run}")
        cfg = json.loads((run / "run_manifest.json").read_text())
        require(Path(cfg["paired_spectra_provenance"]) == provenance, f"{stage} prepared against another cohort")
        original = Path(prov["specteach_runs"][stage])
        recorded = model_config(original, stage)
        for arm in ARMS:
            for key in ("epoch", "global_step", "path"):
                require(cfg["checkpoints"][arm][key] == recorded["checkpoints"][arm][key],
                        f"{stage} checkpoint metadata changed: {arm}/{key}")
        for relative, expected in prov["measured_candidate_sha256"][stage].items():
            require(digest(original / relative) == expected, f"{stage} SpecTeach candidate export changed: {relative}")
        for g in GUIDANCE:
            sources = (("measured", original), ("simulated", run))
            cells = {(kind, arm): candidate_outcomes(source, arm, g, eligible, kind == "simulated")
                     for (kind, source), arm in itertools.product(sources, ARMS)}
            output.extend(dict(checkpoint=stage, **row) for row in statistics(cells, g))
    path = inputs / "appendix_c1_c10_paired_spectra.csv"
    write_csv(path, output)
    print(path)


def inspect(args):
    for stage, run in (("C1", args.c1), ("C10", args.c10)):
        config = model_config(run, stage)
        print(stage, "SpecTeach dataset:", config["datasets"]["specteach"]["directory"])
        for name, value in config["checkpoints"].items():
            print(name, value["path"], "step", value["global_step"])
    for base in (Path("selections"), Path("data/selections")):
        for path in sorted(base.glob("*/train.npy")):
            try:
                array = np.load(path, allow_pickle=False)
                print("Training split:", path, array.shape, array.dtype)
            except ValueError as error:
                print("Unreadable without explicit export:", path, error)
    for base in (Path("data"), Path("/mnt/spec2mol-production")):
        if base.is_dir():
            for path in sorted(base.rglob("molecules.h5")):
                print("HDF5 candidate:", path, f"({path.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, action in (("inspect", inspect), ("prepare", prepare), ("summarize", summarize),
                         ("repair-checksums", repair_checksums)):
        subparser = sub.add_parser(name)
        subparser.set_defaults(action_fn=action)
        if name in ("inspect", "prepare"):
            subparser.add_argument("--c1", type=Path, default=C1)
            subparser.add_argument("--c10", type=Path, default=C10)
        if name == "prepare":
            subparser.add_argument("--spectrabase", type=Path, required=True)
            subparser.add_argument("--train", action="append", required=True, metavar="FILE[=ARCHIVE]",
                help="Repeat for every ancestral training cohort. Accepts the two frozen project splits, string-ID arrays, or a canonical_smiles CSV.")
            action_group = subparser.add_mutually_exclusive_group()
            action_group.add_argument("--submit", action="store_true")
            action_group.add_argument("--audit-only", action="store_true", help="Report screened counts and write nothing")
    args = parser.parse_args()
    args.action_fn(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ERROR: {exc}")
