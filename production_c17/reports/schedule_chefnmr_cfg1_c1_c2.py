#!/usr/bin/env python3
"""Prepare and queue a *combined* C1-then-C2 ChefNMR CFG=1 benchmark.

Run from ~/spec2mol-chefnmr on indium. Reads the frozen C1/C2 benchmark
manifests; does NOT overwrite them, alter training jobs, or use a GPU itself.

First:  python schedule_chefnmr_cfg1_c1_c2.py prepare
Then:   python schedule_chefnmr_cfg1_c1_c2.py submit
Status: python schedule_chefnmr_cfg1_c1_c2.py status
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

BASELINE = {
    "C1": "aug723_ref728_experimental_full_v1",
    "C2": "aug1406_ref1423_experimental_full_v1",
}
NEW_LABEL = {
    "C1": "aug723_ref728_cfg1_added_20261110",
    "C2": "aug1406_ref1423_cfg1_added_20261110",
}
MASTER_LABEL = "cfg1_c1_then_c2_20261110"
BAD_HOSTS = ("compute-1.bmrb.io", "compute-2.bmrb.io")


def jload(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Required file is missing: {path}")
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], *, cwd: Path) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def put(lines: list[str], key: str, value: str) -> None:
    regex = re.compile(r"^\s*" + re.escape(key) + r"\s*=", re.I)
    indices = [i for i, line in enumerate(lines) if regex.search(line)]
    if len(indices) > 1:
        raise RuntimeError(f"Conflicting {key} statements in .sub")
    new_line = f"{key} = {value}"
    if indices:
        lines[indices[0]] = new_line
    else:
        queue_idx = next((i for i, line in enumerate(lines)
                          if re.match(r"^\s*queue(?:\s|$)", line, re.I)), None)
        if queue_idx is None:
            raise RuntimeError("Missing queue statement in .sub")
        lines.insert(queue_idx, new_line)


def harden_gpu_sub(path: Path) -> None:
    """Evaluation-specific policy: Tesla T4 previously ran inference successfully.

    14 GB + compute 7.5 admits T4 as well as faster cards, unlike training's
    18 GB + capability 8.0 policy. This is NOT a change to training files.
    The evaluator's Python CUDA preflight exits with code 86 (not just 75).
    """
    lines = path.read_text().splitlines()
    matches = [line for line in lines if re.match(r"^\s*request_gpus\s*=", line, re.I)]
    if len(matches) != 1 or not re.search(r"=\s*1\s*$", matches[0]):
        raise RuntimeError(f"Unexpected GPU request in {path}")
    put(lines, "request_cpus", "2")
    put(lines, "request_memory", "4GB")
    put(lines, "priority", "-10")  # Prefer active training jobs within this user's queue.
    put(lines, "gpus_minimum_memory", "6000")
    put(lines, "gpus_minimum_capability", "7.5")
    put(lines, "requirements", " && ".join(
        f'(TARGET.Machine =!= "{host}")' for host in BAD_HOSTS))
    put(lines, "on_exit_hold",
        "(ExitBySignal == false) && ((ExitCode == 75) || (ExitCode == 86)) && (NumJobStarts < 20)")
    put(lines, "on_exit_hold_subcode", "86")
    put(lines, "periodic_release",
        "(JobStatus == 5) && (HoldReasonSubCode == 86) && ((time() - EnteredCurrentStatus) > 300)")
    path.write_text("\n".join(lines) + "\n")


def read_original(base: Path, tag: str) -> dict:
    root = base / "logs/experimental_comparisons"
    source = jload(root / BASELINE[tag] / "run_manifest.json")
    if source.get("label") != BASELINE[tag]:
        raise RuntimeError(f"{tag}: frozen source manifest label mismatch")
    # Validate the source of the existing exact evaluation driver, instead
    # of assuming where the user's current checkout keeps the Python files.
    for path_key in ("driver", "evaluator", "seed_wrapper"):
        path = Path(source[path_key])
        if not path.is_file():
            raise RuntimeError(
                f"{tag}: the previously used {path_key} does not exist:\n  {path}\n"
                "Run: find ~/spec2mol-chefnmr -type f "
                "\\( -name 'chefnmr_experimental_benchmark_sequential.py' "
                "-o -name 'run_structure_identification_stageA.py' \\)"
            )
        key = ("launcher_sha256" if path_key == "driver" else
               "evaluator_sha256" if path_key == "evaluator" else
               "seed_wrapper_sha256")
        old_hash = source.get("script_hashes", {}).get(key)
        if not old_hash or sha256(path) != old_hash:
            raise RuntimeError(
                f"{tag}: {path_key} changed since original evaluation. "
                f"Do not silently change code for comparable CFG results: {path}"
            )
    for model in ("augmented", "reference"):
        ckpt = Path(source["checkpoints"][model]["path"])
        if not ckpt.is_file() or ckpt.stat().st_size < 100_000_000:
            raise RuntimeError(f"{tag}: missing or too-small {model} checkpoint: {ckpt}")
    assert set(source["datasets"]) == {"bmrb100", "specteach"}
    p = source["parameters"]
    if set(map(float, p["guidance"])) != {0, 2}:
        raise RuntimeError(f"{tag}: original CFG settings differ from 0,2")
    if p["atom_orders"] != "shuffled":
        raise RuntimeError(f"{tag}: unexpected atom-order setting")
    if set(p["modes"]) != {"experimental", "zero"}:
        raise RuntimeError(f"{tag}: unexpected conditioning modes")
    if int(p["candidates"]) != 10 or int(p["steps"]) != 50:
        raise RuntimeError(f"{tag}: unexpected inference settings")
    for key in ("bmrb100", "specteach"):
        dataset = source["datasets"][key]
        if not Path(dataset["directory"]).is_dir():
            raise RuntimeError(f"{tag}: missing dataset: {dataset['directory']}")
    return source


def prepare(base: Path) -> None:
    root = base / "logs/experimental_comparisons"
    sources = {tag: read_original(base, tag) for tag in BASELINE}
    expected_epochs = {"C1": (723, 728), "C2": (1406, 1423)}
    for tag, (aug_epoch, ref_epoch) in expected_epochs.items():
        observed = (int(sources[tag]["checkpoints"]["augmented"]["epoch"]),
                    int(sources[tag]["checkpoints"]["reference"]["epoch"]))
        if observed != (aug_epoch, ref_epoch):
            raise RuntimeError(f"{tag}: checkpoint epochs {observed} != expected {(aug_epoch, ref_epoch)}")
    for key in ("seed", "steps", "candidates", "modes", "atom_orders"):
        if sources["C1"]["parameters"][key] != sources["C2"]["parameters"][key]:
            raise RuntimeError(f"C1/C2 differ in {key}; cannot create a like-for-like benchmark")
    # Require identical dataset identities across the two historical checks.
    for dataset in ("bmrb100", "specteach"):
        one = sources["C1"]["datasets"][dataset]
        two = sources["C2"]["datasets"][dataset]
        if one["file_sha256"] != two["file_sha256"]:
            raise RuntimeError(f"C1/C2 {dataset} frozen input hashes differ")
        if one["n_molecules"] != two["n_molecules"]:
            raise RuntimeError(f"C1/C2 {dataset} molecule counts differ")
    master = root / MASTER_LABEL
    new_roots = {tag: root / NEW_LABEL[tag] for tag in BASELINE}
    for path in [master, *new_roots.values()]:
        if path.exists():
            raise RuntimeError(
                f"Already exists; refusing to overwrite or duplicate evaluation: {path}"
            )
    for tag, source in sources.items():
        p = source["parameters"]
        cmd = [sys.executable, source["driver"], "run", "--base", str(base),
               "--label", NEW_LABEL[tag],
               "--augmented", source["checkpoints"]["augmented"]["path"],
               "--reference", source["checkpoints"]["reference"]["path"],
               "--datasets", "bmrb100,specteach",
               "--bmrb", source["datasets"]["bmrb100"]["directory"],
               "--specteach", source["datasets"]["specteach"]["directory"],
               "--seed", str(p["seed"]), "--guidance", "1",
               "--candidates", str(p["candidates"]),
               "--steps", str(p["steps"]),
               "--modes", ",".join(p["modes"]),
               "--max-parallel", "1", "--retries", "2",
               "--prepare-only"]
        run(cmd, cwd=base)
        generated = jload(new_roots[tag] / "run_manifest.json")
        if len(generated["jobs"]) != 4 or generated["parameters"]["guidance"] != [1.0]:
            raise RuntimeError(f"{tag}: generated manifest invalid")
        for job in generated["jobs"]:
            harden_gpu_sub(new_roots[tag] / "jobs" / (job["key"] + ".sub"))
    master.mkdir(parents=True)
    dag = ["# Single-GPU-at-a-time CFG=1 benchmark. C1 finishes before C2."]
    prior_summary = None
    for tag in ("C1", "C2"):
        new_run = new_roots[tag]
        cfg = jload(new_run / "run_manifest.json")
        names = {j["model"]: [] for j in cfg["jobs"]}
        all_ids = []
        for job in cfg["jobs"]:
            ident = f"{tag}_{job['key']}"
            subpath = (new_run / "jobs" / (job["key"] + ".sub")).resolve()
            dag += [f"JOB {ident} {subpath}", f"CATEGORY {ident} gpu",
                    f"RETRY {ident} 2 UNLESS-EXIT 20"]
            names[job["model"]].append(ident)
            all_ids.append(ident)
        dag.append("PARENT " + " ".join(names["augmented"]) +
                   " CHILD " + " ".join(names["reference"]))
        if prior_summary is not None:
            dag.append(f"PARENT {prior_summary} CHILD " +
                       " ".join(names["augmented"]))
        summary = f"{tag}_summary"
        dag.append(f"JOB {summary} {(new_run / 'jobs/aggregate.sub').resolve()}")
        dag.append("PARENT " + " ".join(all_ids) + f" CHILD {summary}")
        prior_summary = summary
    dag.append("MAXJOBS gpu 1")
    (master / "campaign.dag").write_text("\n".join(dag) + "\n")
    (master / "audit.json").write_text(json.dumps({
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cfg": 1, "baseline_labels": BASELINE, "new_labels": NEW_LABEL,
        "model_order": "C1 augmented -> C1 reference -> C1 aggregate -> C2 augmented -> C2 reference -> C2 aggregate",
        "max_simultaneous_evaluation_gpu_jobs": 1,
        "n_evaluation_gpu_jobs": 8,
        "datasets": {k: v["n_molecules"] for k, v in sources["C1"]["datasets"].items()},
        "policy": "Preflight exits 75/86 -> HTCondor hold/release, max 20 starts; host exclusions",
    }, indent=2) + "\n")
    print("\nPREPARED COMBINED CFG=1 DAG:", master / "campaign.dag")
    print("8 GPU evaluation nodes, serialized globally (MAXJOBS gpu 1), plus two CPU aggregate nodes.")
    print("ORIGINAL C1/C2 RUNS, BOTH TRAINING CAMPAIGNS AND THEIR CHECKPOINTS UNCHANGED.")
    print("NEXT: python", Path(__file__).name, "submit")


def submit(base: Path) -> None:
    master = base / "logs/experimental_comparisons" / MASTER_LABEL
    dag = master / "campaign.dag"
    if not dag.is_file():
        raise RuntimeError("Prepare the run first")
    marker = master / "submitted.json"
    if marker.exists():
        raise RuntimeError("Already submitted; do not submit twice")
    # Local submit is important; remote '-r' previously stalled DAGMan.
    cmd = ["condor_submit_dag", "-batch-name", "cfg1-C1-C2", str(dag)]
    print("LOCAL SUBMISSION (no -r):", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=base, capture_output=True, text=True)
    print(res.stdout, end="")
    print(res.stderr, file=sys.stderr, end="")
    if res.returncode:
        raise RuntimeError("DAG submission failed. Check output; do not resubmit blindly.")
    marker.write_text(json.dumps({"command": cmd, "stdout": res.stdout,
                                  "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, indent=2) + "\n")
    print("SUBMITTED. Monitor with: condor_q -dag")


def status(base: Path) -> None:
    root = base / "logs/experimental_comparisons"
    for tag in ("C1", "C2"):
        path = root / NEW_LABEL[tag]
        if not path.is_dir():
            print(f"{tag}: not prepared")
            continue
        cfg = jload(path / "run_manifest.json")
        print(f"\n{tag}: {path}")
        for job in cfg["jobs"]:
            result = Path(job["output"] + ".done.json")
            print("  ", job["key"], "DONE" if result.exists() else "PENDING")
        print("  summary:", "DONE" if (path / "comparison/finished.json").exists() else "PENDING")
    master = root / MASTER_LABEL
    print("\nCombined DAG:", master / "campaign.dag")
    print("Submitted marker:", (master / "submitted.json").exists())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "submit", "status"))
    p.add_argument("--base", default=".")
    a = p.parse_args()
    base = Path(a.base).resolve()
    if not (base / "venv/bin/python").is_file():
        raise RuntimeError(f"Not the expected project root (venv/bin/python missing): {base}")
    if a.action == "prepare":
        prepare(base)
    elif a.action == "submit":
        submit(base)
    else:
        status(base)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        raise SystemExit(2)
