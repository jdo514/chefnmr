#!/usr/bin/env python3

import fcntl
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
os.chdir(BASE)

PY = BASE / "venv/bin/python"

STATE = BASE / "reports/checkpoint_guards/c17_simulated_auto_state"
STATE.mkdir(exist_ok=True)

PAIR = BASE / (
    "reports/checkpoint_guards/"
    "paired_archive_C3_C10_state/pairs/C17.json"
)

WATCH = BASE / (
    "logs/comparison_checkpoints/"
    "experimental_scheduler_v2/watch_v3.log"
)

ROOT = BASE / "logs/simulated_comparisons"
RUN = ROOT / "c17_specteach_spectrabase_reference_pair_C17"
INPUTS = ROOT / "c17_specteach_spectrabase_reference_pair_inputs"

RECEIPT = STATE / "submission.json"

PREPARE = BASE / "reports/chefnmr_paired_spectra_incremental_v2.py"

LAUNCHER = BASE / (
    "launch/chefnmr_stageB/"
    "chefnmr_experimental_benchmark_sequential.py"
)

GPU_FILTER = 'regexp("L40S|H100|A100", DeviceName)'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


def record(status, **extra):
    data = dict(
        status=status,
        utc=datetime.now(timezone.utc).isoformat(),
        **extra
    )
    tmp = RECEIPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, RECEIPT)


def main():
    if RECEIPT.exists():
        print("C17 simulated automation:", load(RECEIPT)["status"])
        return

    if not PAIR.is_file():
        print("WAIT: C17 canonical checkpoint pair")
        return

    pair = load(PAIR)

    require(pair["label"] == "C17", "Wrong checkpoint label")
    require(pair["terminal_finalization"], "C17 is not terminal")
    require(pair["augmented"]["step"] == 9981780, "Wrong augmented step")

    aug = int(pair["augmented"]["step"])
    ref = int(pair["reference"]["step"])
    gap = abs(aug - ref)

    require(gap <= 25000, "C17 checkpoint gap exceeds policy")

    pattern = re.compile(
        rf"C17: PAIR aug={aug} ref={ref} gap={gap} "
        rf"SCHEDULED=submitted cluster=(\d+) finished=(True|False)"
    )

    if not WATCH.exists() or not pattern.search(WATCH.read_text()):
        print("WAIT: C17 Ref-Aug comparison submission")
        return

    require(
        not RUN.exists() and not INPUTS.exists(),
        "C17 simulated preparation already exists; review manually"
    )

    # Record the attempt BEFORE preparation or submission.
    # Any interrupted attempt requires manual review, preventing duplicates.
    record("PREPARING", augmented_step=aug, reference_step=ref)

    subprocess.run(
        [str(PY), str(PREPARE), "C17", "prepare-early"],
        check=True
    )

    manifest = load(RUN / "run_manifest.json")

    require(
        manifest["datasets"]["specteach"]["n_molecules"] == 209,
        "Wrong simulated cohort size"
    )

    for arm in ("augmented", "reference"):
        ck = manifest["checkpoints"][arm]
        expected = pair[arm]

        require(
            int(ck["global_step"]) == int(expected["step"]),
            f"Checkpoint step mismatch: {arm}"
        )
        require(
            Path(ck["path"]).resolve() ==
            Path(expected["archive"]).resolve(),
            f"Checkpoint path mismatch: {arm}"
        )

    expected_jobs = {
        f"specteach_{arm}_cfg{cfg}.sub"
        for arm, cfg in itertools.product(
            ("augmented", "reference"), range(3)
        )
    }

    gpu_jobs = []

    for sub in sorted((RUN / "jobs").glob("*.sub")):
        content = sub.read_text()
        if re.search(
            r"(?im)^\s*request_gpus\s*=\s*1\s*$",
            content
        ):
            gpu_jobs.append(sub)

    require(
        {p.name for p in gpu_jobs} == expected_jobs,
        "Unexpected GPU job configuration"
    )

    for sub in gpu_jobs:
        content = sub.read_text()

        existing = re.search(
            r"(?im)^\s*require_gpus\s*=\s*(.+)$",
            content
        )

        if existing:
            content = (
                content[:existing.start()]
                + f"require_gpus = ({existing.group(1)}) && {GPU_FILTER}"
                + content[existing.end():]
            )
        else:
            content, n = re.subn(
                r"(?im)^(\s*gpus_minimum_memory\s*=.*)$",
                lambda m: m.group(1)
                + "\nrequire_gpus = " + GPU_FILTER,
                content
            )
            require(n == 1, f"Unexpected GPU settings: {sub}")

        sub.write_text(content)

        # Verify the effective HTCondor ClassAd without submitting.
        with tempfile.TemporaryDirectory() as tmp:
            ad = Path(tmp) / "dryrun.ad"

            subprocess.run(
                ["condor_submit", "-dry-run", str(ad), str(sub)],
                check=True
            )

            compiled = ad.read_text()

            require(
                re.search(r"(?im)^RequestGPUs\s*=\s*1\s*$", compiled),
                f"Wrong GPU count: {sub}"
            )

            require(
                re.search(
                    r'(?im)^RequireGPUs\s*=.*'
                    r'regexp\("L40S\|H100\|A100",\s*DeviceName\)',
                    compiled
                ),
                f"Fast GPU restriction missing: {sub}"
            )

        print("GPU VALIDATION PASS:", sub.name, flush=True)

    record(
        "SUBMISSION_IN_PROGRESS",
        augmented_step=aug,
        reference_step=ref,
        run=str(RUN)
    )

    result = subprocess.run(
        [str(PY), str(LAUNCHER), "submit", "--run-dir", str(RUN)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )

    print(result.stdout, flush=True)

    require(result.returncode == 0, "DAG submission failed; review required")

    record(
        "SUBMITTED",
        augmented_step=aug,
        reference_step=ref,
        run=str(RUN),
        submission_output=result.stdout
    )

    print("PASS: C17 209-molecule simulated comparison submitted", flush=True)


with (STATE / "watch.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(0)

    main()
