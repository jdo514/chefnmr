#!/usr/bin/env python3
"""Prepare a resume-aware ChefNMR reference-only production DAG from the tested smoke checkpoint.

Intentionally does NOT submit jobs, run inference/training, or alter augmented/monitor state.

Run inside the existing spec2mol-chefnmr repository on NMRbox indium.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_SMOKE_SHA256 = "a34afab3ddd2f9379281b6d22a4b8174596ab3fd75cc9ee44687bdbb79f9e218"
DEFAULT_CAMPAIGN = "reference_only_disjoint_production_20261104"
SMOKE_CAMPAIGN = "reference_only_disjoint_smoke_20261104"
MARKER = "# EXTERNAL_FULL_STATE_BOOTSTRAP_V1"


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(p: Path, value: str) -> None:
    temp = p.with_name(p.name + ".new")
    temp.write_text(value)
    os.replace(temp, p)


def modify_training_source(training: Path, base: Path) -> dict:
    old = training.read_text()
    if MARKER in old:
        return {"modified": False, "source_sha256": hash_file(training), "backup": None}
    pattern = re.compile(r"(?m)^(?P<indent>[ \t]*)print\('FRESH_INITIALIZATION' if ckpt is None else")
    matches = list(pattern.finditer(old))
    if len(matches) != 1:
        raise RuntimeError("Refusing unfamiliar train_reference.py: expected exactly one FRESH_INITIALIZATION print anchor")
    indent = matches[0].group("indent")
    # The path and checkpoint assignment are *before* the existing print and trainer.fit.
    # These names were observed in the validated live trainer; fail rather than guessing.
    for required in ("metadata = json.loads", "ckpt = campaign /", "trainer.fit(model, datamodule=dm, ckpt_path="):
        if required not in old:
            raise RuntimeError("Refusing unfamiliar train_reference.py: missing required pattern: " + required)
    block = '''# EXTERNAL_FULL_STATE_BOOTSTRAP_V1
if args.segment == 1 and ckpt is None:
    _bootstrap_file = campaign / 'initial_full_checkpoint.json'
    if not _bootstrap_file.is_file():
        raise RuntimeError('Production segment 1 must have initial_full_checkpoint.json; refusing fresh initialization')
    _bootstrap = json.loads(_bootstrap_file.read_text())
    _bootstrap_ckpt = Path(_bootstrap['checkpoint']).expanduser().resolve(strict=True)
    if not _bootstrap_ckpt.is_file() or _bootstrap_ckpt.stat().st_size < 100_000_000:
        raise RuntimeError('Invalid production bootstrap checkpoint: ' + str(_bootstrap_ckpt))
    import hashlib as _bootstrap_hashlib
    _sha = _bootstrap_hashlib.sha256()
    with _bootstrap_ckpt.open('rb') as _f:
        for _block in iter(lambda: _f.read(2**20), b''):
            _sha.update(_block)
    if _sha.hexdigest() != _bootstrap['sha256']:
        raise RuntimeError('Bootstrap checkpoint SHA256 mismatch; refusing to train')
    ckpt = _bootstrap_ckpt
    print('BOOTSTRAP_FULL_CHECKPOINT_SHA256_VERIFIED: ' + _sha.hexdigest(), flush=True)
'''
    injected = "\n".join(indent + line if line else "" for line in block.rstrip().splitlines()) + "\n"
    revised = old[:matches[0].start()] + injected + old[matches[0].start():]
    ast.parse(revised, filename=str(training))
    history = base / "logs" / "reference_resume_patch_history"
    history.mkdir(parents=True, exist_ok=True)
    before = hash_file(training)
    backup = history / f"train_reference.before_bootstrap.{before[:16]}.py"
    if backup.exists() and hash_file(backup) != before:
        raise RuntimeError("Existing script backup has mismatched hash")
    if not backup.exists():
        shutil.copy2(training, backup)
    atomic_write(training, revised)
    return {"modified": True, "source_sha256": hash_file(training), "backup": str(backup)}


def validate_smoke(base: Path) -> tuple[Path, dict]:
    src = base / "logs" / SMOKE_CAMPAIGN / "segment_02" / "last.ckpt"
    result_file = src.parent / "result.json"
    if not src.is_file() or not result_file.is_file():
        raise RuntimeError("Smoke Segment 2 full checkpoint/result.json missing")
    result = json.loads(result_file.read_text())
    for k, expected in (("epoch", 6), ("global_step", 5976), ("gpus", 1)):
        if result.get(k) != expected:
            raise RuntimeError(f"Smoke checkpoint differs: {k}={result.get(k)}; expected {expected}")
    if result.get("early_stopped") or result.get("target_reached"):
        raise RuntimeError("Smoke checkpoint marked terminal; refusing bootstrap")
    actual = hash_file(src)
    if actual != EXPECTED_SMOKE_SHA256 or actual != result.get("checkpoint_sha256"):
        raise RuntimeError(f"Smoke SHA256 mismatch: {actual}; expected {EXPECTED_SMOKE_SHA256}")
    if src.stat().st_size != result.get("checkpoint_bytes"):
        raise RuntimeError("Smoke checkpoint byte count mismatch")
    return src, result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path.cwd())
    p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    p.add_argument("--segments", type=int, default=24)
    p.add_argument("--hours", type=float, default=43.0)
    p.add_argument("--request-disk-gib", type=int, default=50)
    p.add_argument("--stop-patience-epochs", type=int, default=500)
    p.add_argument("--stop-min-delta", type=float, default=0.01)
    args = p.parse_args()
    base = args.base.expanduser().resolve(strict=True)
    if not (base / "chefnmr").is_dir() or not (base / "data/molecules.h5").is_file():
        raise RuntimeError("Run this in the real spec2mol-chefnmr repository")
    if not re.fullmatch(r"[a-zA-Z0-9_\-]+", args.campaign):
        raise RuntimeError("Campaign name contains unsafe characters")
    if args.campaign == SMOKE_CAMPAIGN:
        raise RuntimeError("Production campaign must have a distinct name")
    campaign = base / "logs" / args.campaign
    if campaign.exists():
        raise RuntimeError("Campaign already exists: " + str(campaign) + "; refusing overwrite")
    ckpt, smoke_result = validate_smoke(base)
    generator = base / "launch/reference_training_staged_v1/make_campaign.py"
    training = base / "launch/reference_training_staged_v1/train_reference.py"
    if not generator.is_file() or not training.is_file():
        raise RuntimeError("Expected validated reference launcher files missing")
    modified = modify_training_source(training, base)
    print("SOURCE_BOOTSTRAP_PATCH", json.dumps(modified, sort_keys=True), flush=True)
    py = base / "venv/bin/python"
    if not py.is_file():
        raise RuntimeError("ChefNMR venv interpreter not present")
    cmd = [str(py), str(generator), "--base", str(base), "--campaign", args.campaign,
           "--segments", str(args.segments), "--hours", str(args.hours),
           "--request-disk-gib", str(args.request_disk_gib),
           "--stop-patience-epochs", str(args.stop_patience_epochs),
           "--stop-min-delta", str(args.stop_min_delta)]
    print("GENERATE_PRODUCTION_DAG", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=base, check=True)
    metadata_file = campaign / "campaign.json"
    dag_file = campaign / "campaign.dag"
    if not metadata_file.is_file() or not dag_file.is_file():
        raise RuntimeError("Generator did not produce campaign.json and campaign.dag")
    metadata = json.loads(metadata_file.read_text())
    if abs(float(metadata.get("segment_hours", -1)) - args.hours) > 1e-8:
        raise RuntimeError("Campaign segment_hours is wrong")
    if int(metadata.get("segments", -1)) != args.segments:
        raise RuntimeError("Campaign segment count is wrong")
    if int(metadata.get("target_epochs", -1)) != 10000:
        raise RuntimeError("Campaign target_epochs is not 10000")
    bootstrap = {
        "checkpoint": str(ckpt), "sha256": EXPECTED_SMOKE_SHA256,
        "parent_campaign": SMOKE_CAMPAIGN, "parent_segment": 2,
        "parent_epoch": smoke_result["epoch"], "parent_global_step": smoke_result["global_step"],
        "continuation": "full PyTorch Lightning state through Trainer.fit(ckpt_path=...)"}
    atomic_write(campaign / "initial_full_checkpoint.json", json.dumps(bootstrap, indent=2) + "\n")
    (campaign / "reference_resume_provenance.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "initial_full_checkpoint": bootstrap,
        "training_script_sha256": hash_file(training),
        "generator_script_sha256": hash_file(generator),
        "preparation": "No GPU job submitted and no smoke run requested",
        "augmented_campaign": "UNCHANGED",
        "monitor": "UNCHANGED; update config only after reference production begins",
    }, indent=2) + "\n")
    print("\nPRODUCTION_PREPARATION_PASS")
    print("  campaign:", campaign)
    print("  segments:", args.segments, "hours each:", args.hours)
    print("  starting full checkpoint epoch:", smoke_result["epoch"], "step:", smoke_result["global_step"])
    print("  validated bootstrap checksum:", EXPECTED_SMOKE_SHA256)
    print("  reference-only source SHA256:", hash_file(training))
    print("  DAG:", dag_file)
    print("\nNO JOBS SUBMITTED. To start production, run:")
    print(f"  cd {base} && condor_submit_dag {dag_file}")
    print("Before submission, inspect the first .sub file and the generated campaign summary.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PRODUCTION_PREPARATION_FAILED:", type(exc).__name__, str(exc), file=sys.stderr)
        sys.exit(1)
