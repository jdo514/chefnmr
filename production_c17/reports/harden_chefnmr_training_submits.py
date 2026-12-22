#!/usr/bin/env python3
"""Safely harden *future* ChefNMR HTCondor DAG node submit files.

Dry run by default. Does not edit campaign.dag, running queue ClassAds,
training launchers, checkpoints, or the reference milestone monitor.

Targets augmented segments >= 6 and reference-only segments >= 4.
Already-submitted jobs retain their original ClassAds; verify queue separately.
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import re
import shutil
import sys

DEFAULT_CAMPAIGNS = (
    ("augmented", "logs/extended_augmented_disjoint_staged_v34_20261030", 6),
    ("reference", "logs/reference_only_disjoint_production_20261104", 4),
)
EXCLUDED_HOSTS = ("compute-1.bmrb.io", "compute-2.bmrb.io")
SUBMIT_FILE = re.compile(r"^S(\d{2})_([12])\.sub$")


def locate(lines: list[str], key: str) -> list[int]:
    pat = re.compile(r"^[ \t]*" + re.escape(key) + r"[ \t]*=", flags=re.I)
    return [i for i, line in enumerate(lines) if pat.match(line)]


def get_value(lines: list[str], key: str) -> str | None:
    ix = locate(lines, key)
    if len(ix) > 1:
        raise ValueError(f"Multiple '{key}' declarations; cannot safely edit")
    if ix:
        return lines[ix[0]].split("=", 1)[1].strip()
    return None


def put(lines: list[str], key: str, value: str) -> None:
    ix = locate(lines, key)
    if len(ix) > 1:
        raise ValueError(f"Multiple '{key}' declarations; cannot safely edit")
    new = f"{key} = {value}"
    if ix:
        lines[ix[0]] = new
    else:
        qi = next((i for i, line in enumerate(lines)
                   if re.match(r"^[ \t]*queue(?:\s|$)", line, re.I)), None)
        if qi is None:
            raise ValueError("No queue statement")
        lines.insert(qi, new)


def edit_submit(original: str, n_gpus: int) -> str:
    # This edit is intentionally limited to simple single-line submit entries.
    lines = original.splitlines()
    requested = get_value(lines, "request_gpus")
    if requested is None or not re.fullmatch(r"[12]", requested):
        raise ValueError("Missing or unexpected request_gpus")
    if int(requested) != n_gpus:
        raise ValueError("GPU count does not agree with node file name")

    # Guard against other hard-coded 38GB constraints in RequireGPUs.
    req_gpu = get_value(lines, "require_gpus")
    if req_gpu and re.search(r"\b(?:38000|38\s*GB|40000)\b", req_gpu, re.I):
        raise ValueError(f"Hard-coded GPU memory constraint in require_gpus: {req_gpu}")

    # Ensure no explicit minimum capability is silently lowered.
    previous_cap = get_value(lines, "gpus_minimum_capability")
    if previous_cap:
        try:
            capability = max(8.0, float(previous_cap))
        except ValueError as exc:
            raise ValueError(f"Non-numeric GPU capability: {previous_cap}") from exc
    else:
        capability = 8.0

    put(lines, "gpus_minimum_memory", "18000")  # MiB per GPU
    put(lines, "gpus_minimum_capability", f"{capability:g}")

    requirements = get_value(lines, "requirements")
    if requirements and requirements.rstrip().endswith("\\"):
        raise ValueError("Multiline requirements expression, manual review required")
    clauses = [f'(TARGET.Machine =!= "{host}")'
               for host in EXCLUDED_HOSTS if not requirements or host not in requirements]
    if clauses:
        combined = ' && '.join(clauses)
        updated = f"({requirements}) && {combined}" if requirements else combined
        put(lines, "requirements", updated)

    # Treat exit 75 as a *pre-training CUDA allocation failure* (observed in
    # existing launcher).  The bounded hold/release loop avoids consuming DAG
    # node retries; after 20 starts normal DAG failure handling takes over.
    retry_policy = {
        "on_exit_hold": "(ExitBySignal == false) && (ExitCode == 75) && (NumJobStarts < 20)",
        "on_exit_hold_subcode": "75",
        "periodic_release": "(JobStatus == 5) && (HoldReasonSubCode == 75) && ((time() - EnteredCurrentStatus) > 300)",
    }
    for key, value in retry_policy.items():
        prior = get_value(lines, key)
        if prior is not None and prior != value:
            raise ValueError(f"Existing '{key}' policy differs: {prior}")
        put(lines, key, value)
    return '\n'.join(lines) + '\n'


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".", type=pathlib.Path,
                   help="spec2mol-chefnmr project root")
    p.add_argument("--apply", action="store_true", help="Write changes with backups")
    args = p.parse_args()
    root = args.root.resolve()
    plans = []
    failures = []
    for label, relative, first_segment in DEFAULT_CAMPAIGNS:
        condor = root / relative / "condor"
        if not condor.is_dir():
            failures.append(f"Missing {label} submit directory: {condor}")
            continue
        matches = 0
        for path in sorted(condor.glob("S??_?.sub")):
            match = SUBMIT_FILE.fullmatch(path.name)
            if not match or int(match.group(1)) < first_segment:
                continue
            matches += 1
            try:
                current = path.read_text()
                updated = edit_submit(current, int(match.group(2)))
                plans.append((label, condor, path, current, updated))
            except Exception as exc:
                failures.append(f"{path}: {exc}")
        if not matches:
            failures.append(f"{label}: no future SXX_1/2 submit files found at {condor}")

    for label, _, path, current, updated in plans:
        status = "CHANGE" if updated != current else "ALREADY_OK"
        print(f"[{label}] {status} {path}")
        if updated != current:
            for key in ("request_gpus", "gpus_minimum_memory", "gpus_minimum_capability",
                        "requirements", "on_exit_hold", "on_exit_hold_subcode", "periodic_release"):
                print(f"    {key}: {get_value(updated.splitlines(), key)}")
    if failures:
        print("\nCHECK FAILED; no files modified:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 2
    print(f"\nVerified {len(plans)} node submit files in both campaigns.")
    if not args.apply:
        print("DRY RUN ONLY. Rerun with --apply after checking the planned changes.")
        return 0

    # Back up all changing files first; then apply the edits atomically.
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    originals = [x for x in plans if x[3] != x[4]]
    for _, condor, path, _, _ in originals:
        backup_dir = condor / f"hardening_backup_{stamp}"
        backup_dir.mkdir(exist_ok=True)
        shutil.copy2(path, backup_dir / path.name)
    for _, _, path, _, updated in originals:
        temp = path.with_name(f".{path.name}.{stamp}.tmp")
        temp.write_text(updated)
        temp.replace(path)
    print(f"APPLIED {len(originals)} changes; originals archived under condor/hardening_backup_{stamp}/")
    print("IMPORTANT: Existing queued/running jobs are NOT updated. Inspect condor_q job ClassAds.")
    print("IMPORTANT: This script does NOT change DAGMan RETRY limits or checkpoint behavior.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
