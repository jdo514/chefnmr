
import sys
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

FATAL = 90

def main():
    control = sys.argv[1]
    args = sys.argv[2:]
    action = args[0]

    # Preserve the existing PRE behaviour.
    if action == "pre":
        rc = subprocess.call([
            sys.executable, control, *args
        ])
        return rc if rc in (0, 42) else FATAL

    if action != "post":
        return FATAL

    campaign = Path(args[1])
    segment = int(args[2])
    gpus = int(args[3])
    raw_return = int(args[4])
    jobid = args[5]

    if gpus != 1:
        return FATAL

    folder = campaign / f"segment_{segment:02d}"


    # Recover verified eviction/re-execution failures before
    # the original controller classifies missing results as fatal.
    from eviction_recovery import retry_evicted

    recovery_rc = retry_evicted(
        campaign, segment, gpus, raw_return, jobid
    )

    if recovery_rc is not None:
        return recovery_rc

    # Exit 11 is the existing launcher's GPU mismatch code.
    # Retry only if training demonstrably never started.
    if raw_return == 11:

        allowed = {".winner_claim", ".winner.lock"}

        if not folder.is_dir():
            return FATAL

        if set(p.name for p in folder.iterdir()) - allowed:
            print("Unsafe automatic retry: unexpected files",
                  flush=True)
            return FATAL

        owner_path = folder / ".winner_claim/owner.json"

        if not owner_path.is_file():
            return FATAL

        owner = json.loads(owner_path.read_text())

        if owner.get("gpus") != 1:
            return FATAL

        # Preserve failure evidence before resetting the claim.
        evidence = campaign / "gpu_retry_evidence"
        evidence.mkdir(exist_ok=True)

        dest = Path(tempfile.mkdtemp(
            prefix=f"S{segment:02d}_{jobid}_",
            dir=evidence
        ))

        for suffix in ("out", "err", "log"):
            source = (
                campaign / "condor" /
                f"S{segment:02d}_1.{suffix}"
            )
            if source.is_file():
                shutil.copy2(source, dest / source.name)

        folder.rename(dest / folder.name)

        print(
            f"SAFE_GPU_RETRY segment={segment} "
            f"job={jobid} evidence={dest}",
            flush=True
        )

        # Nonzero return requests a DAGMan node retry.
        return 11

    # All other outcomes use the original control logic.
    rc = subprocess.call([
        sys.executable, control, *args
    ])

    # Preserve success and the existing POST deferral code.
    # Other failures require manual review.
    return rc if rc in (0, 75) else FATAL

try:
    sys.exit(main())
except Exception as exc:
    print(f"SINGLE_GPU_CONTROL_ERROR: {exc}",
          file=sys.stderr, flush=True)
    sys.exit(FATAL)
