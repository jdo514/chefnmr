
import fcntl
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

RETRY = 76

STALE_MESSAGES = {
    "Another candidate previously started; refusing a second run.",
    "Another candidate already claimed this campaign; exiting without training.",
}


def read_json(path):
    return json.loads(path.read_text())


def eviction_sequence(log, cluster, proc):

    events = []

    pattern = re.compile(
        r"^\s*(\d{3})\s+\((\d+)\.(\d+)\.(\d+)\)"
    )

    for line in log.read_text(errors="replace").splitlines():

        match = pattern.match(line)

        if not match:
            continue

        event, c, p, _ = map(int, match.groups())

        if c == cluster and p == proc:
            events.append(event)

    # 004 = eviction
    # 001 = execution
    # 005 = termination
    if not events or events[-1] != 5:
        return False

    executions = [
        i for i, event in enumerate(events) if event == 1
    ]

    if not executions:
        return False

    last_execute = executions[-1]

    return 4 in events[:last_execute]


def validate_hourly(campaign, segment, hourly):

    base = campaign.parent.parent
    python = base / "venv/bin/python"

    previous = read_json(
        campaign / f"segment_{segment-1:02d}" / "result.json"
    )

    code = """
import json
import sys
import torch

path, previous_epoch, previous_step = sys.argv[1:]

c = torch.load(
    path,
    map_location="cpu",
    weights_only=False,
    mmap=True
)

epoch = int(c["epoch"])
step = int(c["global_step"])

assert epoch >= int(previous_epoch)
assert step >= int(previous_step)
assert c.get("state_dict")
assert c.get("optimizer_states")
assert c.get("loops")

print(json.dumps({
    "epoch": epoch,
    "global_step": step,
    "optimizer_state_present": True,
    "training_loop_state_present": True
}))
"""

    before = hourly.stat()

    checked = subprocess.run(
        [
            str(python), "-c", code,
            str(hourly),
            str(previous["epoch"]),
            str(previous["global_step"])
        ],
        text=True,
        capture_output=True,
        timeout=300
    )

    if checked.returncode != 0:
        raise RuntimeError(
            "Hourly checkpoint validation failed: "
            + checked.stderr
        )

    after = hourly.stat()

    if (
        before.st_size,
        before.st_mtime_ns
    ) != (
        after.st_size,
        after.st_mtime_ns
    ):
        raise RuntimeError("Hourly checkpoint changed during validation")

    return json.loads(checked.stdout.strip().splitlines()[-1])


def retry_evicted(campaign, segment, gpus, raw_return, jobid):

    campaign = Path(campaign).resolve()

    if gpus != 1 or raw_return != 0 or segment < 2:
        return None

    folder = campaign / f"segment_{segment:02d}"

    if not folder.is_dir():
        return None

    if (folder / "result.json").exists():
        return None

    if (folder / ".winner_failed").exists():
        return None

    match = re.fullmatch(
        r"(\d+)(?:\.(\d+))?(?:\.\d+)?",
        jobid
    )

    if not match:
        return None

    cluster = int(match.group(1))
    proc = int(match.group(2) or 0)

    prefix = campaign / "condor" / f"S{segment:02d}_1"

    log = prefix.with_suffix(".log")
    out = prefix.with_suffix(".out")

    if not log.is_file() or not out.is_file():
        return None

    if not eviction_sequence(log, cluster, proc):
        return None

    lines = [
        line.strip()
        for line in out.read_text(errors="replace").splitlines()
        if line.strip()
    ]

    if not lines or lines[-1] not in STALE_MESSAGES:
        return None

    print(
        f"VERIFIED_EVICTION_RESTART segment={segment} job={jobid}",
        flush=True
    )

    meta = read_json(campaign / "campaign.json")
    key = meta["campaign_key"]

    constraint = (
        f'Spec2MolCampaignKey == "{key}" && '
        f'Spec2MolSegment == {segment}'
    )

    active = subprocess.check_output(
        [
            "condor_q",
            "-name", "condor-ap-lts.nmrbox.org",
            "-constraint", constraint,
            "-af", "ClusterId", "ProcId", "JobStatus"
        ],
        text=True,
        timeout=60
    ).strip()

    if active:
        raise RuntimeError(
            "Refusing recovery while segment jobs remain active: "
            + active
        )

    # Retain the original lock inode.
    # Do not delete or rename the lock file.
    with (folder / ".winner.lock").open("a+") as lock:

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        if (folder / "result.json").exists():
            return None

        if (folder / ".winner_failed").exists():
            return None

        owner_path = folder / ".winner_claim/owner.json"
        started_path = folder / "started.json"

        if not owner_path.is_file():
            raise RuntimeError("Missing claim owner")

        owner = read_json(owner_path)

        if owner.get("gpus") != 1:
            raise RuntimeError("Unexpected GPU claim owner")

        if started_path.exists():
            started = read_json(started_path)

            if started.get("gpus") != 1:
                raise RuntimeError("Unexpected started marker")

        hourly = folder / "hourly/last.ckpt"
        checkpoint_info = None

        if hourly.exists():

            if hourly.stat().st_size < 100 * 1024**2:
                raise RuntimeError("Incomplete hourly checkpoint")

            checkpoint_info = validate_hourly(
                campaign, segment, hourly
            )

        previous = (
            campaign /
            f"segment_{segment-1:02d}" /
            "last.ckpt"
        )

        if not previous.is_file():
            raise RuntimeError("Previous checkpoint missing")

        evidence_root = campaign / "eviction_retry_evidence"
        evidence_root.mkdir(exist_ok=True)

        evidence = Path(tempfile.mkdtemp(
            prefix=f"S{segment:02d}_{cluster}_{proc}_",
            dir=evidence_root
        ))

        # Preserve logs that the next attempt may overwrite.
        for suffix in (".out", ".err", ".log"):

            path = prefix.with_suffix(suffix)

            if path.is_file():
                shutil.copy2(path, evidence / path.name)

        for path in folder.glob("try_batch*.log"):
            shutil.copy2(path, evidence / path.name)

        for name in ("staging.json", "selected_datadir.txt"):

            path = folder / name

            if path.is_file():
                shutil.copy2(path, evidence / name)

        for attempt in folder.glob("attempt_batch*"):

            for name in ("run.json", "resolved_config.yaml"):

                path = attempt / name

                if path.is_file():

                    dest = evidence / attempt.name
                    dest.mkdir(exist_ok=True)

                    shutil.copy2(path, dest / name)

        record = {
            "segment": segment,
            "interrupted_job": jobid,
            "reason": "verified_eviction_then_stale_claim_exit",
            "resume_checkpoint": str(
                hourly if checkpoint_info else previous
            ),
            "checkpoint_validation": checkpoint_info,
            "checkpoint_sha256_recalculated": False,
            "full_scheduled_segment_completed": False
        }

        (evidence / "recovery.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )

        # Only reset execution claims.
        # Leave all model checkpoints untouched.
        for name in ("started.json", ".winner_claim"):

            path = folder / name

            if path.exists():
                path.rename(evidence / name)

        print(
            f"SAFE_EVICTION_RETRY segment={segment} "
            f"checkpoint={record['resume_checkpoint']} "
            f"evidence={evidence}",
            flush=True
        )

        # DAGMan retries nonzero results other than fatal code 90.
        return RETRY
