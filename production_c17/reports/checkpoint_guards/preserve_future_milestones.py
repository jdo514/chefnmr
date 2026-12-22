#!/usr/bin/env python3

import gc
import hashlib
import json
import os
import re
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = (
    Path.home()
    / "spec2mol-chefnmr"
    / "logs/reference_only_disjoint_production_20261104"
)

ARCHIVE = ROOT / "milestone_archive"
CONFIG = ARCHIVE / "targets.json"

POLL_SECONDS = 45
STABILITY_SECONDS = 10
CAPTURE_RADIUS = 20

ARCHIVE.mkdir(parents=True, exist_ok=True)


def signature(path):
    s = path.stat()
    return (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def checkpoint_metadata(path):
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    epoch = int(ckpt["epoch"])
    step = int(ckpt["global_step"])
    del ckpt
    gc.collect()
    return epoch, step


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def update_nearest(folder, target):
    candidates = list(folder.glob("epoch*-step*.ckpt"))
    if not candidates:
        return

    def rank(path):
        epoch = int(re.search(r"epoch(\d+)", path.name).group(1))
        return (abs(epoch - target), -epoch)

    best = min(candidates, key=rank)

    temporary = folder / f".nearest-{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(best.name)

    os.replace(temporary, folder / "nearest.ckpt")

    print(
        f"NEAREST {folder.name}: {best.name}",
        flush=True,
    )


def preserve(source, before, epoch, step, label, target):
    folder = ARCHIVE / label
    folder.mkdir(parents=True, exist_ok=True)

    name = f"epoch{epoch:05d}-step{step:010d}.ckpt"
    destination = folder / name

    if destination.exists():
        update_nearest(folder, target)
        return True

    temporary = folder / f".{name}.{os.getpid()}.partial"

    print(
        f"CAPTURING {label}: {source.parent.parent.name}, "
        f"epoch={epoch}, step={step}",
        flush=True,
    )

    try:
        shutil.copy2(source, temporary)

        # Reject a copy if the hourly checkpoint changed.
        if signature(source) != before:
            print("SOURCE CHANGED DURING COPY; RETRY", flush=True)
            return False

        copied_epoch, copied_step = checkpoint_metadata(temporary)

        if (copied_epoch, copied_step) != (epoch, step):
            raise RuntimeError("Copied checkpoint metadata mismatch")

        # Compare actual file contents, not just checkpoint metadata.
        source_hash = sha256(source)

        if signature(source) != before:
            print("SOURCE CHANGED DURING HASH; RETRY", flush=True)
            return False

        copied_hash = sha256(temporary)

        if source_hash != copied_hash:
            raise RuntimeError("Source and copied SHA256 differ")

        os.replace(temporary, destination)

        record = {
            "milestone": label,
            "target_epoch": target,
            "checkpoint_epoch": epoch,
            "global_step": step,
            "source": str(source),
            "sha256": copied_hash,
            "bytes": destination.stat().st_size,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
        }

        (folder / f"{name}.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )

        update_nearest(folder, target)

        print(
            f"SAVED {label}: {destination.name}",
            flush=True,
        )
        return True

    finally:
        temporary.unlink(missing_ok=True)


print("=== MULTI-SEGMENT CHECKPOINT GUARD ===", flush=True)
print("Root:", ROOT, flush=True)
print("Archive:", ARCHIVE, flush=True)
print("Configuration:", CONFIG, flush=True)
print("Capture radius:", CAPTURE_RADIUS, "epochs", flush=True)

seen = {}

while True:
    try:
        targets = json.loads(CONFIG.read_text())
        config_signature = signature(CONFIG)

        sources = sorted(
            ROOT.glob("segment_[0-9][0-9]/hourly/last.ckpt"),
            key=lambda p: p.stat().st_mtime_ns,
        )

        for source in sources:
            before = signature(source)
            key = (before, config_signature)

            if seen.get(str(source)) == key:
                continue

            time.sleep(STABILITY_SECONDS)

            if signature(source) != before:
                continue

            epoch, step = checkpoint_metadata(source)

            if signature(source) != before:
                continue

            print(
                f"OBSERVED {source.parent.parent.name}: "
                f"epoch={epoch}, step={step}",
                flush=True,
            )

            completed = True

            for label, target in targets.items():
                target = int(target)

                if abs(epoch - target) <= CAPTURE_RADIUS:
                    if not preserve(
                        source, before, epoch, step, label, target
                    ):
                        completed = False
                        break

            if completed:
                seen[str(source)] = key

    except Exception:
        print("GUARD ERROR:", flush=True)
        traceback.print_exc()

    time.sleep(POLL_SECONDS)
