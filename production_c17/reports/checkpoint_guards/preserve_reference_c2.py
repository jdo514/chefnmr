#!/usr/bin/env python3

import os
import time
import gc
import hashlib
import shutil
from pathlib import Path

import torch

BASE = Path.home() / "spec2mol-chefnmr"

ROOT = (
    BASE
    / "logs/reference_only_disjoint_production_20261104"
)

SOURCE = ROOT / "segment_03/hourly/last.ckpt"

ARCHIVE = ROOT / "checkpoint2_archive"
ARCHIVE.mkdir(parents=True, exist_ok=True)

TARGET_EPOCH = 1406
MIN_EPOCH = 1390
MAX_EPOCH = 1425

POLL_SECONDS = 45


def signature(path):
    s = path.stat()
    return (s.st_ino, s.st_size, s.st_mtime_ns)


def metadata(path):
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

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def update_best():
    checkpoints = list(ARCHIVE.glob("epoch*-step*.ckpt"))

    if not checkpoints:
        return

    def rank(path):
        epoch = int(path.name.split("-")[0][5:])
        return (abs(epoch - TARGET_EPOCH), -epoch)

    best = min(checkpoints, key=rank)

    link = ARCHIVE / "checkpoint2_reference_nearest.ckpt"
    temporary_link = ARCHIVE / ".nearest_link.tmp"

    temporary_link.unlink(missing_ok=True)
    temporary_link.symlink_to(best.name)
    os.replace(temporary_link, link)

    print(
        f"CURRENT BEST CHECKPOINT: {best.name}",
        flush=True,
    )


print("=== REFERENCE CHECKPOINT 2 GUARD ===", flush=True)
print("Source:", SOURCE, flush=True)
print("Archive:", ARCHIVE, flush=True)
print("Target epoch:", TARGET_EPOCH, flush=True)
print("Capture window:", MIN_EPOCH, "-", MAX_EPOCH, flush=True)

last_seen = None

while True:

    temporary = None

    try:
        if not SOURCE.is_file():
            time.sleep(POLL_SECONDS)
            continue

        before = signature(SOURCE)

        if before == last_seen:
            time.sleep(POLL_SECONDS)
            continue

        # Avoid reading a checkpoint while it is being written.
        time.sleep(10)

        if signature(SOURCE) != before:
            continue

        epoch, step = metadata(SOURCE)

        if signature(SOURCE) != before:
            continue

        print(
            f"OBSERVED: epoch={epoch}, step={step}",
            flush=True,
        )

        if MIN_EPOCH <= epoch <= MAX_EPOCH:

            destination = (
                ARCHIVE
                / f"epoch{epoch:05d}-step{step:010d}.ckpt"
            )

            if not destination.exists():

                temporary = ARCHIVE / (
                    f".{destination.name}.{os.getpid()}.partial"
                )

                print(
                    f"CAPTURING: {destination.name}",
                    flush=True,
                )

                shutil.copy2(SOURCE, temporary)

                # Detect changes to the original during copying.
                if signature(SOURCE) != before:
                    print(
                        "Source changed during copy; retrying.",
                        flush=True,
                    )
                    temporary.unlink(missing_ok=True)
                    continue

                copied_epoch, copied_step = metadata(temporary)

                if (copied_epoch, copied_step) != (epoch, step):
                    raise RuntimeError(
                        "Copied checkpoint metadata mismatch"
                    )

                # Publish only after successful copy and validation.
                os.replace(temporary, destination)
                temporary = None

                checksum = sha256(destination)

                with open(
                    ARCHIVE / "SHA256SUMS", "a"
                ) as f:
                    f.write(
                        f"{checksum}  {destination.name}\n"
                    )

                print(
                    f"SAVED: {destination.name}",
                    flush=True,
                )
                print(
                    f"SHA256: {checksum}",
                    flush=True,
                )

            update_best()

        last_seen = before

        if epoch > MAX_EPOCH:
            update_best()
            if not list(ARCHIVE.glob("epoch*-step*.ckpt")):
                print(
                    "ERROR: Capture window passed without a snapshot.",
                    flush=True,
                )
                raise SystemExit(2)

            print(
                "TARGET WINDOW COMPLETE. Guard exiting.",
                flush=True,
            )
            break

    except (OSError, RuntimeError, EOFError, KeyError) as exc:
        print(
            f"Checkpoint temporarily unavailable: {exc}",
            flush=True,
        )

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    time.sleep(POLL_SECONDS)
