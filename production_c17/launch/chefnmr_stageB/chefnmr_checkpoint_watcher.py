#!/usr/bin/env python3
"""Read-only training checkpoint watcher, with independent immutable snapshots.

Watches completed augmented segments, then preserves reference-only *full*
Lightning checkpoints close to each augmented segment's optimizer step count.
Neither training campaign, its checkpoints nor its metadata are modified.

Modes:
  --once --dry-run   inspect, write nothing
  --once             snapshot available candidates and exit
  (default)          repeat every --interval seconds

Requires the ChefNMR venv's torch installation. Use ONLY checkpoints you trust.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from datetime import datetime, timezone


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checkpoint_meta(path: Path) -> tuple[int, int]:
    import torch
    c = torch.load(path, map_location="meta", mmap=True, weights_only=False)
    return int(c["epoch"]), int(c["global_step"])


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def same_stat(a, b):
    return (a.st_ino, a.st_size, a.st_mtime_ns) == (b.st_ino, b.st_size, b.st_mtime_ns)


def stable(path: Path, min_size: int, age: int) -> bool:
    try:
        x = path.stat()
        return x.st_size >= min_size and (time.time() - x.st_mtime >= age)
    except FileNotFoundError:
        return False


def create_snapshot(source: Path, destination: Path, immutable: bool, args) -> str:
    """Atomically install a verified snapshot. For immutable files use a hardlink
    when supported by the filesystem (no extra 2.15GB). Otherwise copy and hash.
    """
    if destination.exists():
        if checkpoint_meta(destination) != checkpoint_meta(source):
            raise RuntimeError(f"Existing snapshot metadata mismatch: {destination}")
        return hash_file(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    st0 = source.stat()
    if st0.st_size < args.min_size_bytes:
        raise RuntimeError(f"Too-small source checkpoint: {source}")
    if not immutable and time.time() - st0.st_mtime < args.stable_seconds:
        raise RuntimeError(f"Hourly checkpoint still too fresh: {source}")
    tmp = destination.with_name(destination.name + f".partial.{os.getpid()}")
    try:
        if immutable:
            try:
                os.link(source, tmp)
                digest = hash_file(tmp)
                if not same_stat(st0, source.stat()):
                    raise RuntimeError("Source changed during hardlink verification")
            except OSError:
                if tmp.exists():
                    tmp.unlink()
                digest = copy_verify(source, tmp)
        else:
            digest = copy_verify(source, tmp)
        if not same_stat(st0, source.stat()):
            raise RuntimeError(f"Source changed while snapshotting: {source}")
        if checkpoint_meta(tmp) != checkpoint_meta(source):
            raise RuntimeError("Snapshot and source checkpoint metadata differ")
        os.replace(tmp, destination)
        return digest
    finally:
        if tmp.exists():
            tmp.unlink()


def copy_verify(source: Path, tmp: Path) -> str:
    h = hashlib.sha256()
    with source.open("rb") as inp, tmp.open("xb") as out:
        for block in iter(lambda: inp.read(8 * 1024 * 1024), b""):
            h.update(block)
            out.write(block)
        out.flush()
        os.fsync(out.fileno())
    digest = h.hexdigest()
    if hash_file(tmp) != digest:
        raise RuntimeError(f"SHA256 verification FAILED: {tmp}")
    return digest


def get_augmented_targets(root: Path):
    found = []
    for p in sorted(root.glob("segment_*/result.json")):
        if not re.fullmatch(r"segment_\d+", p.parent.name):
            continue
        ck = p.parent / "last.ckpt"
        if not ck.is_file():
            continue
        try:
            d = json.loads(p.read_text())
            found.append({"segment":p.parent.name, "epoch":int(d["epoch"]),
                          "step":int(d["global_step"]), "source":ck})
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            print(f"WARNING: Cannot interpret augmented result {p}: {e}", flush=True)
    return sorted(found, key=lambda x:x["step"])


def available_reference(root: Path, min_size: int, age: int):
    """Candidate sources: completed reference segments and *latest* active hourly.
    Older hourly files may be listed too: they are still stable and safe to inspect,
    but won't match new milestones.
    """
    out=[]
    for result in sorted(root.glob("segment_*/result.json")):
        ck = result.parent / "last.ckpt"
        if ck.exists() and stable(ck, min_size, 0):
            out.append((ck, True))
    for ck in sorted(root.glob("segment_*/hourly/last.ckpt")):
        if stable(ck, min_size, age):
            out.append((ck, False))
    return out


def existing_frozen_reference(base: Path):
    return base / "logs/stageA_matched_comparison_v1/checkpoints/reference_epoch0728_step725089.ckpt"


def resolve_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=Path.cwd())
    p.add_argument("--augmented-root",type=Path)
    p.add_argument("--reference-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--interval",type=int,default=300)
    p.add_argument("--max-gap-steps",type=int,default=30000,
                   help="Max allowed optimizer-step gap for a preserved pair")
    p.add_argument("--stable-seconds",type=int,default=180)
    p.add_argument("--min-size-bytes",type=int,default=1_000_000_000)
    p.add_argument("--once",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    args.base=args.base.expanduser().resolve()
    args.augmented_root=(args.augmented_root or args.base/"logs/extended_augmented_disjoint_staged_v34_20261030").resolve()
    args.reference_root=(args.reference_root or args.base/"logs/reference_only_disjoint_production_20261104").resolve()
    args.output=(args.output or args.base/"logs/comparison_checkpoints").resolve()
    if args.interval < 60 or args.max_gap_steps < 1 or args.stable_seconds < 0:
        p.error("Invalid interval, step tolerance or stability age")
    if not args.augmented_root.is_dir() or not args.reference_root.is_dir():
        p.error("Production campaign directory missing")
    return args


def run_once(args) -> None:
    path = args.output/"comparison_manifest.json"
    state = json.loads(path.read_text()) if path.is_file() else {
        "schema":"chefnmr_comparison_checkpoint_watcher_v1",
        "created_utc":utc(),"targets":{}}
    changed = False
    targets = get_augmented_targets(args.augmented_root)
    references = available_reference(args.reference_root,args.min_size_bytes,args.stable_seconds)
    # Read metadata only for stable source files, not for actively written hourly files.
    options=[]
    for path_ref, immutable in references:
        try:
            ep, step = checkpoint_meta(path_ref)
            options.append({"path":path_ref, "immutable":immutable,
                            "epoch":ep,"step":step})
        except Exception as exc:
            print(f"WARN reference checkpoint unreadable; skipping {path_ref}: {exc}",flush=True)
    print(f"\n[{utc()}] targets={len(targets)} reference_checkpoint_sources={len(options)} dry_run={args.dry_run}",flush=True)
    for t in targets:
        key=t["segment"]
        record = state["targets"].get(key)
        if record is None:
            record={"target_augmented_segment":key,
                    "target_epoch":t["epoch"],"target_optimizer_step":t["step"],
                    "reference":None,"locked":False}
            if not args.dry_run:
                state["targets"][key]=record
                changed=True
        if "augmented" not in record:
            if args.dry_run:
                print(f"  {key}: augmented source epoch={t['epoch']} step={t['step']} (would snapshot)",flush=True)
            else:
                ae, st = checkpoint_meta(t["source"])
                if (ae,st)!=(t["epoch"],t["step"]):
                    raise RuntimeError(f"Augmented result/checkpoint mismatch for {key}")
                dest=args.output/"augmented"/f"{key}_epoch{ae:05d}_step{st:09d}.ckpt"
                digest=create_snapshot(t["source"],dest,True,args)
                record["augmented"]={"checkpoint":str(dest),"source":str(t["source"]),
                                     "epoch":ae,"step":st,"sha256":digest}
                changed=True
                print(f"  {key}: AUGMENTED_PRESERVED epoch={ae} step={st}",flush=True)
        if record.get("locked"):
            ref=record.get("reference")
            print(f"  {key}: LOCKED reference_epoch={ref['epoch'] if ref else '?'} reference_step={ref['step'] if ref else '?'} gap={ref['gap_steps'] if ref else '?'}",flush=True)
            continue
        # Preserve existing, intentionally frozen epoch-728 as C1 baseline.
        initial_frozen=existing_frozen_reference(args.base)
        if key=="segment_01" and record.get("reference") is None and initial_frozen.exists():
            if args.dry_run:
                print("  segment_01: found preserved reference epoch728/step725089; would register",flush=True)
            else:
                ep, st=checkpoint_meta(initial_frozen)
                gap=abs(st-t["step"])
                if (ep,st)!=(728,725089) or gap>args.max_gap_steps:
                    raise RuntimeError("Original reference epoch728 snapshot is inconsistent")
                dest=args.output/"reference"/f"for_{key}_epoch{ep:05d}_step{st:09d}.ckpt"
                digest=create_snapshot(initial_frozen,dest,True,args)
                record["reference"]={"checkpoint":str(dest),"source":str(initial_frozen),
                                     "epoch":ep,"step":st,"gap_steps":gap,"sha256":digest}
                record["locked"]=True
                changed=True
                print(f"  {key}: REGISTERED_FROZEN_REFERENCE epoch={ep} step={st} gap={gap}",flush=True)
            continue
        candidates=sorted((r for r in options if abs(r["step"]-t["step"]) <= args.max_gap_steps),
                          key=lambda r:(abs(r["step"]-t["step"]),not r["immutable"]))
        best_now=candidates[0] if candidates else None
        saved=record.get("reference")
        previous_gap=saved["gap_steps"] if saved else float("inf")
        # A reference timestamp at or above the target means the nearest
        # available point after crossing can be decided, without waiting longer.
        crossed=any(r["step"] >= t["step"] for r in options)
        if best_now and abs(best_now["step"]-t["step"]) < previous_gap:
            if args.dry_run:
                print(f"  {key}: candidate ref epoch={best_now['epoch']} step={best_now['step']} gap={abs(best_now['step']-t['step'])} (would snapshot)",flush=True)
            else:
                r=best_now
                dest=args.output/"reference"/f"for_{key}_epoch{r['epoch']:05d}_step{r['step']:09d}.ckpt"
                digest=create_snapshot(r["path"],dest,r["immutable"],args)
                record["reference"]={"checkpoint":str(dest),"source":str(r["path"]),
                                     "epoch":r["epoch"],"step":r["step"],
                                     "gap_steps":abs(r["step"]-t["step"]),"sha256":digest}
                changed=True
                print(f"  {key}: REFERENCE_PRESERVED epoch={r['epoch']} step={r['step']} gap={record['reference']['gap_steps']}",flush=True)
        else:
            print(f"  {key}: {('waiting' if not saved else 'candidate saved')} target={t['step']} saved_gap={previous_gap if saved else 'none'}",flush=True)
        # Lock after observing target crossing only when a valid candidate exists.
        # A fully finished reference segment still counts as a crossing.
        if not args.dry_run and crossed and record.get("reference"):
            record["locked"]=True
            changed=True
            print(f"  {key}: PAIR_LOCKED gap={record['reference']['gap_steps']}",flush=True)
        elif crossed and not record.get("reference") and not (args.dry_run and best_now is not None):
            print(f"  WARNING {key}: REFERENCE ALREADY PAST TARGET but no checkpoint within tolerance. Consider raising tolerance or manually selecting a best weights-only checkpoint.",flush=True)
    if changed and not args.dry_run:
        state["updated_utc"]=utc()
        args.output.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(state,indent=2,sort_keys=True)+"\n")
            os.replace(tmp,path)
        finally:
            if tmp.exists():tmp.unlink()
        print(f"MANIFEST_UPDATED {path}",flush=True)


def main():
    args=resolve_args()
    if args.dry_run:
        run_once(args)
        return
    args.output.mkdir(parents=True,exist_ok=True)
    lock_path=args.output/".watcher.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another checkpoint watcher already holds the lock",file=sys.stderr)
            raise SystemExit(2)
        while True:
            try:
                run_once(args)
            except Exception as exc:
                print(f"WATCHER_TICK_FAILED {utc()} {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
                if args.once:
                    raise
            if args.once:
                break
            time.sleep(args.interval)

if __name__ == "__main__":
    main()
