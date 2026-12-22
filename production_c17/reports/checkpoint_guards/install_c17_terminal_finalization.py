#!/usr/bin/env python3
"""Install the C17-only terminal finalization extension. Default: dry-run."""
import argparse, datetime, fcntl, hashlib, os, shutil, tempfile
from pathlib import Path

EXPECTED = '567e06134243933e486b47dfdd05142fd0ffabc8fd988b1a8225c50b5c92b8e5'
PATCHED = 'fce291a0a029a06ab5865bcbc84436b60dedd817a701e46dad162edcf516da0e'
HELPER = '# C17 terminal finalization: keep the optimizer-step tolerance unchanged.\ndef c17_terminal_source(c, which):\n    relative = {\n        \'augmented\': \'logs/extended_augmented_disjoint_continuation_20261124\',\n        \'reference\': \'logs/reference_only_disjoint_recovery_20261128\',\n    }[which]\n    base = (PROJECT / relative).resolve()\n    if base not in candidate_roots(c, which):\n        raise RuntimeError(f\'C17: terminal campaign is not in policy: {base}\')\n    found = []\n    for result_path in sorted(base.glob(\'segment_[0-9][0-9]/result.json\')):\n        result = json_read(result_path)\n        if not result or result.get(\'target_reached\') is not True:\n            continue\n        if int(result[\'target_epochs\']) != 10000 or int(result[\'epoch\']) != 10000:\n            raise RuntimeError(f\'C17: unexpected terminal epoch: {result_path}\')\n        p = result_path.parent / \'last.ckpt\'\n        if Path(result[\'checkpoint\']).resolve() != p.resolve():\n            raise RuntimeError(f\'C17: terminal checkpoint path mismatch: {result_path}\')\n        source = inspect(p, c) if p.is_file() else None\n        if source is None:\n            continue  # Wait for a stable final checkpoint.\n        digest = result[\'checkpoint_sha256\']\n        if (source[\'epoch\'] != int(result[\'epoch\']) or\n            source[\'step\'] != int(result[\'global_step\']) or\n            source[\'identity\'][2] != int(result[\'checkpoint_bytes\']) or\n            not isinstance(digest, str) or len(digest) != 64 or\n            any(ch not in \'0123456789abcdef\' for ch in digest)):\n            raise RuntimeError(f\'C17: terminal result/checkpoint mismatch: {result_path}\')\n        import torch\n        obj = torch.load(p, map_location=\'meta\', mmap=True, weights_only=False)\n        full = bool(obj.get(\'optimizer_states\')) and bool(obj.get(\'state_dict\'))\n        del obj\n        if identity(p) != tuple(source[\'identity\']):\n            continue\n        if not full:\n            raise RuntimeError(f\'C17: terminal checkpoint lacks full state: {p}\')\n        found.append((source, digest, str(result_path)))\n    if len(found) > 1:\n        raise RuntimeError(f\'C17: ambiguous terminal results for {which}\')\n    return found[0] if found else None\n\n\ndef c17_preserve_terminal(c, which, proof, pending, target):\n    source, digest, result_path = proof\n    # Reuse the verified pending copy if it is the actual terminal checkpoint.\n    if (pending[\'step\'] == source[\'step\'] and pending[\'epoch\'] == source[\'epoch\'] and\n        pending[\'bytes\'] == source[\'identity\'][2] and pending[\'sha256\'] == digest):\n        record = dict(pending)\n    else:\n        # At equal step an hourly snapshot can differ from the final full state.\n        # Preserve the true terminal checkpoint without overwriting any archive.\n        final = archive_path(c, which) / \'C17.ckpt\'\n        if final.exists():\n            raise RuntimeError(f\'C17/{which}: existing final archive differs from terminal result\')\n        dest = archive_path(c, which) / \'pending\' / f\'C17-{which}-terminal-step{source["step"]:010d}.ckpt\'\n        if dest.exists():\n            if dest.stat().st_size != source[\'identity\'][2] or checksum(dest) != digest:\n                raise RuntimeError(f\'C17/{which}: unexpected terminal pending file {dest}\')\n            record = dict(archive=str(dest), source=source[\'path\'], epoch=source[\'epoch\'],\n                          step=source[\'step\'], bytes=dest.stat().st_size, sha256=digest,\n                          archived_at_utc=utc_now(), recovered_copy_after_crash=True)\n        else:\n            record = copy_verified(source, dest)\n            if record[\'sha256\'] != digest:\n                raise RuntimeError(f\'C17/{which}: terminal result SHA256 mismatch\')\n        record.update(label=\'C17\', which=which, target_step=target,\n                      source_mtime_ns=int(source[\'identity\'][3]),\n                      absolute_target_gap=abs(source[\'step\'] - target))\n    record[\'terminal_result\'] = result_path\n    record[\'terminal_checkpoint\'] = source[\'path\']\n    record[\'terminal_sha256\'] = digest\n    json_write(dynamic_pending_path(\'C17\', which), record)\n    # Any superseded pending file is deliberately retained for audit.\n    return record\n\n\ndef c17_terminal_pair(c, label, target, leader, pending):\n    if label != \'C17\':\n        return None\n    if not (STATE / \'pairs\' / \'C16.json\').is_file():\n        return None\n    ref = c17_terminal_source(c, \'reference\')\n    if ref is None:\n        return None\n    aug = c17_terminal_source(c, \'augmented\')\n    if aug is None:\n        return None\n    if leader != \'augmented\' or aug[0][\'step\'] != target or target != 9981780:\n        raise RuntimeError(\'C17: terminal augmented checkpoint is not the established anchor\')\n    gap = abs(aug[0][\'step\'] - ref[0][\'step\'])\n    if gap > int(c[\'max_reference_step_gap\']):\n        raise RuntimeError(f\'C17: terminal gap {gap} exceeds existing policy\')\n    return {which: c17_preserve_terminal(c, which, proof, pending[which], target)\n            for which, proof in ((\'augmented\', aug), (\'reference\', ref))}\n\n\n'
MARKER = 'def handle_dynamic(c: dict, label: str, target: int,\n'
OLD = '    if any(latest[which] < threshold for which in (\'augmented\', \'reference\')):\n        print(f\'{label}: PAIR_PENDING gap={gap} target={target} \'\n              f\'waiting_until_both_pass={threshold} \'\n              f\'aug_latest={latest["augmented"]} ref_latest={latest["reference"]}\', flush=True)\n        return\n'
NEW = '    terminal_finalization = False\n    if any(latest[which] < threshold for which in (\'augmented\', \'reference\')):\n        terminal = c17_terminal_pair(c, label, target, leader, pending)\n        if terminal is None:\n            print(f\'{label}: PAIR_PENDING gap={gap} target={target} \'\n                  f\'waiting_until_both_pass={threshold} \'\n                  f\'aug_latest={latest["augmented"]} ref_latest={latest["reference"]}\', flush=True)\n            return\n        pending = terminal\n        gap = abs(pending[\'augmented\'][\'step\'] - pending[\'reference\'][\'step\'])\n        terminal_finalization = True\n        print(f\'{label}: TERMINAL_FINALIZATION gap={gap}; both target epochs reached\', flush=True)\n'
OLD2 = "    json_write(STATE / 'pairs' / f'{label}.json', pair)\n    for which in ('augmented', 'reference'):\n"
NEW2 = "    if terminal_finalization:\n        pair.update(method='terminal checkpoints at completed target epochs within existing optimizer-step tolerance',\n                    note='C17 only: no future closer checkpoint after both campaigns reach target epochs.',\n                    terminal_finalization=True, normal_overshoot_threshold=threshold,\n                    max_reference_step_gap=max_gap)\n    json_write(STATE / 'pairs' / f'{label}.json', pair)\n    for which in ('augmented', 'reference'):\n"

def digest(s):
    return hashlib.sha256(s.rstrip().encode()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply', action='store_true')
    args=ap.parse_args()
    guard=Path('reports/checkpoint_guards/paired_chefnmr_archive.py').resolve()
    if not guard.is_file():
        raise SystemExit('Run from ~/spec2mol-chefnmr')
    lock=guard.parent / '.paired_archive_C3_C10.lock'
    with lock.open('a+') as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        source=guard.read_text()
        if digest(source)==PATCHED:
            print('Already installed; no changes.'); return
        if digest(source)!=EXPECTED:
            raise SystemExit('REFUSED: live guard differs from reviewed source; no changes made')
        for needle in (MARKER,OLD,OLD2):
            if source.count(needle)!=1:
                raise SystemExit('REFUSED: unexpected source structure')
        updated=source.replace(MARKER,HELPER+MARKER).replace(OLD,NEW).replace(OLD2,NEW2)
        compile(updated,str(guard),'exec')
        if digest(updated)!=PATCHED:
            raise SystemExit('REFUSED: patch fingerprint mismatch')
        print('PASS: reviewed guard matched; patched source compiles; C17-only terminal branch')
        if not args.apply:
            print('DRY RUN: no guard or policy changes. Re-run with --apply to install.'); return
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=guard.with_name(guard.name+'.before_c17_terminal_'+stamp)
        shutil.copy2(guard,backup)
        fd,name=tempfile.mkstemp(prefix='.c17-terminal-',dir=guard.parent)
        temp=Path(name)
        try:
            with os.fdopen(fd,'w') as f:
                f.write(updated); f.flush(); os.fsync(f.fileno())
            os.chmod(temp,guard.stat().st_mode & 0o777)
            os.replace(temp,guard)
        finally:
            temp.unlink(missing_ok=True)
        print('INSTALLED:',guard)
        print('BACKUP:',backup)
        print('Existing cron will use the patch on its next scan. No restart needed.')

if __name__=='__main__': main()
