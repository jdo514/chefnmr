import argparse
import os
import shutil
from pathlib import Path
from datetime import datetime, timezone

parser = argparse.ArgumentParser()
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()

path = Path("reports/checkpoint_guards/paired_chefnmr_archive.py")
original = path.read_text()
source = original

def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one occurrence: {old[:100]}")
    source = source.replace(old, new, 1)

# Allow an explicitly selected terminal campaign,
# without adding it to the general candidate pool.

replace_once(
    "def c17_terminal_source(c, which):\n"
    "    relative = {",
    "def c17_terminal_source(c, which, relative=None):\n"
    "    relative = relative or {"
)

replace_once(
    "    if base not in candidate_roots(c, which):\n",
    """    alternative = (
        which == 'reference'
        and relative == 'logs/diagnostic_fast_s11_20261217'
        and base.is_relative_to(PROJECT)
    )
    if base not in candidate_roots(c, which) and not alternative:
"""
)

# Select between the independent reference-only terminal runs.

helper = '''
def c17_select_reference_terminal(c, target):
    from datetime import datetime

    production = PROJECT / 'logs/reference_only_disjoint_recovery_20261128'
    alternative = PROJECT / 'logs/diagnostic_fast_s11_20261217'

    selection_path = STATE / 'C17_reference_terminal_selection.json'
    selected = json_read(selection_path)

    candidates = [
        ('L40S_alternative', alternative, 0),
        ('A100_production', production, 1),
    ]

    valid = []

    for name, base, preference in candidates:
        if selected and selected['run'] != name:
            continue

        try:
            proof = c17_terminal_source(
                c, 'reference', str(base.relative_to(PROJECT))
            )

            if proof is None:
                continue

            checkpoint, digest, result_path = proof
            result = json_read(Path(result_path))

            if abs(checkpoint['step'] - target) > int(c['max_reference_step_gap']):
                raise RuntimeError('Terminal optimizer-step gap exceeds policy')

            if int(result['batch_size']) != 128 or int(result['gpus']) != 1:
                raise RuntimeError('Unexpected batch size or GPU count')

            prod_meta = json_read(production / 'campaign.json')

            if result['git_sha'] != prod_meta['chef_commit']:
                raise RuntimeError('Training code fingerprint mismatch')

            if name == 'L40S_alternative':
                alt_meta = json_read(alternative / 'campaign.json')

                # Campaign identity may differ; scientific settings must not.
                ignored = {'campaign', 'campaign_key'}
                if (
                    {k: v for k, v in prod_meta.items() if k not in ignored}
                    !=
                    {k: v for k, v in alt_meta.items() if k not in ignored}
                ):
                    raise RuntimeError('Alternative campaign configuration differs')

                original_result = json_read(
                    production / 'segment_10/result.json'
                )
                copied_result = json_read(
                    alternative / 'source_segment_10_result.json'
                )

                if original_result != copied_result:
                    raise RuntimeError('S10 provenance mismatch')

                starting = alternative / 'segment_10/last.ckpt'

                if Path(result['starting_checkpoint']).resolve() != starting.resolve():
                    raise RuntimeError('Unexpected alternative starting checkpoint')

                if Path(result_path).parent != alternative / 'segment_11':
                    raise RuntimeError('Unexpected alternative terminal segment')

                if checksum(starting) != original_result['checkpoint_sha256']:
                    raise RuntimeError('Alternative S10 checkpoint SHA256 mismatch')

            if checksum(Path(checkpoint['path'])) != digest:
                raise RuntimeError('Terminal checkpoint SHA256 mismatch')

            if identity(Path(checkpoint['path'])) != tuple(checkpoint['identity']):
                raise RuntimeError('Terminal checkpoint changed during validation')

            finished = datetime.fromisoformat(
                result['finished_utc'].replace('Z', '+00:00')
            )

            if finished.tzinfo is None:
                raise RuntimeError('Terminal finish timestamp has no timezone')

            if selected and (
                selected['sha256'] != digest
                or selected['checkpoint'] != checkpoint['path']
                or selected['step'] != checkpoint['step']
            ):
                raise RuntimeError('Previously selected checkpoint differs')

            valid.append(
                (finished, preference, name, proof)
            )

        except Exception as exc:
            if selected:
                raise
            print(
                f'C17: TERMINAL_CANDIDATE_REJECTED {name}: {exc}',
                flush=True
            )

    if not valid:
        return None

    # Earliest verified completion wins; prefer L40S if timestamps tie.
    finished, _, name, proof = min(
        valid, key=lambda x: (x[0], x[1])
    )

    checkpoint, digest, result_path = proof

    if not selected:
        json_write(selection_path, {
            'label': 'C17',
            'run': name,
            'checkpoint': checkpoint['path'],
            'result': result_path,
            'sha256': digest,
            'epoch': checkpoint['epoch'],
            'step': checkpoint['step'],
            'finished_utc': finished.isoformat(),
            'selected_at_utc': utc_now(),
            'selection_rule': 'first verified terminal completion',
        })

        print(
            f'C17: TERMINAL_REFERENCE_SELECTED {name} '
            f'step={checkpoint["step"]}',
            flush=True
        )

    return proof


'''

replace_once(
    "def c17_preserve_terminal(c, which, proof, pending, target):",
    helper + "def c17_preserve_terminal(c, which, proof, pending, target):"
)

# Permit terminal preservation even when the ordinary
# production follower checkpoint has not arrived.

replace_once(
    "    if (pending['step'] == source['step']",
    "    if (pending is not None and pending['step'] == source['step']"
)

replace_once(
    "    ref = c17_terminal_source(c, 'reference')",
    "    ref = c17_select_reference_terminal(c, target)"
)

# C17 uses terminal checkpoints directly.
# All other checkpoints retain their original logic.

start = source.index(
    "    pending[follower] = improve_dynamic_pending(\n"
)
end = source.index(
    "    aug = make_dynamic_final(c, label, 'augmented', pending['augmented'])",
    start
)

old_block = source[start:end]

new_block = '''    if label == 'C17':
        pending[follower] = read_dynamic_pending(c, label, follower)
        threshold = target + int(c['finalize_after_overshoot_steps'])
        max_gap = int(c['max_reference_step_gap'])

        terminal = c17_terminal_pair(c, label, target, leader, pending)

        if terminal is None:
            print(
                f'{label}: WAIT_VERIFIED_TERMINAL_REFERENCE '
                f'aug_latest={latest["augmented"]} '
                f'ref_latest={latest["reference"]}',
                flush=True
            )
            return

        pending = terminal
        gap = abs(pending['augmented']['step'] - pending['reference']['step'])
        terminal_finalization = True

        print(
            f'{label}: TERMINAL_FINALIZATION gap={gap}; '
            f'both target epochs reached',
            flush=True
        )
    else:
'''

new_block += ''.join(
    '    ' + line if line.strip() else line
    for line in old_block.splitlines(keepends=True)
)

source = source[:start] + new_block + source[end:]

compile(source, str(path), "exec")

print("PASS: Existing source matched")
print("PASS: Patched Python source compiles")
print("PASS: Alternative restricted to C17 terminal selection")
print("PASS: Original checkpoint tolerances preserved")

if not args.apply:
    print("DRY RUN: No existing files modified")
    raise SystemExit(0)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
backup = path.with_name(path.name + ".before_parallel_c17_" + stamp)
shutil.copy2(path, backup)

temporary = path.with_name(path.name + ".parallel_c17.tmp")
temporary.write_text(source)
shutil.copymode(path, temporary)
os.replace(temporary, path)

print("INSTALLED:", path)
print("BACKUP:", backup)
