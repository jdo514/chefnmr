#!/usr/bin/env python3
"""CPU-only static safety checks; runtime NMRbox audit also required."""
from pathlib import Path
h=Path(__file__).resolve().parent
script=(h/'train_reference.py').read_text()
gen=(h/'make_campaign.py').read_text()
control=(h/'control.py').read_text()
launcher=(h/'run_reference.sh').read_text()
assert "spectral_variant_mode = 'reference'" in script
assert "ckpt = None  # fresh model weights" in script
assert 'EarlyStopping(' in script
assert 'train_time_interval=timedelta(minutes=60)' in script
assert 'save_last=False' in script
assert 'resume-checkpoint' not in gen
assert 'fresh_initialization=True' in gen
assert "prev.get('early_stopped', False)" in control
assert 'run_reference.sh' in gen and 'train_reference.py' in launcher
assert 'BATCHES=(128 64 32)' in launcher and 'BATCHES=(64 32)' in launcher
print('REFERENCE_ONLY_STATIC_PASS')
