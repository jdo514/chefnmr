#!/usr/bin/env python3
"""Run the verified Stage A CLI under an explicit process RNG seed.

Does NOT modify the Stage A evaluator or ChefNMR code. Its effect can be
superseded if Stage A reseeds internally; reproducibility must still be tested.
"""
import argparse
import os
import random
import runpy
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--script', type=Path, required=True)
    # Everything after --script PATH belongs verbatim to the Stage A CLI.
    # argparse.REMAINDER by itself rejects leading --base; split explicitly.
    try:
        pos=sys.argv.index('--script')
        if pos+1>=len(sys.argv):raise ValueError('missing Stage A script path')
    except ValueError as e:
        ap.error(f'--script PATH is required: {e}')
    a=ap.parse_args(sys.argv[1:pos+2])
    stage_args=sys.argv[pos+2:]
    if not (0 <= a.seed < 2**32):
        ap.error('seed must be an unsigned 32-bit integer')
    script = a.script.resolve(strict=True)
    random.seed(a.seed)
    import numpy as np
    np.random.seed(a.seed)
    import torch
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    print('STAGE_A_SEED_WRAPPER_INIT',
          f'seed={a.seed}', f'PYTHONHASHSEED={os.getenv("PYTHONHASHSEED", "unset")}',
          f'script={script}',flush=True)
    argv=list(stage_args)
    if argv and argv[0]=='--': argv=argv[1:]
    sys.argv=[str(script),*argv]
    sys.path.insert(0,str(script.parent))
    runpy.run_path(str(script),run_name='__main__')


if __name__ == '__main__':
    main()
