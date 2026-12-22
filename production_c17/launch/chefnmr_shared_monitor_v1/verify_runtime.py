#!/usr/bin/env python3
"""Non-destructive confirmation that the NMRbox ChefNMR venv imports its own NumPy/PyTorch."""
import json
import os
import sys
from pathlib import Path

def check():
    root=Path(__file__).resolve().parents[2]
    expected=(root/'venv').resolve()
    print('PYTHON_EXECUTABLE',sys.executable)
    print('SYS_PREFIX',sys.prefix)
    print('EXPECTED_VENV',expected)
    if Path(sys.prefix).resolve()!=expected:
        raise RuntimeError('Wrong Python environment. Use "'+str(root/'venv/bin/python')+'"')
    try:
        import numpy as np
        import torch
    except Exception as err:
        raise RuntimeError('NumPy/PyTorch import failed in intended venv; '+
            'do not use system Python or install packages globally. Original error: '+repr(err)) from err
    print('NUMPY_VERSION',np.__version__,'NUMPY_FILE',np.__file__)
    print('TORCH_VERSION',torch.__version__,'TORCH_FILE',torch.__file__)
    print('RUNTIME_AUDIT_PASS')
if __name__=='__main__':check()
