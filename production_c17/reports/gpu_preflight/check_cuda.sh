#!/usr/bin/env bash
set -euo pipefail

BASE="/home/nmrbox/0015/jdonner/spec2mol-chefnmr"

echo "=== MACHINE ==="
hostname -f
date -u

echo
echo "=== CUDA ENVIRONMENT ==="
env | grep -E 'CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES' || true

echo
echo "=== NVIDIA DRIVER ==="
nvidia-smi -L || true

echo
echo "=== PYTORCH CUDA TEST ==="

"$BASE/venv/bin/python" - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("Device count:", torch.cuda.device_count())

assert torch.cuda.device_count() == 1, "Expected exactly one GPU"

print("GPU:", torch.cuda.get_device_name(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())

assert torch.cuda.is_bf16_supported(), "BF16 unsupported"

a = torch.randn(
    1024, 1024,
    device="cuda",
    dtype=torch.bfloat16
)

b = a @ a
torch.cuda.synchronize()

print("GPU computation:", b.shape)
print("CUDA INITIALIZATION TEST: PASS")
PY
