#!/usr/bin/env bash
# Run from the repository root in an environment with the development dependencies.
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for this check")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}")
PY
python -m pytest -q -rs
python scripts/benchmark.py 1024 cuda --release dr4 --dtype float32 --threads "$OMP_NUM_THREADS"
