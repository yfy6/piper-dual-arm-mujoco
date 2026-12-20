#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${GPU:-0}" --query-gpu=uuid --format=csv,noheader)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/xla-cache"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PWD/models}"
export PYTHONPATH="$PWD/simdeps:$PWD/../sim:$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" LP_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CHECKPOINT="${CHECKPOINT:-$PWD/9999}"
test -d "$CHECKPOINT/params" && test -f "$CHECKPOINT/assets/blue_cube_handover_lerobot/norm_stats.json" || { echo "Set CHECKPOINT to a PiPER checkpoint containing params/ and assets/." >&2; exit 1; }
exec "${POLICY_PYTHON:-$PWD/openpi/.venv/bin/python}" rollout.py "$@"
