#!/bin/bash
set -e

PORT="${PORT:-9001}"
HOST="${HOST:-0.0.0.0}"
NUM_WORKERS="${NUM_WORKERS:-1}"

if nvidia-smi > /dev/null 2>&1; then
    ARCH=$(python3 -c "import torch; print(torch.cuda.get_device_capability())" 2>/dev/null || echo "unknown")
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo "unknown")
    echo "[roboflow-blackwell] GPU detected: $GPU_NAME (compute $ARCH)"
    echo "[roboflow-blackwell] PyTorch CUDA archs: $(python3 -c 'import torch; print(torch.cuda.get_arch_list())')"
else
    echo "[roboflow-blackwell] No GPU detected — running in CPU mode"
fi

exec uvicorn gpu_http:app --workers "$NUM_WORKERS" --host "$HOST" --port "$PORT"
