# Aitherium

Open-source tools for AI infrastructure, computer vision, and GPU computing.

---

## roboflow-blackwell

**Drop-in replacement for `roboflow/roboflow-inference-server-gpu` with full Blackwell GPU support.**

The stock Roboflow inference image ships PyTorch 2.6 / CUDA 12.4 with GPU kernels up to sm_90 (Hopper). If you have an RTX 5090, RTX 5080, B100, B200, or any Blackwell GPU, every inference call fails:

```
CUDA error: no kernel image is available for execution on the device
```

`roboflow-blackwell` fixes this with PyTorch 2.11 / CUDA 12.9, supporting every NVIDIA GPU from Maxwell (2014) through Blackwell (2025).

### Quick Start

```bash
docker pull ghcr.io/aitherium/roboflow-blackwell:latest

docker run -d --name roboflow-inference \
  --gpus all -p 9001:9001 \
  -e ROBOFLOW_API_KEY=your_key_here \
  ghcr.io/aitherium/roboflow-blackwell:latest
```

### What's Included

| Component | Stock Image | roboflow-blackwell |
|---|---|---|
| PyTorch | 2.6 (CUDA 12.4) | 2.11 (CUDA 12.9) |
| Max GPU arch | sm_90 (Hopper) | sm_120 (Blackwell) + PTX |
| pycuda | Missing | Pre-installed |
| ONNX Runtime | CPU only | GPU (CUDAExecutionProvider + TensorRT) |
| Image size | ~31 GB | ~24 GB |

### Supported GPUs

| GPU | Architecture | Supported |
|---|---|---|
| GTX 900 series | Maxwell (sm_50) | Yes |
| GTX 1000 series | Pascal (sm_60) | Yes |
| V100 | Volta (sm_70) | Yes |
| RTX 2000 series | Turing (sm_75) | Yes |
| RTX 3000 / A100 | Ampere (sm_80/86) | Yes |
| RTX 4000 / L40 | Ada Lovelace (sm_89) | Yes |
| H100 / H200 | Hopper (sm_90) | Yes |
| B200 | Thorpe (sm_100) | Yes |
| **RTX 5090 / 5080** | **Blackwell (sm_120)** | **Yes** |

Plus `compute_120` PTX fallback for future architectures.

### Verify

```bash
# Check GPU architecture support
docker exec roboflow-inference python3 -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name())
print('Architectures:', torch.cuda.get_arch_list())
"

# Check ONNX GPU + pycuda
docker exec roboflow-inference python3 -c "
import onnxruntime as ort
print('ONNX providers:', ort.get_available_providers())
import pycuda.autoinit
print('pycuda: OK')
"
```

### Environment Variables

All standard Roboflow inference env vars work. Key ones:

| Variable | Default | Purpose |
|---|---|---|
| `ROBOFLOW_API_KEY` | (required) | Your Roboflow API key |
| `PORT` | `9001` | Server port |
| `WORKFLOWS_STEP_EXECUTION_MODE` | `local` | Workflow execution mode |
| `WORKFLOWS_MAX_CONCURRENT_STEPS` | `4` | Max parallel workflow steps |
| `LMM_ENABLED` | `True` | Enable large multimodal models |
| `CORE_MODEL_SAM2_ENABLED` | `True` | Enable SAM2 segmentation |

### Build From Source

```bash
git clone https://github.com/Aitherium/Aitherium.git
cd Aitherium

docker build -t roboflow-blackwell:latest -f docker/Dockerfile.roboflow-blackwell docker/
```

Build takes ~15 minutes (downloads CUDA 12.9 toolkit + PyTorch wheels).

### Requirements

- Docker with NVIDIA Container Toolkit (`nvidia-docker`)
- NVIDIA driver >= 570 (for CUDA 12.9)
- Any NVIDIA GPU (Maxwell or newer)

### How It Works

Two-stage Dockerfile:

1. **Builder stage** (`nvidia/cuda:12.9.1-devel`): Compiles pycuda against CUDA headers, installs PyTorch cu129 wheels, installs Roboflow inference + replaces CPU onnxruntime with GPU version.
2. **Runtime stage** (`nvidia/cuda:12.9.1-runtime`): Copies compiled packages from builder. Includes nvcc/ptxas for pycuda JIT. Auto-detects GPU at startup with CPU fallback.

### Why This Exists

NVIDIA's Blackwell GPUs (RTX 5090, RTX 5080) started shipping in early 2025. The stock Roboflow inference image doesn't include sm_120 kernels because it was built against an older CUDA toolkit. This will affect every Roboflow customer who upgrades to a Blackwell GPU.

This image solves it with a single `docker pull`.

### Troubleshooting

**"no kernel image available"** — Your GPU's compute capability isn't in the image's arch list. Check with:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
docker exec roboflow-inference python3 -c "import torch; print(torch.cuda.get_arch_list())"
```

**"pycuda installation required"** — You're running the stock image, not roboflow-blackwell. Switch images.

**"Directory does not exist" on startup** — The image creates required static directories automatically. If you see this, you may be running an older build. Pull the latest.

**Server won't start** — Check `docker logs roboflow-inference`. Common cause: NVIDIA driver too old for CUDA 12.9 (need >= 570).

### License

Apache 2.0

---

## About Aitherium

Aitherium builds AI infrastructure tools. More at [aitherium.com](https://aitherium.com).
