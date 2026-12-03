#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Checking CUDA & system tools ==="
ls -la /usr/local/cuda/bin/nvcc 2>/dev/null || true
if [ -x /usr/local/cuda/bin/nvcc ]; then
  /usr/local/cuda/bin/nvcc --version
fi
which ncu nsys g++ cmake 2>/dev/null || true

echo "=== 2. Installing CUDA 13 toolchain into /workspace/.cu13 (for sm_120a PTX 9.x) ==="
if [ ! -x /workspace/.cu13/lib/python3*/site-packages/nvidia/cu13/bin/nvcc ] 2>/dev/null; then
  uv venv /workspace/.cu13 --python 3.12
  uv pip install --python /workspace/.cu13/bin/python \
    "nvidia-cuda-nvcc>=13,<14" \
    "nvidia-cuda-runtime>=13,<14" \
    "nvidia-cuda-cccl>=13,<14" \
    "nvidia-cuda-crt>=13,<14" \
    "nvidia-nvvm>=13,<14" \
    "huggingface_hub>=0.26" \
    "hf_transfer" \
    "hf_xet" || \
  uv pip install --python /workspace/.cu13/bin/python \
    "nvidia-cuda-nvcc>=13,<14" \
    "nvidia-cuda-runtime>=13,<14" \
    "nvidia-cuda-cccl>=13,<14" \
    "nvidia-cuda-crt>=13,<14" \
    "nvidia-nvvm>=13,<14" \
    "huggingface_hub" \
    "hf_transfer"
fi
CU13_HOME=$(dirname $(dirname $(ls /workspace/.cu13/lib/python3*/site-packages/nvidia/cu13/bin/nvcc | head -1)))
echo "CU13_HOME=$CU13_HOME"
"$CU13_HOME/bin/nvcc" --version

echo "=== 3. Installing Rust ==="
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
fi
rustc --version
cargo --version

echo "=== 4. Downloading thinkingmachines/Inkling-2-Mini (in parallel with kuroshio clone+build) ==="
mkdir -p /workspace/models /workspace/inkmk

if [ ! -d /workspace/kuroshio ]; then
  git clone --depth 1 https://github.com/habituallyidle/kuroshio /workspace/kuroshio
fi

# Start model download in background while building kuroshio
(
  export HF_HUB_ENABLE_HF_TRANSFER=1
  /workspace/.cu13/bin/python -c '
from huggingface_hub import snapshot_download
p = snapshot_download("thinkingmachines/Inkling-2-Mini", local_dir="/workspace/models/Inkling-2-Mini")
print("MODEL_READY:", p)
'
) > /workspace/download.log 2>&1 &
DL_PID=$!

echo "=== 5. Building Kuroshio baseline ==="
(
  cd /workspace/kuroshio
  CUDA_HOME="$CU13_HOME" cargo build --release
)

echo "=== 6. Waiting for model download ==="
wait $DL_PID
tail -n 20 /workspace/download.log
ls -lh /workspace/models/Inkling-2-Mini
echo "=== SETUP COMPLETE ==="
