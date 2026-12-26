#!/usr/bin/env bash
# Install OneTrainer on the training server (safe to run again, no sudo needed)
set -euo pipefail
cd "$1"
COMMIT=7f2e18254338db811899642b64f28d277aaff9cb   # the version tested with Sozo Studio
export PATH="$HOME/.local/bin:$PATH"

command -v git >/dev/null || { echo "git is not installed on this server"; exit 1; }
if ! command -v uv >/dev/null; then
    echo "== Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "== Downloading OneTrainer"
[ -d OneTrainer/.git ] || git clone --filter=blob:none https://github.com/Nerogar/OneTrainer.git
git -C OneTrainer fetch -q origin "$COMMIT"
git -C OneTrainer checkout -q "$COMMIT"

# Pick the CUDA package that fits the driver, the same way OneTrainer's own installer does
cuda=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA.* Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -n1 || true)
if [ -z "$cuda" ]; then
    echo "No NVIDIA GPU found on this server (nvidia-smi)"; exit 1
elif [ "${cuda%%.*}" -ge 13 ]; then
    extra=cuda13; index=https://download.pytorch.org/whl/cu134
else
    extra=cuda12; index=https://download.pytorch.org/whl/cu126
fi
echo "== CUDA $cuda, using package set $extra"

[ -x venv/bin/python ] || uv venv -p 3.13 venv
uv pip install -p venv --index-strategy unsafe-best-match --extra-index-url "$index" -e "OneTrainer[$extra]" "peft>=0.17" "lpips>=0.1.4" "scikit-image>=0.24" "kernels>=0.12,<0.13"
venv/bin/python -c "import torch, diffusers, peft, lpips, skimage; print('torch', torch.__version__, 'GPU:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'torch cannot see the GPU'"
echo "== Done. The first training run will also download the SDXL model (several GB)."
