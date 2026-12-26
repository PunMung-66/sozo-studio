#!/usr/bin/env bash
# ติดตั้ง OneTrainer บนเครื่องเทรน (รันซ้ำได้ ไม่ต้องใช้ sudo)
set -euo pipefail
cd "$1"
COMMIT=7f2e18254338db811899642b64f28d277aaff9cb   # รุ่นที่ทดสอบกับ Sozo Studio แล้ว
export PATH="$HOME/.local/bin:$PATH"

command -v git >/dev/null || { echo "เครื่องนี้ไม่มี git"; exit 1; }
if ! command -v uv >/dev/null; then
    echo "== ติดตั้ง uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "== โหลด OneTrainer"
[ -d OneTrainer/.git ] || git clone --filter=blob:none https://github.com/Nerogar/OneTrainer.git
git -C OneTrainer fetch -q origin "$COMMIT"
git -C OneTrainer checkout -q "$COMMIT"

# เลือกชุด CUDA ตามไดรเวอร์ แบบเดียวกับตัวติดตั้งของ OneTrainer
cuda=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA.* Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -n1 || true)
if [ -z "$cuda" ]; then
    echo "ไม่พบ GPU NVIDIA บนเครื่องนี้ (nvidia-smi)"; exit 1
elif [ "${cuda%%.*}" -ge 13 ]; then
    extra=cuda13; index=https://download.pytorch.org/whl/cu134
else
    extra=cuda12; index=https://download.pytorch.org/whl/cu126
fi
echo "== CUDA $cuda ใช้ชุด $extra"

[ -x venv/bin/python ] || uv venv -p 3.13 venv
uv pip install -p venv --index-strategy unsafe-best-match --extra-index-url "$index" -e "OneTrainer[$extra]" "peft>=0.17"
venv/bin/python -c "import torch, diffusers, peft; print('torch', torch.__version__, 'GPU:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'torch มองไม่เห็น GPU'"
echo "== เสร็จแล้ว รอบแรกที่เทรนจะโหลดโมเดล SDXL อีกหลาย GB"
