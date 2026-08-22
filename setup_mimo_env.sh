#!/usr/bin/env bash
# =====================================================================
# MIMO 專案 — 環境安裝 script (macOS / Apple Silicon M4)
# 用法: 在你的 MIMO 專案資料夾執行  bash setup_mimo_env.sh
# 說明:
#   - 與 SIMO 專案相同的核心環境 (numpy/scipy/torch/matplotlib)
#   - Apple Silicon 自動支援 MPS 加速 (M4 GPU)
#   - 建立 .venv 虛擬環境, 不污染系統 Python
# =====================================================================
set -e

echo "==> 檢查 Python..."
if ! command -v python3 &> /dev/null; then
    echo "找不到 python3。請先安裝: brew install python@3.11"
    exit 1
fi
echo "    使用 $(python3 --version)"

ARCH=$(uname -m)
if [ "$ARCH" = "arm64" ]; then
    echo "==> Apple Silicon ($ARCH) — 將支援 MPS 加速"
else
    echo "==> Intel Mac ($ARCH) — 將使用 CPU"
fi

echo "==> 建立虛擬環境 .venv ..."
python3 -m venv .venv
source .venv/bin/activate

echo "==> 升級 pip ..."
pip install --upgrade pip -q

echo "==> 安裝核心套件 ..."
pip install numpy scipy torch matplotlib -q

# MPS fallback: 某些運算 MPS 未支援時自動退回 CPU, 避免報錯
echo "==> 寫入 MPS fallback 環境變數到 .venv/bin/activate ..."
if ! grep -q "PYTORCH_ENABLE_MPS_FALLBACK" .venv/bin/activate; then
    echo 'export PYTORCH_ENABLE_MPS_FALLBACK=1' >> .venv/bin/activate
fi

echo ""
echo "==> 驗證..."
python3 - <<'PYEOF'
import torch, numpy, scipy, matplotlib
print(f"  numpy      {numpy.__version__}")
print(f"  scipy      {scipy.__version__}")
print(f"  matplotlib {matplotlib.__version__}")
print(f"  torch      {torch.__version__}")
dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  加速裝置   {dev}")
# 快速 MPS 實測: 在裝置上做一次矩陣乘 (MIMO 常用運算)
if dev != 'cpu':
    import torch as t
    a = t.randn(256, 256, device=dev)
    b = a @ a
    print(f"  {dev} 矩陣乘測試通過 (shape {tuple(b.shape)})")
PYEOF

echo ""
echo "==================================================================="
echo " 完成。每次使用前先啟用環境:"
echo "     source .venv/bin/activate"
echo ""
echo " 在 Python 裡選裝置的標準寫法:"
echo "     import torch"
echo "     dev = 'mps' if torch.backends.mps.is_available() \\"
echo "           else ('cuda' if torch.cuda.is_available() else 'cpu')"
echo "==================================================================="
