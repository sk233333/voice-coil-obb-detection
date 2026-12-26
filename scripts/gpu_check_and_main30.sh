#!/usr/bin/env bash
# 在【宿主机终端】（不是 WorkBuddy 沙箱）运行：
#   bash /home/wxx/my_project/bs1/scripts/gpu_check_and_main30.sh
# 默认只做 GPU 环境自检 + 5 秒推理冒烟测试。
# 若加 --train 参数，则额外用 GPU 跑 main30（30 轮 + 自动逐轮多边形评估）。
set -euo pipefail
cd /home/wxx/my_project/bs1

if [ ! -e /dev/nvidiactl ]; then
    echo "[INFO] 未发现 /dev/nvidiactl，尝试用 nvidia-modprobe 加载设备节点（可能需要 sudo 密码）..."
    sudo nvidia-modprobe -u -c=0 || true
fi

echo "=== 1. nvidia-smi ==="
nvidia-smi

echo "=== 2. PyTorch CUDA 自检 ==="
.venv/bin/python - <<'PY'
import torch, torchvision
print("torch:", torch.__version__, "cuda build:", torch.version.cuda, "torchvision:", torchvision.__version__)
assert torch.cuda.is_available(), "CUDA 不可用！请检查当前终端是否为宿主机且驱动正常。"
print("GPU count:", torch.cuda.device_count(), "name:", torch.cuda.get_device_name(0))
x = torch.randn(8, 3, 640, 640, device="cuda", requires_grad=True)
y = (x * 2).sum()
y.backward()
print("CUDA tensor op OK, result:", y.item(), "VRAM MB:", round(torch.cuda.max_memory_allocated()/1024**2, 1))
PY

if [ "${1:-}" = "--train" ]; then
    echo "=== 3. 启动 GPU 版 main30（输出到 runs/obb_v8_probes/main30_gpu） ==="
    export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    exec .venv/bin/python -u runs/obb_v6/train_v6.py \
        --start runs/obb_v8_probes/exp0/weights/epoch7.pt \
        --data-yaml runs/obb_v8_probes/data/data.yaml \
        --out runs/obb_v8_probes/main30_gpu \
        --seed 83 --epochs 30 --threads 6 --device 0 --workers 4 \
        --lr0 0.0002 --freeze 10 --batch 8 \
        --eval-labels runs/obb_v8_probes/data/labels/val
fi
