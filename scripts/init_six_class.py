"""把官方通用预训练权重迁移成六类别 YOLO11n-OBB 初始权重。

预训练模型来源（复核用，规则要求保留名称/版本/来源）：
  yolo11n-obb.pt, Ultralytics v8.3.0 assets,
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt
  DOTAv1 预训练，AGPL-3.0，15 类；用 .load() 迁移主干，head 因类别数不同重新初始化。

    .venv/bin/python scripts/init_six_class.py
产出 weights/yolo11n-obb-6c.pt，再交给 train.py 训练。
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "cfg" / "yolo11n-obb-6c.yaml"
PRETRAINED = ROOT / "weights" / "yolo11n-obb.pt"
OUT = ROOT / "weights" / "yolo11n-obb-6c.pt"

NAMES = [
    "Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
    "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing",
]


def main():
    model = YOLO(str(CFG)).load(str(PRETRAINED))
    assert model.task == "obb"
    assert len(model.names) == 6, model.names
    model.model.names = {i: n for i, n in enumerate(NAMES)}
    model.save(str(OUT))
    n_params = sum(p.numel() for p in model.model.parameters())
    print("[done]", OUT)
    print("task=obb, nc=6, params=", n_params)
    print("names=", model.names)


if __name__ == "__main__":
    main()
