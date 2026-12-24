"""按官方硬性约束导出 model.onnx。

    .venv/bin/python scripts/export_onnx.py --weights runs/obb_n/weights/best.pt

约束：六类别 YOLO-OBB / 单一 float32 图像输入 / batch=1 / 640x640 /
      opset 17 / 无外部权重 / 无自定义算子 / <=300MB / 含六类别信息。
不要用 nms=True（评测端自行做旋转 NMS，且会把 conf 固化进图）、
不要用 dynamic=True、half=True 或任何量化。
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission" / "model.onnx"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/obb_n/weights/best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    a = p.parse_args()

    w = Path(a.weights)
    if not w.is_absolute():
        w = ROOT / w
    if not w.exists():
        raise SystemExit(f"[error] 权重不存在: {w}")

    model = YOLO(str(w))
    exported = model.export(
        format="onnx",
        imgsz=a.imgsz,
        batch=1,
        opset=a.opset,
        dynamic=False,
        simplify=True,
        half=False,
    )
    OUT.parent.mkdir(exist_ok=True)
    shutil.copyfile(exported, OUT)
    print("[done] 已导出:", OUT, f"({OUT.stat().st_size / 1e6:.2f} MB)")
    print("[next] .venv/bin/python scripts/verify_onnx.py")


if __name__ == "__main__":
    main()
