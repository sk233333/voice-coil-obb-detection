"""Shared paths, constants and polygon helpers for the obb_v5 stage-2 round."""
import importlib.util
import os
from pathlib import Path

ROOT = Path("/home/wxx/my_project/bs1")
V5 = ROOT / "runs/obb_v5"
V4 = ROOT / "runs/obb_v4"
BASE = V4 / "native/train/weights/last.pt"
DATA = ROOT / "data"
NAMES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
         "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]
PRIORITY = (1, 4, 5, 2, 3, 0)
QUOTAS = {0: 51, 1: 6, 2: 49, 3: 58, 4: 23, 5: 25}
DIAG_CONF = 0.05
MATCH_IOU = 0.50

# Keep all caches inside the writable obb_v5 tree and never touch the network.
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(V5 / "runtime/yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(V5 / "runtime/mpl"))
for _key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
    Path(os.environ[_key]).mkdir(parents=True, exist_ok=True)


def pin_cores(count=8):
    """Pin to a disjoint slice of the CPU affinity mask and set math threads."""
    available = sorted(os.sched_getaffinity(0))
    slice_ = [c for c in range(8, 8 + count) if c in available] or available[:count]
    os.sched_setaffinity(0, slice_)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(len(slice_))
    return slice_


def load_v4_eval():
    spec = importlib.util.spec_from_file_location("polygon_eval_v4", V4 / "polygon_eval/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_label_file(path):
    """Return list of (class_id, 8 normalized corner floats) rows."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        rows.append((int(parts[0]), [float(v) for v in parts[1:]]))
    if not rows:
        raise ValueError(f"No labels in {path}")
    for cls, quad in rows:
        assert cls in range(6) and len(quad) == 8, (path, cls, len(quad))
    return rows


def poly_iou(a, b):
    import cv2
    import numpy as np
    area_a = cv2.contourArea(a)
    area_b = cv2.contourArea(b)
    inter = max(0.0, float(cv2.intersectConvexConvex(a, b)[0]))
    union = area_a + area_b - inter
    return float(np.clip(inter / union, 0.0, 1.0)) if union > 0 else 0.0
