"""Fixed native-geometry OBB fine-tune with offline hard and random image sampling."""
import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
RUN = WORK / "train"
START = ROOT / "runs/obb_v2_no_dark/weights/best.pt"
DATA = ROOT / "data"
SEED = 83
CORES = sorted(set(range(8, 12)).intersection(os.sched_getaffinity(0))) or sorted(os.sched_getaffinity(0))[:4]
os.sched_setaffinity(0, CORES)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(len(CORES))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["MPLCONFIGDIR"] = str(WORK / "config/mpl")
os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config/yolo")
for key in ("MPLCONFIGDIR", "YOLO_CONFIG_DIR"):
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils import ops, torch_utils
from ultralytics.utils.metrics import batch_probiou

torch_utils.NUM_THREADS = len(CORES)
torch.set_num_threads(len(CORES))
cv2.setNumThreads(1)


def inspect_train():
    """Score original images against their accepted training labels only."""
    detector = YOLO(str(START))
    stream = detector.predict(
        source=str(DATA / "images/train"), stream=True, imgsz=640, batch=4,
        device="cpu", rect=False, conf=0.005, iou=0.7, verbose=False,
        save=False, project=str(WORK), name="train_inference", exist_ok=True,
    )
    rows = []
    for result in stream:
        name = Path(result.path).name
        label_file = DATA / "labels_v2/train" / f"{Path(name).stem}.txt"
        labels = np.loadtxt(label_file, ndmin=2, dtype=np.float32)
        classes = torch.as_tensor(labels[:, 0], dtype=torch.int64)
        height, width = result.orig_shape
        points = labels[:, 1:].reshape(-1, 4, 2) * np.array([width, height], np.float32)
        truth = torch.from_numpy(ops.xyxyxyxy2xywhr(points))
        pred = result.obb
        rank_score = 1.0
        if len(pred):
            overlap = batch_probiou(truth, pred.xywhr.cpu()).clamp(0, 1)
            same_class = classes[:, None] == pred.cls.cpu().long()[None, :]
            overlap = overlap * same_class
            # Reward localization and classification jointly; use only high-confidence
            # unmatched candidates to count false-positive difficulty.
            confidence = pred.conf.cpu()
            matches = (overlap * confidence.sqrt()[None, :]).amax(dim=1)
            spurious = confidence[overlap.amax(dim=0) < 0.3]
            worst_fp = float(spurious.max()) if len(spurious) else 0.0
            rank_score = 0.8 * (1 - float(matches.mean())) + 0.2 * worst_fp
        # Store all class-specific corner patterns at original-image precision.
        signatures = defaultdict(list)
        for c, poly in zip(classes.tolist(), points):
            signature = sorted(tuple(map(int, p)) for p in np.rint(poly))
            signatures[str(c)].append(signature)
        rows.append(dict(image=name, classes=sorted(set(classes.tolist())),
                         difficulty=rank_score, geometry=signatures))
        if len(rows) % 100 == 0:
            print(f"Scored {len(rows)} original training images", flush=True)
    assert len(rows) == len({row["image"] for row in rows}) == 600
    return rows


def select_images(rows):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in rows:
        group = next(c for c in (1, 4, 5, 2, 3, 0) if c in row["classes"])
        groups[group].append(row)
    quotas = {0: 51, 1: 6, 2: 49, 3: 58, 4: 23, 5: 25}
    selected = []
    for cls, group in sorted(groups.items()):
        n = min(quotas[cls], len(group))
        if n == len(group):
            selected.extend((r, cls, "rare") for r in group)
            continue
        hard_order = sorted(group, key=lambda r: (-r["difficulty"], r["image"]))
        random_order = rng.sample(group, k=len(group))
        selected_names = set()
        geometry_counts = Counter()
        for role, sequence, target in (("hard", hard_order, round(n * 0.4)),
                                       ("random", random_order, n)):
            for row in sequence:
                if len(selected_names) == target:
                    break
                shape = json.dumps(row["geometry"][str(cls)], sort_keys=True)
                if row["image"] in selected_names or (cls in (2, 3) and geometry_counts[shape] >= 2):
                    continue
                selected.append((row, cls, role))
                selected_names.add(row["image"])
                geometry_counts[shape] += 1
        assert len(selected_names) == n, (cls, len(selected_names), n)
    assert len(selected) == len(set(r["image"] for r, _, _ in selected))
    return sorted(selected, key=lambda item: item[0]["image"])


def run():
    assert not RUN.exists(), f"Run exists at {RUN}"
    print(f"Starting at {time.ctime()}; CPU affinity {CORES}", flush=True)
    rows = inspect_train()
    (WORK / "train_scores.json").write_text(json.dumps(rows, indent=1))
    chosen = select_images(rows)
    print("Selected", len(chosen), Counter(c for _, c, _ in chosen), Counter(f for _, _, f in chosen), flush=True)
    with (WORK / "sampling.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "group", "selection", "training_difficulty"])
        writer.writerows((row["image"], group, role, f'{row["difficulty"]:.6f}') for row, group, role in chosen)
    for kind in ["images", "labels"]:
        (WORK / "dataset" / kind).mkdir(parents=True, exist_ok=True)
        for split in ["train", "val"]:
            dest = WORK / "dataset" / kind / split
            src = DATA / ("images" if kind == "images" else "labels_v2") / split
            if split == "val":
                # Paths are local to this branch so label caches cannot be shared.
                dest.mkdir(exist_ok=True)
                for original in sorted(src.glob("*.bmp" if kind == "images" else "*.txt")):
                    (dest / original.name).symlink_to(original)
            else:
                dest.mkdir(exist_ok=True)
                for row, _, _ in chosen:
                    name = row["image"] if kind == "images" else f'{Path(row["image"]).stem}.txt'
                    assert (src / name).exists()
                    (dest / name).symlink_to(src / name)
    cfg = yaml.safe_load((ROOT / "data_clean_v2_no_dark.yaml").read_text())
    cfg.update(path=str(WORK / "dataset"), train="images/train", val="images/val")
    data_file = WORK / "dataset.yaml"
    data_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

    YOLO(str(START)).train(
        data=str(data_file), project=str(WORK), name="train", exist_ok=False,
        epochs=6, batch=8, imgsz=640, workers=0, device="cpu", deterministic=True, seed=SEED,
        optimizer="AdamW", lr0=0.00025, warmup_epochs=0.0, warmup_bias_lr=0.00025,
        lrf=0.1, cos_lr=True, momentum=0.937, weight_decay=0.0005, nbs=32, freeze=10,
        mosaic=0.0, close_mosaic=0, fliplr=0, flipud=0, degrees=0.0, translate=0.0, scale=0.0,
        shear=0.0, perspective=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        hsv_h=0.002, hsv_s=0.08, hsv_v=0.12,
        val=False, amp=False, save=True, plots=False,
    )
    assert (RUN / "weights/last.pt").is_file()
    print("FINISHED", time.ctime(), flush=True)


if __name__ == "__main__":
    run()
