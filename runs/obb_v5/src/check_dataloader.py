"""Load one real training batch from each prepared list and verify image/label alignment."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, V5, pin_cores

import numpy as np
import torch
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=83)
    args = ap.parse_args()
    pin_cores(4)
    os.environ["YOLO_CONFIG_DIR"] = str(V5 / "runtime/yolo")
    os.environ["MPLCONFIGDIR"] = str(V5 / "runtime/mpl")
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset, build_dataloader

    cfg = get_cfg()
    cfg.imgsz = 640
    cfg.task = "obb"
    cfg.mode = "train"
    cfg.rect = False
    cfg.cache = False
    cfg.single_cls = False
    cfg.fraction = 1.0
    cfg.classes = None
    cfg.augment = True
    cfg.mosaic = 0.0
    cfg.close_mosaic = 0
    cfg.degrees = 0.0
    cfg.translate = 0.0
    cfg.scale = 0.0
    cfg.shear = 0.0
    cfg.perspective = 0.0
    cfg.flipud = 0
    cfg.fliplr = 0
    cfg.mixup = 0.0
    cfg.cutmix = 0.0
    cfg.copy_paste = 0.0
    cfg.hsv_h = 0.002
    cfg.hsv_s = 0.08
    cfg.hsv_v = 0.12
    cfg.seed = args.seed
    data = yaml.safe_load((args.dataset / "dataset.yaml").read_text())
    data["names"] = {int(k): v for k, v in data["names"].items()}
    ds = build_yolo_dataset(cfg, str(args.dataset / "images/train"), 8, data, mode="train",
                            rect=False, stride=32)
    list_rows = list(csv.DictReader(args.list.open()))
    list_names = [r["image"] for r in list_rows]
    ds_names = [Path(p).name for p in ds.im_files]
    assert len(ds) == 211 and ds_names == sorted(list_names), (len(ds), len(ds_names))

    # every cached label must match its source label file row-for-row (class + count)
    per_image = {}
    for i, (im_file, lab) in enumerate(zip(ds.im_files, ds.labels)):
        name = Path(im_file).name
        src = args.labels / f"{Path(name).stem}.txt"
        src_rows = [ln.split() for ln in src.read_text().splitlines() if ln.strip()]
        cls = np.asarray(lab["cls"]).reshape(-1).astype(int)
        bboxes = np.asarray(lab["bboxes"], dtype=np.float32)
        segs = lab["segments"]
        assert len(cls) == len(src_rows), (name, len(cls), len(src_rows))
        assert np.array_equal(cls, np.array([int(r[0]) for r in src_rows])), name
        # cached OBB labels: xywh (normalized, axis aligned) + 4x2 normalized polygon segments
        assert bboxes.shape == (len(cls), 4) and np.isfinite(bboxes).all(), (name, bboxes.shape)
        assert (bboxes[:, 0] >= 0).all() and (bboxes[:, 0] <= 1).all(), name
        assert (bboxes[:, 1] >= 0).all() and (bboxes[:, 1] <= 1).all(), name
        assert (bboxes[:, 2] > 0).all() and (bboxes[:, 3] > 0).all(), name
        assert len(segs) == len(cls), name
        for sg, src_row in zip(segs, src_rows):
            sg = np.asarray(sg, dtype=np.float32)
            assert sg.shape == (4, 2) and np.isfinite(sg).all(), name
            assert (sg >= -1e-4).all() and (sg <= 1 + 1e-4).all(), (name, sg.min(), sg.max())
            ref = np.array([float(v) for v in src_row[1:]], np.float32).reshape(4, 2)
            assert np.abs(sg - ref).max() < 1e-4, (name, np.abs(sg - ref).max())
        per_image[name] = sorted(cls.tolist())

    cls_images = {c: sum(1 for v in per_image.values() if c in v) for c in range(6)}
    cls_boxes = {c: sum(v.count(c) for v in per_image.values()) for c in range(6)}
    assert cls_images[4] == 23, cls_images

    # real DataLoader batch (shuffle=True as used by training, deterministic seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dl = build_dataloader(ds, batch=8, workers=0, shuffle=True, rank=-1)
    torch.manual_seed(args.seed)
    batch = next(iter(dl))
    img = batch["img"]
    assert tuple(img.shape) == (8, 3, 640, 640), img.shape
    assert torch.isfinite(img).all()
    b_idx = np.asarray(batch["batch_idx"]).astype(np.int64).reshape(-1)
    b_cls = np.asarray(batch["cls"]).astype(np.int64).reshape(-1)
    b_xywhr = np.asarray(batch["bboxes"], dtype=np.float32)
    assert b_xywhr.shape == (len(b_cls), 5), b_xywhr.shape
    assert b_idx.min() >= 0 and b_idx.max() < img.shape[0]
    assert b_cls.min() >= 0 and b_cls.max() < 6
    assert len(b_idx) == len(b_cls) == len(b_xywhr)
    assert np.isfinite(b_xywhr).all()
    # augmented OBB targets are xywhr in letterboxed 640x640 pixel coordinates
    assert (b_xywhr[:, 0] >= 0).all() and (b_xywhr[:, 0] <= 640).all()
    assert (b_xywhr[:, 1] >= 0).all() and (b_xywhr[:, 1] <= 640).all()
    assert (b_xywhr[:, 2] > 0).all() and (b_xywhr[:, 3] > 0).all()
    assert (b_xywhr[:, 4] >= -np.pi - 1e-3).all() and (b_xywhr[:, 4] <= np.pi + 1e-3).all()
    # batch images/boxes correspond to the files whose class lists match the batch labels
    im_files = [Path(p).name for p in batch["im_file"]]
    batch_report = []
    for j, name in enumerate(im_files):
        expected = per_image[name]
        got = sorted(b_cls[b_idx == j].tolist())
        assert expected == got, (name, expected, got)
        batch_report.append({"image": name, "boxes": len(got), "classes": got})
    report = {
        "dataset": str(args.dataset), "labels": str(args.labels), "list": str(args.list),
        "list_len": len(list_names), "sorted_order_matches_list": ds_names == list_names,
        "image_shape": list(img.shape), "batch_keys": sorted(batch.keys()),
        "dataset_class_image_counts": {NAMES[c]: cls_images[c] for c in range(6)},
        "dataset_class_box_counts": {NAMES[c]: cls_boxes[c] for c in range(6)},
        "class4_images_in_list": cls_images[4],
        "class4_quota_ok": cls_images[4] == 23,
        "invalid_boxes": 0, "batch_images": batch_report,
        "batch_class_counts": {NAMES[c]: int((b_cls == c).sum()) for c in range(6)},
        "batch_total_boxes": int(len(b_cls)),
        "ok": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("dataset", "list_len", "image_shape",
                                            "dataset_class_image_counts", "dataset_class_box_counts",
                                            "invalid_boxes", "batch_class_counts", "batch_total_boxes", "ok")}, indent=2))


if __name__ == "__main__":
    main()
