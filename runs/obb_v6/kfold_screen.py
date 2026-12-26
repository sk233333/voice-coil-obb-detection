#!/usr/bin/env python3
"""Step 2.2：5 折留出筛查 327 张无 2/3/4 标签训练图的潜在漏标。

每折用其余 4 折从官方预训练 6 类权重 weights/yolo11n-obb-6c.pt 重新训练小模型，
只对留出折推理（conf=0.05），挑出当前无 2/3/4 标签但模型报出 2/3/4 的候选框。
两个种子（83/84）同规则训练，取跨种子一致的候选作为「稳定」候选，供人工复核。
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("/home/wxx/my_project/bs1")
NAMES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
         "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]


def label_has(path, classes):
    for line in Path(path).read_text().splitlines():
        s = line.split()
        if s and int(float(s[0])) in classes:
            return True
    return False


def build_folds(images, folds, seed=83):
    rng = np.random.default_rng(seed)
    order = list(images)
    rng.shuffle(order)
    return {img: i % folds for i, img in enumerate(order)}, order


def prepare_dataset(ds, train_imgs, val_imgs, labels_dir):
    if ds.exists():
        shutil.rmtree(ds)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (ds / kind / split).mkdir(parents=True)
    for img in train_imgs:
        (ds / "images/train" / img).symlink_to(ROOT / "data/images/train" / img)
        (ds / "labels/train" / (Path(img).stem + ".txt")).symlink_to(labels_dir / (Path(img).stem + ".txt"))
    for img in val_imgs:
        (ds / "images/val" / img).symlink_to(ROOT / "data/images/train" / img)
        (ds / "labels/val" / (Path(img).stem + ".txt")).symlink_to(labels_dir / (Path(img).stem + ".txt"))
    cfg = {"path": str(ds), "train": "images/train", "val": "images/val",
           "names": {i: n for i, n in enumerate(NAMES)}}
    (ds / "dataset.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return ds / "dataset.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "data/labels_v3/train")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/obb_v6/kfold")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[83, 84])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--only-fold", type=int, default=-1)
    ap.add_argument("--only-seed", type=int, default=-1)
    a = ap.parse_args()

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "runs/obb_v6/runtime/yolo")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "runs/obb_v6/runtime/mpl")
    for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    labels_dir = a.labels.resolve()
    images = sorted(p.name for p in (ROOT / "data/images/train").glob("*.bmp"))
    assert len(images) == 600
    fold_of, order = build_folds(images, a.folds, seed=83)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fold_assignment.json").write_text(
        json.dumps({"seed": 83, "folds": a.folds, "fold_of": fold_of}, indent=1))
    no234 = {img for img in images if not label_has(labels_dir / (Path(img).stem + ".txt"), (2, 3, 4))}
    print(f"images={len(images)} no234={len(no234)}", flush=True)

    records = []
    for seed in a.seeds:
        if a.only_seed >= 0 and seed != a.only_seed:
            continue
        for fold in range(a.folds):
            if a.only_fold >= 0 and fold != a.only_fold:
                continue
            tag = f"s{seed}_f{fold}"
            val_imgs = [im for im in images if fold_of[im] == fold]
            train_imgs = [im for im in images if fold_of[im] != fold]
            ds = a.out / "datasets" / tag
            yaml_path = prepare_dataset(ds, train_imgs, val_imgs, labels_dir)
            out_dir = a.out / "runs"
            out_dir.mkdir(exist_ok=True)
            t0 = time.time()
            model = YOLO(str(ROOT / "weights/yolo11n-obb-6c.pt"), task="obb")
            model.train(data=str(yaml_path), project=str(out_dir), name=tag, exist_ok=True,
                        epochs=a.epochs, batch=8, imgsz=640, workers=0, device="cpu",
                        deterministic=True, seed=seed, optimizer="AdamW", lr0=0.001,
                        lrf=0.1, cos_lr=True, momentum=0.937, weight_decay=0.0005,
                        warmup_epochs=0.0, nbs=32, freeze=10,
                        mosaic=0.0, close_mosaic=0, fliplr=0, flipud=0, degrees=0.0,
                        translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
                        mixup=0.0, cutmix=0.0, copy_paste=0.0,
                        hsv_h=0.002, hsv_s=0.08, hsv_v=0.12,
                        val=False, amp=False, save=True, plots=False, rect=False, verbose=False)
            train_s = time.time() - t0
            val_no234 = [im for im in val_imgs if im in no234]
            n_pred = 0
            for img in val_no234:
                res = model.predict(str(ROOT / "data/images/train" / img), imgsz=640, batch=1,
                                    conf=a.conf, iou=0.7, max_det=300, device="cpu", half=False,
                                    rect=False, augment=False, verbose=False, save=False)[0]
                obb = res.obb
                if obb is None or len(obb) == 0:
                    continue
                polys = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
                confs = obb.conf.cpu().numpy()
                clss = obb.cls.cpu().numpy().astype(int)
                h, w = res.orig_shape
                for poly, conf, cls in zip(polys, confs, clss):
                    if cls not in (2, 3, 4):
                        continue
                    n_pred += 1
                    norm = (poly / np.array([w, h], np.float32)).round(6).tolist()
                    records.append({"seed": seed, "fold": fold, "image": img, "cls": int(cls),
                                    "conf": round(float(conf), 5),
                                    "poly": json.dumps(norm), "train_seconds": round(train_s, 1)})
            print(f"{tag} train={train_s:.0f}s val_no234={len(val_no234)} preds234={n_pred}", flush=True)
            # 释放
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    out_csv = a.out / "candidates_234.csv"
    if a.only_fold < 0 and a.only_seed < 0:
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["seed", "fold", "image", "cls", "conf", "poly", "train_seconds"])
            wr.writeheader()
            wr.writerows(records)
        print("wrote", out_csv, len(records))
    else:
        part = a.out / f"candidates_partial_s{a.only_seed}_f{a.only_fold}.csv"
        with part.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["seed", "fold", "image", "cls", "conf", "poly", "train_seconds"])
            wr.writeheader()
            wr.writerows(records)
        print("wrote", part, len(records))


if __name__ == "__main__":
    main()
