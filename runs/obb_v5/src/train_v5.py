"""Parameterized v5 stage-2 trainer (E0/E1/E2, seed 83/84).

Everything (start weights, labels, image list, out dir, seed) is explicit.
The original runs/obb_v4/native/train_native.py must NOT be executed: this
script writes only under runs/obb_v5/ and prepares its own symlinked dataset.

Usage:
  python train_v5.py --labels data/labels_v2/train --list lists/e0_seed83.csv \
      --out runs/obb_v5/e0_seed83 --seed 83 --prepare-only
  python train_v5.py --labels data/labels_v2/train --list lists/e0_seed83.csv \
      --out runs/obb_v5/e0_seed83 --seed 83
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, DATA, NAMES, V4, V5, pin_cores

import yaml


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dir_sha256(directory):
    h = hashlib.sha256()
    for p in sorted(Path(directory).glob("*.txt")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def prepare(args):
    out = args.out.resolve()
    args_labels = args.labels.resolve()
    dataset = args.dataset_root.resolve() / out.name
    list_rows = list(csv.DictReader(args.list.open()))
    images = [r["image"] for r in list_rows]
    assert len(images) == len(set(images)), "duplicate images in list"
    assert len(images) == 211, f"expected 211 image positions, got {len(images)}"
    if dataset.exists():
        shutil.rmtree(dataset)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (dataset / kind / split).mkdir(parents=True, exist_ok=True)
    for image in images:
        src_img = DATA / "images/train" / image
        src_lbl = args_labels / f"{Path(image).stem}.txt"
        assert src_img.is_file() and src_lbl.is_file(), (src_img, src_lbl)
        (dataset / "images/train" / image).symlink_to(src_img)
        (dataset / "labels/train" / f"{Path(image).stem}.txt").symlink_to(src_lbl)
    for src in sorted((DATA / "images/val").glob("*.bmp")):
        (dataset / "images/val" / src.name).symlink_to(src)
    for src in sorted((DATA / "labels_v2/val").glob("*.txt")):
        (dataset / "labels/val" / src.name).symlink_to(src)
    cfg = yaml.safe_load((DATA.parent / "data_clean_v2_no_dark.yaml").read_text())
    cfg.update(path=str(dataset), train="images/train", val="images/val")
    (dataset / "dataset.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {
        "images_in_list": len(images),
        "images_actual": len(list((dataset / "images/train").iterdir())),
        "labels_actual": len(list((dataset / "labels/train").iterdir())),
        "sorted_order_matches_list": sorted(images) == images,
        "list_file": str(args.list),
        "list_sha256": sha256(args.list),
        "labels_dir": str(args_labels),
        "labels_dir_sha256": dir_sha256(args.labels),
        "dataset_dir": str(dataset),
        "dataset_yaml_sha256": sha256(dataset / "dataset.yaml"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dataset, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=Path, default=BASE)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=V5 / "datasets")
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()

    cores = pin_cores(args.threads)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(V5 / "runtime/yolo")
    os.environ["MPLCONFIGDIR"] = str(V5 / "runtime/mpl")
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from ultralytics import YOLO
    from ultralytics.engine.trainer import BaseTrainer
    import ultralytics

    torch.set_num_threads(len(cores))
    out = args.out.resolve()
    if args.prepare_only:
        prepare(args)
        print(json.dumps({"prepared": str(out / "dataset_meta.json")}, indent=2))
        return
    keep_names = {"dataset_meta.json", "dataloader_check.json"}
    kept = {}
    if out.exists():
        existing = {p.name for p in out.iterdir()}
        if existing <= keep_names:
            for name in existing:
                kept[name] = (out / name).read_bytes()
                (out / name).unlink()
            out.rmdir()
        else:
            raise SystemExit(f"output directory already exists: {out}")
    dataset, meta = prepare(args)
    # ultralytics requires a non-existing save_dir when exist_ok=False; prepare() created out
    # only to hold metadata, so remove it and restore after training.
    shutil.move(str(out / "dataset_meta.json"), str(out.parent / f".{out.name}_dataset_meta.json"))
    out.rmdir()

    step_count = {"n": 0}
    orig_step = BaseTrainer.optimizer_step
    def counted_step(self):
        step_count["n"] += 1
        return orig_step(self)
    BaseTrainer.optimizer_step = counted_step

    epoch_times = []
    def on_epoch_end(trainer):
        epoch_times.append(round(time.time(), 3))

    model = YOLO(str(args.start), task="obb")
    model.add_callback("on_train_epoch_end", on_epoch_end)
    t0 = time.time()
    model.train(
        data=str(dataset / "dataset.yaml"), project=str(out.parent), name=out.name,
        exist_ok=False, epochs=args.epochs, batch=8, imgsz=640, workers=0, device="cpu",
        deterministic=True, seed=args.seed,
        optimizer="AdamW", lr0=0.00025, warmup_epochs=0.0, warmup_bias_lr=0.00025,
        lrf=0.1, cos_lr=True, momentum=0.937, weight_decay=0.0005, nbs=32, freeze=10,
        mosaic=0.0, close_mosaic=0, fliplr=0, flipud=0, degrees=0.0, translate=0.0,
        scale=0.0, shear=0.0, perspective=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        hsv_h=0.002, hsv_s=0.08, hsv_v=0.12,
        val=False, amp=False, save=True, plots=False, rect=False,
    )
    t1 = time.time()
    trainer = model.trainer if hasattr(model, "trainer") else None
    shutil.move(str(out.parent / f".{out.name}_dataset_meta.json"), str(out / "dataset_meta.json"))
    for name, data in kept.items():
        (out / name).write_bytes(data)
    last = out / "weights/last.pt"
    assert last.is_file(), last
    frozen = out / "weights/frozen_last.pt"
    shutil.copyfile(last, frozen)
    per_epoch = [round(epoch_times[i] - (epoch_times[i - 1] if i else t0), 3) for i in range(len(epoch_times))]
    budget = {
        "experiment": out.name, "seed": args.seed, "epochs": args.epochs,
        "samples_per_epoch": meta["images_actual"],
        "total_sample_positions": meta["images_actual"] * args.epochs,
        "batch": 8, "nbs": 32, "batches_per_epoch": (meta["images_actual"] + 7) // 8,
        "total_batches": ((meta["images_actual"] + 7) // 8) * args.epochs,
        "optimizer_updates_counted": step_count["n"],
        "optimizer_updates_formula": "floor((total_batches - 1 - 3) / 4) + 1 with accumulate=4",
        "epoch_wall_seconds": per_epoch,
        "train_seconds": round(t1 - t0, 3),
        "device": "cpu", "threads": len(cores), "cores": cores,
        "amp": False, "val": False, "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "start": str(args.start), "start_sha256": sha256(args.start),
        "last_pt_sha256": sha256(last), "frozen_last_sha256": sha256(frozen),
        "labels_sha256": meta["labels_dir_sha256"],
        "list_sha256": meta["list_sha256"],
        "dataset_yaml_sha256": meta["dataset_yaml_sha256"],
    }
    (out / "train_budget.json").write_text(json.dumps(budget, indent=2) + "\n")
    print(json.dumps(budget, indent=2))


if __name__ == "__main__":
    main()
