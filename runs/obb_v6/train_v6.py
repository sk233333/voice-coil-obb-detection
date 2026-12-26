#!/usr/bin/env python3
"""Step 4 trainer：labels_v3 / data_clean_v3 上的小预算对照训练 + 每轮多边形口径选模。

- 训练：官方 YOLO().train()，val=False（避免内部 conf=0.01 + ProbIoU 选模误导），
  save=True + save_period=1（每轮导出 weights/epoch{N}.pt），不依赖框架 best.pt。
- 评估：每轮 checkpoint 用 evaluate.py 固定 640/conf=0.001 多边形口径在 labels_v3/val 上打分，
  同时报出去模板 17 张后的 83 张子集分数与 4 类固定阈值召回。
- 选模：默认按去模板 83 张子集的 mAP50-95 选最佳 epoch（记录在 epoch_metrics.json）。
"""
import argparse
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("/home/wxx/my_project/bs1")
V6 = ROOT / "runs/obb_v6"
TEMPLATE17 = ["C1_2510.bmp.bmp", "C1_2616.bmp.bmp", "C1_2870.bmp.bmp", "C1_2648.bmp.bmp",
              "C1_2774.bmp.bmp", "C1_2840.bmp.bmp", "C1_3042.bmp.bmp", "C1_3052.bmp.bmp",
              "C1_2702.bmp.bmp", "C1_2814.bmp.bmp", "C1_2810.bmp.bmp", "C1_2504.bmp.bmp",
              "C1_2871.bmp.bmp", "C1_2842.bmp.bmp", "C1_2624.bmp.bmp", "C1_2788.bmp.bmp",
              "C1_2864.bmp.bmp"]


def load_eval_module():
    spec = importlib.util.spec_from_file_location("poly_eval", ROOT / "runs/obb_v4/polygon_eval/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--data-yaml", type=Path, default=ROOT / "data_clean_v3.yaml")
    ap.add_argument("--train-list", type=Path, default=None, help="可选：绝对路径图片清单 txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--lr0", type=float, default=0.00025)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu", help='训练设备，默认 "cpu"，GPU 可传 "0"')
    ap.add_argument("--train-imgsz", type=int, default=640, help="Training image size; polygon evaluation stays at 640")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers，默认 0")
    ap.add_argument("--eval-labels", type=Path, default=ROOT / "data/labels_v3/val")
    ap.add_argument("--box-gain", type=float, default=None)
    ap.add_argument("--cls-gain", type=float, default=None)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(V6 / "runtime/yolo")
    os.environ["MPLCONFIGDIR"] = str(V6 / "runtime/mpl")
    for k in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    out = a.out.resolve()
    if not a.eval_only:
        if out.exists():
            raise SystemExit(f"output dir exists: {out}")
        data_cfg = yaml.safe_load(a.data_yaml.read_text())
        if a.train_list is not None:
            # 新建临时 yaml，train 指向图片清单 txt
            tmp_yaml = out.parent / f".{out.name}_data.yaml"
            cfg = dict(data_cfg)
            p = Path(str(data_cfg.get("path", ".")))
            cfg["path"] = str(p if p.is_absolute() else (ROOT / p).resolve())
            cfg["train"] = str(a.train_list.resolve())
            tmp_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
            data_path = tmp_yaml
        else:
            data_path = a.data_yaml
        model = YOLO(str(a.start), task="obb")
        t0 = time.time()
        extra = {}
        if a.box_gain is not None:
            extra["box"] = a.box_gain
        if a.cls_gain is not None:
            extra["cls"] = a.cls_gain
        model.train(data=str(data_path), project=str(out.parent), name=out.name, exist_ok=False, **extra,
                    epochs=a.epochs, batch=a.batch, imgsz=a.train_imgsz, workers=a.workers, device=a.device,
                    deterministic=True, seed=a.seed, optimizer="AdamW", lr0=a.lr0,
                    lrf=0.1, cos_lr=True, momentum=0.937, weight_decay=0.0005,
                    warmup_epochs=0.0, nbs=32, freeze=a.freeze,
                    mosaic=0.0, close_mosaic=0, fliplr=0, flipud=0, degrees=0.0,
                    translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
                    mixup=0.0, cutmix=0.0, copy_paste=0.0,
                    hsv_h=0.002, hsv_s=0.08, hsv_v=0.12,
                    val=False, amp=False, save=True, save_period=1, plots=False, rect=False,
                    verbose=False)
        train_s = time.time() - t0
        if a.train_list is not None:
            tmp_yaml.unlink(missing_ok=True)
        (out / "train_meta.json").write_text(json.dumps({
            "start": str(a.start), "data_yaml": str(a.data_yaml), "train_list": str(a.train_list),
            "seed": a.seed, "epochs": a.epochs, "lr0": a.lr0, "freeze": a.freeze,
            "batch": a.batch, "threads": a.threads, "device": a.device, "workers": a.workers,
            "train_seconds": round(train_s, 1),
            "eval_labels": str(a.eval_labels)}, indent=2))
        del model

    # ---- 每轮多边形评估 ----
    ev = load_eval_module()
    ckpts = sorted((out / "weights").glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", "")))
    if (out / "weights/last.pt").exists():
        ckpts.append(out / "weights/last.pt")
    eval_dir = out / "eval"
    eval_dir.mkdir(exist_ok=True)
    images = sorted((ROOT / "data/images/val").glob("*.bmp"))
    template_mask = np.array([im.name in TEMPLATE17 for im in images], bool)
    weights83 = (~template_mask).astype(np.int64)
    metrics = {"epochs": {}, "template_images": int(template_mask.sum()),
               "eval_labels": str(a.eval_labels)}
    for ckpt in ckpts:
        name = ckpt.stem
        npz_path = eval_dir / f"{name}.npz"
        archive = ev.predict(ckpt, npz_path, a.eval_labels)
        scorer = ev.Scorer(archive)
        ones = np.ones(len(archive["files"]), dtype=np.int64)
        ap_all = scorer.ap(ones)
        ap_83 = scorer.ap(weights83)
        rep_all = ev.report(ap_all)
        rep_83 = ev.report(ap_83)
        # conf=0.05 固定阈值召回 TP/GT
        rec = {}
        for cls, nm in enumerate(ev.NAMES):
            sel = (archive["cls"] == cls) & (archive["score"] >= 0.05)
            tp = int(archive["hit"][sel][:, 0].sum()) if sel.any() else 0
            gt = int(archive["targets"][:, cls].sum())
            rec[nm] = f"{tp}/{gt}"
        metrics["epochs"][name] = {
            "all_mAP50": rep_all["polygon_mAP50"], "all_mAP50_95": rep_all["polygon_mAP50_95"],
            "no_template83_mAP50": rep_83["polygon_mAP50"],
            "no_template83_mAP50_95": rep_83["polygon_mAP50_95"],
            "classes_all": {k: {"AP50": v["AP50"], "AP50_95": v["AP50_95"]}
                            for k, v in rep_all["classes"].items()},
            "classes_no_template83": {k: {"AP50": v["AP50"], "AP50_95": v["AP50_95"]}
                                      for k, v in rep_83["classes"].items()},
            "recall_conf005_iou05": rec,
            "weight_sha256": str(archive["weight_sha256"]),
        }
        print(f"{name}: all={rep_all['polygon_mAP50_95']*100:.2f} "
              f"noT83={rep_83['polygon_mAP50_95']*100:.2f} "
              f"2={rep_all['classes']['Left_Pad_Stray_Copper']['AP50_95']*100:.2f} "
              f"3={rep_all['classes']['Right_Pad_Stray_Copper']['AP50_95']*100:.2f} "
              f"4={rep_all['classes']['Coil_Stray_Copper']['AP50_95']*100:.2f}", flush=True)
    best = max(metrics["epochs"].items(), key=lambda kv: kv[1]["no_template83_mAP50_95"])
    metrics["selected_by_no_template83"] = best[0]
    metrics["selected_by_all"] = max(metrics["epochs"].items(),
                                     key=lambda kv: kv[1]["all_mAP50_95"])[0]
    (out / "epoch_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("selected(noT83):", best[0], flush=True)


if __name__ == "__main__":
    main()
