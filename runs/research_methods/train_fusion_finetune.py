"""多方法融合微调脚本（宿主机 GPU 运行，纯训练侧融合、标准 YOLO11-OBB 原生导出）。

融合的三个正交方法：
  1. 物理对称训练：PadMirror 水平翻转 + 2/3 类标签互换（来自夜间 MirrorTrainer 配方）。
  2. 回归损失融合：ProbIoU + 对称 KLD 高斯散度损失（NeurIPS21, MMRotate 公式）+ YOLO26 angle_loss。
  3. 稀有类负梯度抑制：EQL v2 / Seesaw 思想的静态负样本权重衰减（默认压低 1、4 类负样本权重）。

特点：
  - 不修改 .venv 任何文件；只在子类 trainer 的 _setup_train 内替换当前进程的 criterion。
  - 模型结构、ONNX 图、输出形状 (1,11,8400) 与官方 YOLO11-OBB 完全一致，无 TTA 自定义图风险。
  - 每轮保存 checkpoint，训练结束后用官方多边形 IoU 评估协议（非 ProbIoU）重选最优轮次。

宿主机运行示例（在 /home/wxx/my_project/bs1 下）：
  .venv/bin/python runs/research_methods/train_fusion_finetune.py \
      --weights runs/obb_morning_soup/u6_r2_best.pt --epochs 8 --lr 1e-4 --device 0
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "runs/obb_v4/polygon_eval"))

from ultralytics import YOLO
from ultralytics.data.augment import RandomFlip
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.utils.torch_utils import NUM_THREADS  # noqa: F401
import numpy as np
import cv2
import torch
import evaluate as ev  # noqa: E402
from obb_loss_patch import patch_criterion  # noqa: E402
from ld_dfl_distill import LDDistillWrapper  # noqa: E402

import os
os.environ.setdefault("YOLO_OFFLINE", "true")


class PadMirror:
    """水平翻转同时将 2↔3 类互换；与夜间 MirrorTrainer 完全一致。"""

    def __init__(self, p=0.5):
        self.flip = RandomFlip(p=1.0, direction="horizontal")
        self.p = p

    def __call__(self, labels):
        if random.random() < self.p:
            labels = self.flip(labels)
            c = labels["cls"]
            labels["cls"] = np.where(c == 2, 3, np.where(c == 3, 2, c)).astype(c.dtype)
        return labels


def make_trainer_cls(loss_cfg):
    class FusionMirrorTrainer(OBBTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                ds.transforms.insert(-1, PadMirror())
            return ds

        def _setup_train(self):
            super()._setup_train()
            if loss_cfg.get("plain_loss", False):
                crit = self.model.criterion
            else:
                crit = patch_criterion(
                    self.model.criterion,
                    kld_alpha=loss_cfg["kld_alpha"],
                    angle_gain=loss_cfg["angle_gain"],
                    neg_cls_weight=loss_cfg["neg_cls_weight"],
                )
            if loss_cfg.get("teachers"):
                device = next(self.model.parameters()).device
                teachers = []
                for tp in loss_cfg["teachers"]:
                    tpath = tp if Path(tp).is_absolute() else str(ROOT / tp)
                    tmodel = YOLO(tpath, task="obb").model.to(device)
                    tmodel.eval()
                    teachers.append(tmodel)
                crit = LDDistillWrapper(crit, teachers, T=loss_cfg["kd_temp"], kd_gain=loss_cfg["kd_gain"])
                print(f"[LD-distill] attached {len(teachers)} teacher(s), T={loss_cfg['kd_temp']}, kd_gain={loss_cfg['kd_gain']}")
            self.model.criterion = crit

    return FusionMirrorTrainer


def polygon_eval_weight(weight_path: Path, work_dir: Path, labels_dir: Path, eval_device="cpu"):
    weight_path = weight_path.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_npz = work_dir / (weight_path.parent.parent.name + "_" + weight_path.stem + ".npz")
    if eval_device == "cpu":
        ev.predict(weight_path, out_npz, labels_dir)
    else:
        # Fast GPU checkpoint selection using identical official polygon IoU scoring logic
        import ultralytics
        model = YOLO(str(weight_path), task="obb")
        images = sorted((ROOT / "data/images/val").glob("*.bmp"))
        targets, gt, split_sha = ev.load_gt(images, labels_dir)
        cls_ids, scores, image_ids, matched = [], [], [], []
        for index, image in enumerate(images):
            prediction = model.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                                       max_det=300, device=eval_device, half=False, rect=False,
                                       augment=False, verbose=False, save=False)[0]
            obb = prediction.obb
            polygons = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            confidences = obb.conf.cpu().numpy()
            classes = obb.cls.cpu().numpy().astype(int)
            for cls in range(6):
                indices = np.flatnonzero(classes == cls)
                indices = indices[np.argsort(-confidences[indices], kind="stable")]
                if not len(indices):
                    continue
                matched.extend(ev.match_boxes(gt[index][cls], [cv2.convexHull(polygons[i]) for i in indices]))
                scores.extend(confidences[indices])
                cls_ids.extend([cls] * len(indices))
                image_ids.extend([index] * len(indices))
        hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
        np.savez_compressed(out_npz, targets=targets, cls=np.asarray(cls_ids, int), score=np.asarray(scores),
                            image=np.asarray(image_ids, int), hit=hit, files=np.asarray([p.name for p in images]),
                            split_sha256=split_sha, weight_sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest())
    arch = np.load(out_npz)
    sc = ev.Scorer(arch)
    ap = sc.ap(np.ones(len(arch["files"]), int))
    assert ap is not None, "Scorer.ap returned None"
    return {
        "weight": str(weight_path),
        "map50_95": float(ap.mean()),
        "map50": float(ap[:, 0].mean()),
        "class_ap": [round(float(x), 6) for x in ap.mean(1)],
        "npz": str(out_npz),
        "sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/obb_morning_soup/u6_r2_best.pt")
    ap.add_argument("--data", default="runs/obb_v8_probes/data/data.yaml")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--kld-alpha", type=float, default=0.25)
    ap.add_argument("--angle-gain", type=float, default=0.2)
    ap.add_argument("--neg-cls-weight", default="1,0.6,1,1,0.5,1")
    ap.add_argument("--scale", type=float, default=0.15)
    ap.add_argument("--translate", type=float, default=0.05)
    ap.add_argument("--name", default="fusion_ft1")
    ap.add_argument("--labels-dir", default="runs/obb_v8_probes/data/labels/val")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--eval-device", default="cpu")
    ap.add_argument("--teachers", default="", help="可选：逗号分隔的教师权重路径（支持 YOLO11s/m-OBB 教师蒸馏 n 学生，多教师软分布融合）")
    ap.add_argument("--kd-temp", type=float, default=10.0, help="LD 官方蒸馏温度（默认 10）")
    ap.add_argument("--kd-gain", type=float, default=1.0, help="KD 权重（1.0 时蒸馏项约占总回归监督的 ~5%，不喧宾夺主）")
    ap.add_argument("--plain-loss", action="store_true")
    args = ap.parse_args()

    loss_cfg = {
        "kld_alpha": args.kld_alpha,
        "angle_gain": args.angle_gain,
        "neg_cls_weight": [float(x) for x in args.neg_cls_weight.split(",")],
        "teachers": [t.strip() for t in args.teachers.split(",") if t.strip()],
        "kd_temp": args.kd_temp,
        "kd_gain": args.kd_gain,
        "plain_loss": args.plain_loss,
    }
    out_root = HERE / "runs"
    trainer_cls = make_trainer_cls(loss_cfg)
    model = YOLO(str(ROOT / args.weights) if not Path(args.weights).is_absolute() else args.weights, task="obb")
    model.train(
        trainer=trainer_cls,
        data=args.data,
        project=str(out_root), name=args.name, exist_ok=False,
        epochs=args.epochs, batch=args.batch, imgsz=640, workers=args.workers, device=args.device,
        optimizer="AdamW", lr0=args.lr, lrf=0.08, cos_lr=True, nbs=32, weight_decay=0.0005,
        warmup_epochs=0.5, freeze=0, amp=False, seed=args.seed, deterministic=True,
        mosaic=0, close_mosaic=0, mixup=0, cutmix=0, copy_paste=0,
        fliplr=0, flipud=0, degrees=0, shear=0, perspective=0,
        translate=args.translate, scale=args.scale,
        hsv_h=0.002, hsv_s=0.08, hsv_v=0.12,
        val=False, save=True, save_period=1, plots=False,
    )

    save_dir = Path(model.trainer.save_dir) / "weights"
    (out_root / args.name / "loss_cfg.json").write_text(json.dumps({
        "args": vars(args), "loss_cfg": loss_cfg
    }, indent=2))

    if not args.no_eval:
        labels_dir = ROOT / args.labels_dir
        ckpts = sorted(save_dir.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", "")))
        # include last.pt if epochs==1 has no epoch0.pt? epoch*.pt covers epoch0..epochN-1
        rows = []
        for ck in ckpts:
            r = polygon_eval_weight(ck, out_root / args.name, labels_dir, eval_device=args.eval_device)
            print(f"[polygon-eval] {ck.name}: mAP50-95={r['map50_95']*100:.4f}% per-cls={r['class_ap']}")
            rows.append(r)
        rows.sort(key=lambda r: -r["map50_95"])
        (out_root / args.name / "polygon_leaderboard.json").write_text(json.dumps(rows, indent=2))
        if rows:
            print(f"[BEST] {rows[0]['weight']}  mAP50-95={rows[0]['map50_95']*100:.4f}%")


if __name__ == "__main__":
    main()
