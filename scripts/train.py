"""YOLO11n-OBB 六类旋转框训练（v2：新规范重标数据 + 论文可引用的训练策略）。

=============================================================================
训练规则（与官方数据/提交约束绑定，勿随意改动）
  * 数据：data_clean_v2.yaml（由 scripts/build_dataset_v2.py 生成）
      - 图像：600 张 train + 100 张 val（data/labels_v2 为 2026-12-24 新规范重标）
      - 新规范：2/3 类 = 对应焊盘银白区 + 整条杂散铜线（线出画到边）；
                4 类 = 只贴铜线不含焊盘；0/1/5 类保持。
      - 增强后的 train 集：稀有类过采样（4 类 x4、1 类 x4、5 类 x2）
        + 4 类实例 zoom-in crop（1.0x/1.45x 两档）+ 缺陷图低光暗化副本。
  * 输入：imgsz=640（必须与评测端 imgsz=640 一致）；不 half / 不量化 / 不 dynamic。
  * 几何增强（硬约束）：
      - fliplr=0、flipud=0 —— 左右翻转会把 2/3 类左右焊盘对调而类别不变，
        等于造错标签；上下翻转同理（焊盘朝向/光照方向变化）。
      - degrees=12（小角度旋转，适配 2/3 类斜放焊盘/斜线）、translate=0.10、
        scale=0.25（比 v1 的 0.30 收敛，避免细铜线被缩得过细丢检）、
        shear=0、perspective=0、bgr=0。
  * 拼接/混合/擦除：
      - mosaic=0.5（v1 为 0.9：拼接图会把细线切碎/缩更小，降采样给单图更多
        原始分辨率学习机会）、close_mosaic=30（最后 30 轮关 mosaic 无损微调，
        对齐验证/评测分布）；
      - mixup=0、cutmix=0、copy_paste=0（混合/复制粘贴近乎透明细线，收益低且
        OBB 的 copy_paste 在 ultralytics 仅面向分割，不冒险）；
      - erasing 在 ultralytics 8.3.200 只对分类生效，不依赖。
  * 颜色/低光增强（对应低光照检测论文里「仅做训练期光度增强即可」的结论，
    不改网络结构）：
      - 离线：含 2/3/4 类缺陷的原图各配 1 张低照度副本（gamma 1.12~1.45、
        亮度 0.76~0.92，模拟暗光/低对比度）；
      - 在线：hsv_h=0.005（铜色色相敏感，保持很小）、hsv_s=0.15、
        hsv_v=0.35（亮度/低光扰动，v1 为 0.25）。
  * 优化（从 v1 合规提交权重迁移继续训练）：
      - 初始化：runs/obb_n/weights/best.pt（v1：mAP50 0.626 / mAP50-95 0.490）；
        --weights 可覆盖，缺失时回退 weights/yolo11n-obb-6c.pt。
      - AdamW lr0=0.0008、lrf=0.01、cos_lr、weight_decay=0.0005、warmup=3、
        batch=8（CPU 14GB 内存安全）、epochs=105、patience=30。
  * 复现：seed=0、deterministic=True；保存 best.pt/last.pt/results.csv。
  * 产出：runs/obb_v2/weights/best.pt
        -> scripts/export_onnx.py --weights runs/obb_v2/weights/best.pt
        -> submission/model.onnx（opset=17, batch=1, float32, 无 NMS）
        -> scripts/verify_onnx.py（16 项必须全 PASS）
        -> scripts/pack_submission.py -> submission/submission.zip

运行：
    .venv/bin/python scripts/train.py                 # v2（从 v1 best 继续）
    .venv/bin/python scripts/train.py --resume runs/obb_v2/weights/last.pt
v1 复现：
    .venv/bin/python scripts/train.py --data data_clean.yaml --weights weights/yolo11n-obb-6c.pt --name obb_n --epochs 150 --mosaic 0.9 --close-mosaic 15 --hsv-v 0.25 --scale 0.30 --degrees 10 --lr0 0.001 --patience 40
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_clean_v2.yaml")
    p.add_argument("--weights", default="", help="默认：runs/obb_n/weights/best.pt（v1 最佳）")
    p.add_argument("--epochs", type=int, default=105)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640, help="必须与评测端 imgsz=640 一致")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0", help="GPU 不可用时自动回退 CPU")
    p.add_argument("--name", default="obb_v2")
    p.add_argument("--resume", default="", help="指定 last.pt 续训")
    # 训练策略（论文借鉴）相关超参，命令行可覆盖
    p.add_argument("--lr0", type=float, default=0.0008)
    p.add_argument("--degrees", type=float, default=12.0)
    p.add_argument("--translate", type=float, default=0.10)
    p.add_argument("--scale", type=float, default=0.25)
    p.add_argument("--hsv-h", type=float, default=0.005)
    p.add_argument("--hsv-s", type=float, default=0.15)
    p.add_argument("--hsv-v", type=float, default=0.35)
    p.add_argument("--mosaic", type=float, default=0.5)
    p.add_argument("--close-mosaic", type=int, default=30)
    p.add_argument("--patience", type=int, default=30)
    a = p.parse_args()

    device = a.device if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warn] CUDA 不可用，使用 CPU 训练（会明显变慢）", flush=True)
    else:
        print(f"[info] CUDA 可用：{torch.cuda.get_device_name(0)}", flush=True)

    if a.resume:
        model = YOLO(str(_abs(a.resume)))
        model.train(resume=True, device=device, workers=a.workers)
    else:
        # 默认从 v1 最佳权重继续训练（迁移学习）；不存在则回退官方预训练
        if a.weights:
            wpath = _abs(a.weights)
        else:
            cand = ROOT / "runs" / "obb_n" / "weights" / "best.pt"
            wpath = cand if cand.exists() else ROOT / "weights" / "yolo11n-obb-6c.pt"
        print(f"[info] 初始化权重: {wpath}", flush=True)
        model = YOLO(str(wpath))
        model.train(
            data=str(_abs(a.data)),
            task="obb",
            epochs=a.epochs,
            imgsz=a.imgsz,
            batch=a.batch,
            device=device,
            workers=a.workers,
            cache=False,
            project=str(ROOT / "runs"),
            name=a.name,
            exist_ok=True,
            pretrained=True,
            val=True,
            plots=True,
            save=True,
            # ---- 几何增强（fliplr/flipud 必须为 0，2/3 类左右语义）----
            fliplr=0.0,
            flipud=0.0,
            degrees=a.degrees,
            translate=a.translate,
            scale=a.scale,
            shear=0.0,
            perspective=0.0,
            bgr=0.0,
            # ---- 颜色/低光增强（轻色相 + 强亮度扰动）----
            hsv_h=a.hsv_h,
            hsv_s=a.hsv_s,
            hsv_v=a.hsv_v,
            # ---- 拼接/混合（降 mosaic + 后期关 mosaic 微调）----
            mosaic=a.mosaic,
            close_mosaic=a.close_mosaic,
            mixup=0.0,
            cutmix=0.0,
            copy_paste=0.0,
            # ---- 优化器与学习率 ----
            optimizer="AdamW",
            lr0=a.lr0,
            lrf=0.01,
            cos_lr=True,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            momentum=0.937,
            nbs=64,
            # ---- 训练控制 ----
            patience=a.patience,
            seed=0,
            deterministic=True,
            amp=True,  # CPU 下自动忽略，GPU 下省显存
        )
    print("[done] 权重目录:", ROOT / "runs" / a.name / "weights", flush=True)


if __name__ == "__main__":
    main()
