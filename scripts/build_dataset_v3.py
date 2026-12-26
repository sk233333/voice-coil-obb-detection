#!/usr/bin/env python3
"""构建 v2 训练/验证集 data_clean_v3（把论文里可引用的训练策略落到实处）。

数据来源：
  * 图像：data/images/<split>/<file>（2500x2480 原始 BMP）
  * 标签：data/labels_v2/<split>/（reannotate_v2.py 按新规范重标后的 700 张）

落地策略（对应低光 + 小目标/细线 OBB 检测的常见有效做法）：
  1. 稀有类过采样（repeat factor）：4 类 Coil_Stray_Copper 图 x4、1 类 x4、5 类 x2；
  2. 4 类实例 zoom-in crop（小目标特写）：以 4 类细线框为中心裁窗口（1.0x/1.5x 两档，
     保留窗口内完整框，resize 1000x1000），提高细线在 640 输入中的像素占比；
  3. 训练期低光增强（离线随机暗化+降对比度副本，配合训练时 hsv_v）：对含 2/3/4 类
     缺陷的原图各生成 1 张 gamma>1、gain<1 的低照度副本；
  4. 其余保持：fliplr=flipud=0（类别左右语义约束），不翻转、不 mixup、不 cutmix，
     仅小角度旋转/平移/缩放，mosaic 0.5 + close_mosaic 30，erasing 0.1。

产出：
  data_clean_v3/{images,labels}/{train,val}/ + data_clean_v3.yaml
  data_clean_v3/stats.json
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_clean_v3"
SRC_IMG = ROOT / "data" / "images"
SRC_LBL = ROOT / "data" / "labels_v3"
CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]

RNG = np.random.default_rng(0)


def img_stem(name):
    """C1_102.bmp.bmp -> C1_102.bmp（与 data/labels_v2 命名一致）"""
    return name.rsplit(".", 1)[0]


def label_name(name):
    return img_stem(name) + ".txt"


def read_label(p):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) < 9:
            continue
        cls = int(t[0])
        pts = [[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)]
        out.append((cls, pts))
    return out


def write_label(p, items):
    lines = []
    for cls, pts in items:
        coords = " ".join(f"{min(max(x, 0.0), 1.0):.6f} {min(max(y, 0.0), 1.0):.6f}"
                          for x, y in pts)
        lines.append(f"{cls} {coords}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    stats = {"train": Counter(), "val": Counter(), "files": Counter()}
    # ---- 1) 原图 + 原标签（symlink）
    all_train = sorted(p.name for p in (SRC_IMG / "train").iterdir() if p.is_file())
    all_val = sorted(p.name for p in (SRC_IMG / "val").iterdir() if p.is_file())
    for split, files in (("train", all_train), ("val", all_val)):
        for name in files:
            lbl = SRC_LBL / split / label_name(name)
            if not lbl.exists():
                print("WARN 缺少标签，跳过:", split, name)
                continue
            link(SRC_IMG / split / name, OUT / "images" / split / name)
            link(lbl, OUT / "labels" / split / label_name(name))
            for cls, _ in read_label(lbl):
                stats[split][cls] += 1
            stats["files"][split] += 1
    print("原图完成: train", len(all_train), "val", len(all_val))

    # ---- 2) 稀有类过采样（symlink + 文本标签）
    def add_copy(split, name, new_name):
        src_img = SRC_IMG / split / name
        src_lbl = SRC_LBL / split / label_name(name)
        dst_img = OUT / "images" / split / new_name
        dst_lbl = OUT / "labels" / split / label_name(new_name)
        link(src_img, dst_img)
        dst_lbl.write_text(src_lbl.read_text(encoding="utf-8"), encoding="utf-8")

    n_os = {"4": 0, "1": 0, "5": 0}
    for name in all_train:
        lbl = SRC_LBL / "train" / label_name(name)
        if not lbl.exists():
            continue
        classes = {c for c, _ in read_label(lbl)}
        base = img_stem(name)
        if 4 in classes:
            reps = 3                   # 原图 + 3 = x4
            tag = "4"
        elif 1 in classes:
            reps = 3                   # x4
            tag = "1"
        elif 5 in classes:
            reps = 1                   # x2
            tag = "5"
        else:
            continue
        for k in range(1, reps + 1):
            new_name = f"{base}_os{k}.bmp"
            add_copy("train", name, new_name)
            n_os[tag] += 1
            for cls, _ in read_label(SRC_LBL / "train" / label_name(name)):
                stats["train"][cls] += 1
            stats["files"]["train"] += 1
    print("过采样副本:", n_os)

    # ---- 3) 4 类实例 zoom-in crop（真实新图 + 重算标签）
    zoom_records = []
    zc = 0
    for name in all_train:
        lbl = SRC_LBL / "train" / label_name(name)
        if not lbl.exists():
            continue
        items = read_label(lbl)
        c4 = [it for it in items if it[0] == 4]
        if not c4:
            continue
        im = cv2.imread(str(SRC_IMG / "train" / name))
        h, w = im.shape[:2]
        for k, (_, pts) in enumerate(c4, 1):
            px = np.array([[x * w, y * h] for x, y in pts], np.float32)
            (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(px)
            long_, short_ = max(rw, rh), min(rw, rh)
            for mult_i, mult in enumerate((1.0, 1.45)):
                win = int(np.clip(max(long_ * 1.30, short_ * 4.5, 620) * mult, 640, 1700))
                win = min(win, min(w, h))
                x0 = int(round(rcx - win / 2))
                y0 = int(round(rcy - win / 2))
                x0 = int(np.clip(x0, 0, w - win))
                y0 = int(np.clip(y0, 0, h - win))
                crop = im[y0:y0 + win, x0:x0 + win]
                out_im = cv2.resize(crop, (1000, 1000), interpolation=cv2.INTER_CUBIC)
                new_items = []
                for cls, p2 in items:
                    q = [[x * w, y * h] for x, y in p2]
                    if all(x0 - 1 <= x <= x0 + win + 1 and y0 - 1 <= y <= y0 + win + 1
                           for x, y in q):
                        new_items.append((cls, [[(x - x0) / win, (y - y0) / win] for x, y in q]))
                if not any(c == 4 for c, _ in new_items):
                    continue      # 目标框被裁坏，丢弃
                new_base = f"x4_{img_stem(name)}_{k}_{mult_i}"
                cv2.imwrite(str(OUT / "images" / "train" / (new_base + ".jpg")),
                            out_im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_label(OUT / "labels" / "train" / (new_base + ".txt"), new_items)
                zc += 1
                for cls, _ in new_items:
                    stats["train"][cls] += 1
                stats["files"]["train"] += 1
                zoom_records.append({"src": name, "target_cls": 4, "win": win,
                                     "out": new_base, "boxes": len(new_items)})
    print("4 类 zoom crop:", zc)

    # ---- 4) 低光近似副本（对含 2/3/4 类缺陷的 train 图）
    n_dark = 0
    for name in all_train:
        lbl = SRC_LBL / "train" / label_name(name)
        if not lbl.exists():
            continue
        classes = {c for c, _ in read_label(lbl)}
        if not (classes & {2, 3, 4}):
            continue
        im = cv2.imread(str(SRC_IMG / "train" / name))
        gamma = float(RNG.uniform(1.12, 1.45))
        gain = float(RNG.uniform(0.76, 0.92))
        lut = np.array([min(255, int(round(255 * gain * ((i / 255.0) ** gamma))))
                        for i in range(256)], np.uint8)
        dark = cv2.LUT(im, lut)
        new_base = f"dk_{img_stem(name)}"
        cv2.imwrite(str(OUT / "images" / "train" / (new_base + ".jpg")), dark,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        (OUT / "labels" / "train" / (new_base + ".txt")).write_text(
            lbl.read_text(encoding="utf-8"), encoding="utf-8")
        n_dark += 1
        for cls, _ in read_label(lbl):
            stats["train"][cls] += 1
        stats["files"]["train"] += 1
    print("低光副本:", n_dark)

    # ---- 5) yaml
    yaml = f"""# v3 数据集（labels_v3 整改标签 + 论文策略增强）
path: data_clean_v3
train: images/train
val: images/val

names:
  0: Normal_Coil
  1: Coil_displacement
  2: Left_Pad_Stray_Copper
  3: Right_Pad_Stray_Copper
  4: Coil_Stray_Copper
  5: Coil_missing
"""
    (ROOT / "data_clean_v3.yaml").write_text(yaml, encoding="utf-8")

    # ---- 6) stats
    n_train = stats["files"]["train"]
    n_val = stats["files"]["val"]
    out = {
        "train_files": n_train,
        "val_files": n_val,
        "train_boxes_by_cls": {CLASSES[k]: v for k, v in sorted(stats["train"].items())},
        "val_boxes_by_cls": {CLASSES[k]: v for k, v in sorted(stats["val"].items())},
        "oversample_copies": n_os,
        "zoom_crops": zc,
        "dark_copies": n_dark,
        "zoom_records": zoom_records,
    }
    (OUT / "stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 不含离线低光副本 dk_ 的训练图清单（供 C2 对照）
    all_clean = sorted(p.name for p in (OUT / "images" / "train").iterdir())
    no_dark = [n for n in all_clean if not n.startswith("dk_")]
    (OUT / "train_no_dark.txt").write_text(
        "\n".join(str(OUT / "images" / "train" / n) for n in no_dark) + "\n", encoding="utf-8")
    print("train_no_dark:", len(no_dark), "of", len(all_clean))
    print("\n==== data_clean_v3 完成 ====")
    print("train 图数:", n_train, " val 图数:", n_val)
    print("train 各类框数:", out["train_boxes_by_cls"])
    print("val   各类框数:", out["val_boxes_by_cls"])


if __name__ == "__main__":
    main()
