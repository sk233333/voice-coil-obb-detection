#!/usr/bin/env python3
"""把人工网页标注 labels_v4_human 冻结构建成 YOLO OBB 训练数据集（data_clean_v4）。

安全原则（非常重要）：
  * 默认只纳入 status == accepted（已复核）的图片，并把图片与 txt 放入独立的
    images/ 与 labels/ 目录。绝不把“有图片但 txt 为空/缺失”的未复核图放进训练目录，
    否则 ultralytics 会把它当成「0 目标背景负样本」训练，严重拉低缺陷召回。
  * 原图用软链接（节省 ~13GB 磁盘），txt 用复制（冻结快照，训练期间再改标注不影响本轮训练）。
  * 标签文件名保持 <stem>.txt（本数据集原图名为 C1_xxx.bmp.bmp，对应标签 C1_xxx.bmp.txt），
    与 ultralytics img2label_paths（/images/ -> /labels/）规则完全匹配。

用法：
  .venv/bin/python scripts/build_dataset_v4_human.py            # 只用 accepted 图
  .venv/bin/python scripts/build_dataset_v4_human.py --include-flagged  # 已画好框的待确认图也纳入
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_clean_v4")
    ap.add_argument("--include-flagged", action="store_true",
                    help="同时纳入 status==flagged 但标签非空的图（如已确认候选框的最后一张）")
    ap.add_argument("--oversample", action="store_true",
                    help="稀有类训练集过采样（1类x4、4类x4、5类x2，仅作用于 train；val 保持原样）")
    ap.add_argument("--labels-dir", default="data/labels_v4_human")
    a = ap.parse_args()

    out = (ROOT / a.out).resolve()
    src_img_root = (ROOT / "data/images").resolve()
    src_lbl_root = (ROOT / a.labels_dir).resolve()
    state = json.loads((ROOT / "review/human_labeler_state.json").read_text(encoding="utf-8"))["items"]

    # 清理旧的 images/labels 链接与 txt（不动其他目录）
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    included, skipped = [], []
    cls_counts = collections.Counter()
    split_counts = collections.Counter()
    for key in sorted(state.keys()):
        it = state[key]
        status = it["status"]
        take = status == "accepted" or (a.include_flagged and status == "flagged")
        split, fn = it["split"], it["file"]
        stem = fn.rsplit(".", 1)[0]
        lbl_src = src_lbl_root / split / (stem + ".txt")
        txt = lbl_src.read_text(encoding="utf-8").strip() if lbl_src.exists() else ""
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if not take or not lines:
            skipped.append((key, status, len(lines)))
            continue

        # 硬校验：单图无 0 混框、无 1+5 共存
        classes = [int(ln.split()[0]) for ln in lines]
        assert not (0 in classes and len(classes) > 1), f"{key} 0类混框"
        assert not (1 in classes and 5 in classes), f"{key} 1+5 混框"

        img_src = src_img_root / split / fn
        img_dst = out / "images" / split / fn
        lbl_dst = out / "labels" / split / (stem + ".txt")
        if img_dst.exists() or img_dst.is_symlink():
            img_dst.unlink()
        img_dst.symlink_to(img_src)
        shutil.copy2(lbl_src, lbl_dst)

        included.append(key)
        split_counts[split] += 1
        for c in classes:
            cls_counts[(split, c)] += 1

        # 稀有类过采样（只作用于 train）：额外建立带 __rep 后缀的图片软链接与对应 txt 副本
        rep_n = 1
        if a.oversample and split == "train":
            cs = set(classes)
            if cs & {1, 4}:
                rep_n = 4
            elif 5 in cs:
                rep_n = 2
        for r in range(1, rep_n):
            rep_stem = f"{stem}__rep{r}"
            rep_fn = f"{stem}__rep{r}.bmp"  # ultralytics 按 stem 找同名 txt
            # 注意图片扩展名保持 .bmp 即可（软链接指向 bmp 原图），标签名为 rep_stem + .txt
            img_dst_r = out / "images" / split / rep_fn
            lbl_dst_r = out / "labels" / split / (rep_stem + ".txt")
            if img_dst_r.exists() or img_dst_r.is_symlink():
                img_dst_r.unlink()
            img_dst_r.symlink_to(img_src)
            shutil.copy2(lbl_src, lbl_dst_r)
            split_counts[split] += 1
            for c in classes:
                cls_counts[(split, c)] += 1

    yaml_text = (
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    yaml_link = ROOT / (a.out + ".yaml")
    shutil.copy2(out / "data.yaml", yaml_link)

    summary = {
        "out": str(out),
        "yaml": str(yaml_link),
        "included_images": len(included),
        "skipped_count": len(skipped),
        "split_images": dict(split_counts),
        "class_boxes": {f"{sp}_cls{c}": cls_counts[(sp, c)] for sp in ("train", "val") for c in range(6)},
        "skipped_list": skipped,
    }
    (out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
