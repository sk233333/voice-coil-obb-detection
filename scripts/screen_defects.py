#!/usr/bin/env python3
"""标注分堆辅助：扫描官方图片，输出疑似缺陷清单。

两项启发式检测（均已在提亮目视样本上核对过，仅用于分堆，不替代人工标注）：
  1. coil_copper < 5：线圈环带几乎无橙铜色 -> 疑似 Coil_missing
  2. 产品底座下方检出细长近竖直铜色线段 -> 疑似 Left/Right_Pad_Stray_Copper

用法：
    python scripts/screen_defects.py                    # 扫描 train + val
    python scripts/screen_defects.py --split train
    python scripts/screen_defects.py --preview C1_685  # 生成提亮预览图到 /tmp
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
ROOT = Path(__file__).resolve().parent.parent
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")

S = 200
YY, XX = np.mgrid[0:S, 0:S]
RAD = np.sqrt(((XX - 99) / S) ** 2 + ((YY - 99) / S) ** 2)
RING = (RAD > 0.205) & (RAD < 0.245)


def coil_copper(im):
    """线圈环带的橙铜色强度；正常约 9~10，线圈缺失约 1。"""
    s = cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
    b, g, r = [s[:, :, i].astype(np.float32) for i in range(3)]
    return float(np.clip(r - (g + b) / 2, 0, None)[RING].mean())


def tail_lines(im):
    """底座下方细长近竖直铜色线段数量与最长长度。"""
    c = cv2.LUT(im[1850:2480, 250:2250], LUT)
    b, g, r = [c[:, :, j].astype(np.float32) for j in range(3)]
    mask = ((r - (g + b) / 2 > 16) & (r > 70)).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=45,
                            minLineLength=110, maxLineGap=18)
    if lines is None:
        return 0, 0.0
    n, longest = 0, 0.0
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
        if dy > 90 and dx < 0.55 * dy:
            n += 1
            longest = max(longest, (dx * dx + dy * dy) ** 0.5)
    return n, float(longest)


def scan(split):
    folder = ROOT / "data" / "images" / split
    files = sorted(p for p in folder.iterdir() if p.is_file())
    rows = []
    for i, p in enumerate(files, 1):
        im = cv2.imread(str(p))
        if im is None:
            print(f"  WARN 无法读取 {p.name}")
            continue
        cc = coil_copper(im)
        n, longest = tail_lines(im)
        hints = []
        if cc < 5:
            hints.append("Coil_missing?")
        if n > 0:
            hints.append("Pad_Stray_Copper?")
        rows.append([split, p.name, f"{cc:.2f}", n, f"{longest:.0f}",
                     "+".join(hints) if hints else "normal_candidate"])
        if i % 200 == 0:
            print(f"  {split} {i}/{len(files)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--out", default="annotation_hints.csv")
    ap.add_argument("--preview", default=None, help="生成指定图片的提亮预览到 /tmp")
    a = ap.parse_args()

    if a.preview:
        for split in ("train", "val"):
            p = ROOT / "data" / "images" / split / f"{a.preview}.bmp.bmp"
            if p.exists():
                out = f"/tmp/preview_{a.preview}.png"
                cv2.imwrite(out, cv2.LUT(cv2.imread(str(p)), LUT))
                print(f"预览已生成: {out}")
                return
        print(f"未找到 {a.preview}")
        return

    splits = ["train", "val"] if a.split == "all" else [a.split]
    rows = []
    for s in splits:
        rows += scan(s)
    out = ROOT / a.out
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "coil_copper", "tail_lines", "tail_max_len", "hint"])
        w.writerows(rows)

    print(f"\n=== 汇总 ({len(rows)} 张) -> {out} ===")
    for h in ("Coil_missing?", "Pad_Stray_Copper?", "normal_candidate"):
        sel = [r for r in rows if h in r[5]]
        print(f"  {h:22s} {len(sel):4d}")
    both = [r for r in rows if "+" in r[5]]
    print(f"  两类同时命中           {len(both):4d}")
    print("\n疑似焊盘超长铜线（线段最多 12 张）：")
    for r in sorted(rows, key=lambda x: int(x[3]), reverse=True)[:12]:
        print(f"  {r[0]:5s} {r[1]:20s} lines={int(r[3]):>3d} maxlen={r[4]:>4s}  {r[5]}")
    print("\n疑似线圈缺失（铜色最低 12 张）：")
    for r in sorted(rows, key=lambda x: float(x[2]))[:12]:
        print(f"  {r[0]:5s} {r[1]:20s} copper={r[2]:>5s}  {r[5]}")


if __name__ == "__main__":
    main()
