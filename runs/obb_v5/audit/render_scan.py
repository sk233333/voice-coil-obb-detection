#!/usr/bin/env python3
"""生成 2/3 类复核用的紧凑扫描页（每页 6 张，提亮全图 + 当前四点）。"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/overlays"
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")
COLORS = {0: (210, 210, 210), 1: (255, 255, 0), 2: (255, 90, 0),
          3: (255, 0, 255), 4: (0, 0, 255), 5: (0, 200, 0)}


def read_label(stem):
    p = ROOT / "data/labels_v2/train" / (stem + ".txt")
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) >= 9:
            out.append((int(t[0]), np.array([[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)], np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--per-sheet", type=int, default=6)
    a = ap.parse_args()
    names = [x.strip() for x in Path(a.list).read_text().splitlines() if x.strip()]
    S = 380
    for si in range(0, len(names), a.per_sheet):
        rows = []
        for name in names[si:si + a.per_sheet]:
            stem = name.rsplit(".", 1)[0]
            im = cv2.imread(str(ROOT / "data/images/train" / name))
            h, w = im.shape[:2]
            b = cv2.resize(cv2.LUT(im, LUT), (S, S), interpolation=cv2.INTER_AREA)
            for cid, poly in read_label(stem):
                pts = np.round(poly * [S, S]).astype(np.int32)
                cv2.polylines(b, [pts], True, COLORS[cid], 2, cv2.LINE_AA)
            row = np.full((S + 22, S * 2 + 10, 3), 245, np.uint8)
            row[22:, 0:S] = b
            # 右半：下半焊盘区域放大裁切（提亮）
            crop = cv2.LUT(im, LUT)[1250:2300, 300:2200]
            crop = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
            sx, sy = S / 1900.0, S / 1050.0
            for cid, poly in read_label(stem):
                pts = np.round((poly * [w, h] - [300, 1250]) * [sx, sy]).astype(np.int32)
                cv2.polylines(crop, [pts], True, COLORS[cid], 2, cv2.LINE_AA)
            row[22:, S + 10:S * 2 + 10] = crop
            cls = ",".join(str(c) for c, _ in read_label(stem))
            cv2.putText(row, f"{name}  boxes={cls}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(row)
        out = OUT / f"{a.tag}_{si // a.per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(out), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out, names[si:si + a.per_sheet])


if __name__ == "__main__":
    main()
