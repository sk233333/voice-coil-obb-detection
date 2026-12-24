#!/usr/bin/env python3
"""阶段一：生成「原图 / 640 letterbox / 当前四点标签」并排叠图，供人工复核。

用法：
  .venv/bin/python runs/obb_v5/audit/render_audit.py --names C1_102.bmp.bmp ... --tag cls4_blind --blind
  .venv/bin/python runs/obb_v5/audit/render_audit.py --names ... --tag cls4_labeled
  .venv/bin/python runs/obb_v5/audit/render_audit.py --list runs/obb_v5/audit/audit_names.txt --tag cls4_labeled
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/overlays"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]
# BGR 颜色
COLORS = {0: (210, 210, 210), 1: (255, 255, 0), 2: (255, 90, 0),
          3: (255, 0, 255), 4: (0, 0, 255), 5: (0, 200, 0)}
LUT = np.array([min(255, int(((i / 255.0) ** 0.45) * 255)) for i in range(256)]).astype("uint8")


def read_label(stem):
    p = ROOT / "data/labels_v2/train" / (stem + ".txt")
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) < 9:
            continue
        out.append((int(t[0]), np.array([[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)], np.float32)))
    return out


def brighten(bgr, gamma=0.45):
    return cv2.LUT(bgr, LUT)


def draw_boxes(canvas, boxes, scale_x, scale_y, ox=0, oy=0):
    for cid, poly in boxes:
        pts = np.round(np.array([[ox + x * scale_x, oy + y * scale_y] for x, y in poly])).astype(np.int32)
        cv2.polylines(canvas, [pts], True, COLORS[cid], 3, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, tuple(p), 3, COLORS[cid], -1, cv2.LINE_AA)
        x0, y0 = pts.min(axis=0)
        cv2.putText(canvas, f"C{cid}", (int(x0) + 2, int(y0) + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, COLORS[cid], 2, cv2.LINE_AA)
    return canvas


def letterbox(im, size=640):
    h, w = im.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = rs
    return out, (x0, y0, nw / w, nh / h)


def make_panel(name, blind=False, show_revised=False):
    stem = name.rsplit(".", 1)[0]
    im = cv2.imread(str(ROOT / "data/images/train" / name))
    assert im is not None, name
    H, W = im.shape[:2]
    boxes = [] if blind else read_label(stem)
    if show_revised:
        p = ROOT / "runs/obb_v5/labels_v5/train" / (stem + ".txt")
        if p.exists():
            boxes = []
            for ln in p.read_text(encoding="utf-8").splitlines():
                t = ln.split()
                if len(t) >= 9:
                    boxes.append((int(t[0]), np.array([[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)], np.float32)))

    # 列 1：提亮全图 + 当前四点
    FW, FH = 420, 416
    full = cv2.resize(brighten(im), (FW, FH), interpolation=cv2.INTER_AREA)
    draw_boxes(full, boxes, FW / W, FH / H)
    cv2.putText(full, "full(gamma)+label", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    # 列 2：640 letterbox（提亮）+ 当前四点
    lb, (x0, y0, sx, sy) = letterbox(brighten(im), 640)
    draw_boxes(lb, boxes, sx, sy, x0, y0)
    lb = cv2.resize(lb, (360, 360), interpolation=cv2.INTER_AREA)
    cv2.putText(lb, "640 letterbox+label", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    # 列 3：标注区域放大裁切（提亮原图，若无框则取下半焊盘 ROI）
    if boxes:
        pts = np.concatenate([b[1] for b in boxes], axis=0)
        x1, y1 = np.clip(pts.min(axis=0) * [W, H] - 120, 0, [W, H])
        x2, y2 = np.clip(pts.max(axis=0) * [W, H] + 120, 0, [W, H])
    else:
        x1, y1, x2, y2 = 250, 1250, 2250, 2300
    bw, bh = max(1, int(x2 - x1)), max(1, int(y2 - y1))
    crop = brighten(im[int(y1):int(y2), int(x1):int(x2)])
    sc = min(360 / bw, 360 / bh)
    cw, ch = max(1, int(bw * sc)), max(1, int(bh * sc))
    crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
    crop_canvas = np.full((360, 360, 3), 235, np.uint8)
    crop_canvas[(360 - ch) // 2:(360 - ch) // 2 + ch, (360 - cw) // 2:(360 - cw) // 2 + cw] = crop
    draw_boxes(crop_canvas, boxes, sc, sc, (360 - cw) // 2 - x1 * sc, (360 - ch) // 2 - y1 * sc)
    cv2.putText(crop_canvas, "zoom(label region)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    # 组装一行
    row = np.full((440, FW + 360 + 360 + 20, 3), 245, np.uint8)
    row[24:24 + FH, 0:FW] = full
    row[24:24 + 360, FW + 10:FW + 370] = lb
    row[24:24 + 360, FW + 370:FW + 730] = crop_canvas
    cv2.putText(row, f"{name}  boxes=" + ",".join(f"{c}" for c, _ in boxes),
                (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--list", type=str, default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--revised", action="store_true")
    ap.add_argument("--per-sheet", type=int, default=3)
    a = ap.parse_args()
    names = list(a.names)
    if a.list:
        names += [x.strip() for x in Path(a.list).read_text().splitlines() if x.strip()]
    assert names, "no names"
    for si in range(0, len(names), a.per_sheet):
        chunk = names[si:si + a.per_sheet]
        rows = [make_panel(n, a.blind, a.revised) for n in chunk]
        sheet = np.concatenate(rows, axis=0)
        out = OUT / f"{a.tag}_{si // a.per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out, chunk)


if __name__ == "__main__":
    main()
