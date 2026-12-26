#!/usr/bin/env python3
"""对有修订建议的框，生成「原框(红) vs 建议框(青)」并排叠图供人工判定。"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/overlays"
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")


def to_px(poly, w, h):
    return np.array([[x * w, y * h] for x, y in json.loads(poly)], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--cls", type=int, default=0)
    ap.add_argument("--min-change", type=float, default=0.0)
    ap.add_argument("--per-sheet", type=int, default=3)
    a = ap.parse_args()
    props = list(csv.DictReader(open(ROOT / "runs/obb_v5/audit/label_audit_proposals.csv")))
    by_file = {}
    for r in props:
        if a.cls and int(r["cls"]) != a.cls:
            continue
        if float(r["iou_old_new"]) >= 0.999 - a.min_change:
            continue
        by_file.setdefault(r["file"], []).append(r)
    names = a.names or sorted(by_file)
    panels = {}
    for name in names:
        im = cv2.imread(str(ROOT / "data/images/train" / name))
        if im is None:
            continue
        h, w = im.shape[:2]
        b = cv2.LUT(im, LUT)
        S = 460
        sc = S / w
        rs = cv2.resize(b, (S, int(round(h * sc))), interpolation=cv2.INTER_AREA)
        pair = []
        for key in ("old_poly", "new_poly"):
            panel = rs.copy()
            color = (0, 0, 255) if key == "old_poly" else (255, 255, 0)
            for r in by_file.get(name, []):
                pts = np.round(to_px(r[key], w, h) * sc).astype(np.int32)
                cv2.polylines(panel, [pts], True, color, 3, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(panel, tuple(p), 3, color, -1, cv2.LINE_AA)
                x0, y0 = pts.min(axis=0)
                cv2.putText(panel, f"C{r['cls']}", (int(x0) + 2, int(y0) + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            cv2.putText(panel, "OLD(red)" if key == "old_poly" else "PROPOSED(cyan)",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
            pair.append(panel)
        panels[name] = tuple(pair)
    names = [n for n in names if n in panels]
    W = 460 * 2 + 10
    H = panels[names[0]][0].shape[0]
    for si in range(0, len(names), a.per_sheet):
        rows = []
        for name in names[si:si + a.per_sheet]:
            p1, p2 = panels[name]
            row = np.full((H + 26, W, 3), 245, np.uint8)
            row[26:, 0:460] = p1
            row[26:, 470:930] = p2
            info = " ".join(f"C{r['cls']} IoU={r['iou_old_new']} pad={r.get('padcov_old','')}->{r.get('padcov_new','')}"
                            for r in by_file.get(name, []))
            cv2.putText(row, name + "  " + info, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(row)
        out = OUT / f"{a.tag}_{si // a.per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(out), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", out, names[si:si + a.per_sheet])


if __name__ == "__main__":
    main()
