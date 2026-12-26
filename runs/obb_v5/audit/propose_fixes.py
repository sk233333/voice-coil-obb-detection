#!/usr/bin/env python3
"""阶段一：对审计样本中的 2/3/4 类框，用像素/几何分割提出修订建议（非模型预测）。

只写建议到 runs/obb_v5/audit/proposals.json 与 label_audit_proposals.csv，
不修改 data/labels_v2/；是否采纳由人工叠图复核后决定。
"""
import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/audit"
sys.path.insert(0, str(ROOT / "scripts"))
import reannotate_v2 as rv  # noqa: E402

MARGIN_23 = 25
MARGIN_4 = 22


def read_label(stem):
    p = ROOT / "data/labels_v2/train" / (stem + ".txt")
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) >= 9:
            out.append((int(t[0]), np.array([[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)], np.float32)))
    return out


def to_norm(pts, w, h):
    return [[round(float(min(max(x / w, 0.0), 1.0)), 6), round(float(min(max(y / h, 0.0), 1.0)), 6)]
            for x, y in pts]


def poly_iou(a, b):
    ha = cv2.convexHull(np.asarray(a, np.float32)).reshape(-1, 2)
    hb = cv2.convexHull(np.asarray(b, np.float32)).reshape(-1, 2)
    inter = cv2.intersectConvexConvex(ha, hb)[0]
    return float(inter / max(rv.poly_area(ha) + rv.poly_area(hb) - inter, 1e-6))


def propose(cid, old_pts, im, pads, strong, weak, w, h):
    """基于铜色像素与焊盘凸包提出新框，返回 (new_pts, info)。"""
    cu = strong | weak
    oldm = np.zeros((h, w), np.uint8)
    cv2.fillPoly(oldm, [old_pts.astype(np.int32)], 1)
    padmask = np.zeros((h, w), np.uint8)
    for side in ("L", "R"):
        cv2.fillConvexPoly(padmask, pads[side].astype(np.int32), 1)
    pad_dil = cv2.dilate(padmask, np.ones((21, 21), np.uint8))
    both_pads = np.vstack([pads["L"], pads["R"]]).astype(np.float32)
    padcov_old = rv.points_in_box(old_pts, both_pads)
    (ocx, ocy), (orw, orh), oang = rv.rect_dims(old_pts)

    if cid == 4:
        # 只取旧框内、焊盘（含外扩）之外的铜色像素；找细长连通域作为线芯
        P = (cu & (oldm > 0) & (pad_dil == 0))
        lc, meta = rv.line_cluster(P.astype(np.uint8), old_pts, pad_dil, w, h)
        sp = None
        if lc is not None:
            (scx, scy), (srw, srh), sang = rv.rect_dims(lc)
            a = np.deg2rad(sang)
            u = np.array([np.cos(a), np.sin(a)])
            v = np.array([-u[1], u[0]])
            half = float(min(max(srh * 0.5 + 35, 45), 95))
            ys, xs = np.nonzero(P)
            rel = np.stack([xs, ys], 1).astype(np.float64) - np.array([scx, scy])
            sel = np.abs(rel @ v) <= half
            if int(sel.sum()) >= 40:
                sp = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
        if sp is None or len(sp) < 40:
            ys, xs = np.nonzero(P)
            sp = np.stack([xs, ys], 1).astype(np.float32) if len(xs) >= 40 else None
        if sp is None:
            return old_pts.copy(), {"proposed": False, "reason": "no_copper_pixels", "padcov_old": round(padcov_old, 3)}
        # 若线芯明显短于旧框，说明分割不可信，保留旧框待人工确认
        (tcx, tcy), (trw, trh), _ = rv.rect_dims(sp)
        if trw < 0.45 * orw:
            return old_pts.copy(), {"proposed": False, "reason": "short_line_core", "padcov_old": round(padcov_old, 3),
                                    "line_ratio": round(trw / max(orw, 1), 3)}
        box, dims = rv.box_from_pts(sp, MARGIN_4, w, h)
        padcov_new = rv.points_in_box(box, both_pads)
        return box, {"proposed": True, "padcov_old": round(padcov_old, 3), "padcov_new": round(padcov_new, 3),
                     "line_len": round(trw), "old_len": round(orw), "line_width": round(trh),
                     "old_width": round(orh), "new_len": round(dims[0]), "new_w": round(dims[1])}
    else:
        side = "L" if cid == 2 else "R"
        pad = pads[side].astype(np.float32)
        padcov = rv.points_in_box(old_pts, pad)
        # 铜色线像素：旧框内、扣焊盘（不膨胀，避免切掉线头）
        P = (cu & (oldm > 0) & (padmask == 0))
        lc, meta = rv.line_cluster(P.astype(np.uint8), old_pts, padmask, w, h)
        line_pts = old_pts
        line_mode = "old"
        if lc is not None:
            (scx, scy), (srw, srh), sang = rv.rect_dims(lc)
            a = np.deg2rad(sang)
            u = np.array([np.cos(a), np.sin(a)])
            v = np.array([-u[1], u[0]])
            half = float(min(max(srh * 0.5 + 50, 75), 140))
            ys, xs = np.nonzero(P)
            rel = np.stack([xs, ys], 1).astype(np.float64) - np.array([scx, scy])
            sel = np.abs(rel @ v) <= half
            if int(sel.sum()) >= 60 and srw >= 0.55 * orw:
                line_pts = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
                line_mode = "pixels"
        allp = np.vstack([line_pts, pad])
        box, dims = rv.box_from_pts(allp, MARGIN_23, w, h)
        padcov_new = rv.points_in_box(box, pad)
        return box, {"proposed": True, "padcov_old": round(padcov, 3), "padcov_new": round(padcov_new, 3),
                     "line_mode": line_mode, "new_len": round(dims[0]), "new_w": round(dims[1]),
                     "old_len": round(orw), "old_w": round(orh)}


def main():
    names = []
    for k in (4, 2, 3):
        names += [x.strip() for x in (OUT / f"audit_names_cls{k}.txt").read_text().splitlines() if x.strip()]
    names = sorted(set(names))
    rows = []
    for idx, name in enumerate(names):
        stem = name.rsplit(".", 1)[0]
        im = cv2.imread(str(ROOT / "data/images/train" / name))
        h, w = im.shape[:2]
        _, strong, weak, pads = rv.build_maps(im)
        for bi, (cid, poly) in enumerate(read_label(stem)):
            if cid not in (2, 3, 4):
                continue
            old_pts = rv.poly_pts(poly, w, h)
            new_pts, info = propose(cid, old_pts, im, pads, strong, weak, w, h)
            iou = poly_iou(old_pts, new_pts)
            rows.append({
                "file": name, "cls": cid, "box_idx": bi,
                "old_poly": json.dumps(to_norm(old_pts, w, h)),
                "new_poly": json.dumps(to_norm(new_pts, w, h)),
                "iou_old_new": round(iou, 4),
                **info,
            })
        del im, strong, weak, pads
        if idx % 10 == 0:
            gc.collect()
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with open(OUT / "label_audit_proposals.csv", "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=fields)
        wtr.writeheader()
        wtr.writerows(rows)
    print("audited boxes:", len(rows))
    for cid in (2, 3, 4):
        sub = [r for r in rows if r["cls"] == cid]
        changed = [r for r in sub if r["iou_old_new"] < 0.90]
        print(f"cls{cid}: boxes={len(sub)}, proposal_iou<0.90={len(changed)}")
        for r in changed[:25]:
            print("  ", r["file"], "iou=", r["iou_old_new"],
                  "padcov", r.get("padcov_old"), "->", r.get("padcov_new"),
                  "reason=", r.get("reason", ""), "line_ratio=", r.get("line_ratio", ""))


if __name__ == "__main__":
    main()
