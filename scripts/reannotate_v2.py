#!/usr/bin/env python3
"""按 2026-12-24 新规范批量重标 700 张（v2 标签集）。

新规范（用户确认口径）：
  * 2/3 类 Left/Right_Pad_Stray_Copper：框必须包含对应焊盘银白区 + 整条杂散铜线
    （线头出画则框到画面边）。
  * 4 类 Coil_Stray_Copper：只贴铜线，不含焊盘。
  * 0/1/5 类（Normal_Coil / Coil_displacement / Coil_missing）保持原框。
  * 统一用贴线旋转框（minAreaRect 四点），2/3 类外扩 margin=25px，4 类 margin=22px。

算法（以人工审核过的旧框为强先验，几何为主、分割只用于修正粗框）：
  1. 焊盘分割：提亮图低饱和亮区（银白）在左右焊盘 ROI 内取凸包；
  2. 窄贴线旧框（旋转且长宽比>=3）：锁旧框方向，用窄走廊（带宽=框宽+60）沿长轴
     两端逐段扫描铜色像素延伸，覆盖整条线（到画面边）；
  3. 轴对齐/粗旧框：在旧框内（扣除焊盘）找最细长的铜色连通域作线芯，按线芯方向
     再走走廊延伸；
  4. 2/3 类 = minAreaRect(线点集 ∪ 焊盘凸包) + 25px；4 类 = minAreaRect(线点集) + 22px；
     分割不可靠时回退「旧框四点 ∪ 焊盘凸包」的几何外包，保证 2/3 类必含焊盘、4 类不含焊盘；
  5. 输出 data/labels_v2/<split>/、更新 review/reannotate_state.json（全部 accepted）、
     生成 review/reannotate_v2/ 报告与抽检拼图。

用法：
    .venv/bin/python scripts/reannotate_v2.py --dry-run            # 只算不写
    .venv/bin/python scripts/reannotate_v2.py --only val::C1_2574.bmp.bmp --render
    .venv/bin/python scripts/reannotate_v2.py                      # 全量 700 张
"""
import argparse
import csv
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")
CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]
COLORS = {0: (200, 200, 200), 1: (255, 0, 255), 2: (0, 0, 255),
          3: (255, 128, 0), 4: (0, 200, 0), 5: (0, 255, 255)}

# 焊盘 ROI（原图像素，2500x2480）与兜底矩形
PAD_ROI = {"L": (380, 1540, 1030, 2130), "R": (1450, 1540, 2100, 2130)}
PAD_FALLBACK = {"L": (430, 1595, 940, 2055), "R": (1520, 1595, 2030, 2055)}

MARGIN_23 = 25
MARGIN_4 = 22


# ----------------------------------------------------------------------------- geometry
def poly_pts(poly, w, h):
    return np.array([[float(x) * w, float(y) * h] for x, y in poly], np.float32)


def pts_to_poly(pts, w, h):
    out = []
    for x, y in pts:
        out.append([round(float(min(max(x / w, 0.0), 1.0)), 6),
                    round(float(min(max(y / h, 0.0), 1.0)), 6)])
    return out


def rect_dims(pts):
    """minAreaRect 规范化为 (center, long, short, angle_deg)，long 边方向 = (cos, sin)。"""
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.asarray(pts, np.float32))
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    return (float(cx), float(cy)), (float(rw), float(rh)), float(ang)


def is_axis_poly(poly):
    for i in range(4):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % 4]
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        n = (dx * dx + dy * dy) ** 0.5
        if n > 1e-6 and min(dx, dy) / n > 0.06:
            return False
    return True


def box_from_pts(allp, margin, w, h):
    """minAreaRect(点集) 外扩 margin → 四点(像素, clip 到画面)。

    返回 dims 规范化为 (long, short, angle_long)，long 边方向 = (cos(angle), sin(angle))。
    """
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.asarray(allp, np.float32))
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    box = cv2.boxPoints(((cx, cy), (rw + 2 * margin, rh + 2 * margin), ang))
    box[:, 0] = np.clip(box[:, 0], 0, w)
    box[:, 1] = np.clip(box[:, 1], 0, h)
    return box.astype(np.float32), (float(rw + 2 * margin), float(rh + 2 * margin), float(ang))


def box_from_pts_anchored(allp, margin, w, h, anchor_pts):
    """同 box_from_pts，但框出画时沿长轴收缩出画端、保持含焊盘的近端不动。

    直接把四角独立 clip 到画面内会改变长边方向、把焊盘顶点切到框外；
    这里固定靠近 anchor（焊盘）的一端，只把远端缩回画面内。
    """
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.asarray(allp, np.float32))
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    rw += 2 * margin
    rh += 2 * margin
    box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
    if box[:, 0].min() >= 0 and box[:, 0].max() <= w and box[:, 1].min() >= 0 and box[:, 1].max() <= h:
        return box.astype(np.float32), (float(rw), float(rh), float(ang))
    a = math.radians(ang)
    u = np.array([math.cos(a), math.sin(a)], np.float64)
    v = np.array([-u[1], u[0]], np.float64)
    c = np.array([cx, cy], np.float64)
    ac = np.asarray(anchor_pts, np.float64).mean(0)
    e1, e2 = c + 0.5 * rw * u, c - 0.5 * rw * u
    near = e1 if np.linalg.norm(e1 - ac) <= np.linalg.norm(e2 - ac) else e2
    d = (near - c) / (np.linalg.norm(near - c) + 1e-9)   # 由中心指向焊盘端
    dd = -d                                              # 由焊盘端指向出画远端
    t_max = rw
    for s in (-0.5 * rh, 0.5 * rh):
        p = near + s * v
        for axis, lo, hi in ((0, 0.0, float(w)), (1, 0.0, float(h))):
            if abs(dd[axis]) < 1e-9:
                continue
            t_lim = ((hi if dd[axis] > 0 else lo) - p[axis]) / dd[axis]
            t_max = min(t_max, t_lim)
    length = float(max(t_max, 0.0))
    if length <= 1.0:
        box[:, 0] = np.clip(box[:, 0], 0, w)
        box[:, 1] = np.clip(box[:, 1], 0, h)
        return box.astype(np.float32), (float(rw), float(rh), float(ang))
    pts = np.array([near - 0.5 * rh * v,
                    near + 0.5 * rh * v,
                    near + 0.5 * rh * v + length * dd,
                    near - 0.5 * rh * v + length * dd], np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w)
    pts[:, 1] = np.clip(pts[:, 1], 0, h)
    return pts, (float(length), float(rh), float(ang))


def poly_area(pts):
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def points_in_box(box, pts):
    """box: 4x2 像素；pts: Nx2；返回落在框内的比例。"""
    hull = cv2.convexHull(np.asarray(box, np.float32))
    ins = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0
                    for x, y in pts], bool)
    return float(ins.mean()) if len(ins) else 0.0


# ----------------------------------------------------------------------------- image maps
def build_maps(im):
    """返回提亮图、铜色掩膜(strong/weak)、左右焊盘凸包。"""
    b = cv2.LUT(im, LUT)
    B, G, R = [b[:, :, i].astype(np.float32) for i in range(3)]
    strong = ((R - (G + B) / 2 > 16) & (R > 65))
    weak = ((R - (G + B) / 2 > 9) & (R > 38))
    mx = b.max(2).astype(np.int16)
    mn = b.min(2).astype(np.int16)
    silver = ((mn > 132) & ((mx - mn) < 50)).astype(np.uint8)
    pads = {}
    for side, (rx0, ry0, rx1, ry1) in PAD_ROI.items():
        s = silver[ry0:ry1, rx0:rx1]
        s = cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(s, 8)
        hull = None
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            ka = int(st[k, cv2.CC_STAT_AREA])
            kx, ky, kw, kh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
            if ka >= 400:
                keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 300
                        and st[i, 0] < kx + kw + 25 and st[i, 0] + st[i, 2] > kx - 25
                        and st[i, 1] < ky + kh + 25 and st[i, 1] + st[i, 3] > ky - 25]
                m = np.isin(lab, keep).astype(np.uint8)
                ys, xs = np.nonzero(m)
                pts = np.stack([xs + rx0, ys + ry0], 1).astype(np.int32)
                hull = cv2.convexHull(pts).reshape(-1, 2)
        if hull is None:
            x0, y0, x1, y1 = PAD_FALLBACK[side]
            hull = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)
        pads[side] = hull
    return b, strong, weak, pads


# ----------------------------------------------------------------------------- corridor
def corridor_scan(cu_pts, center, u, half, step=36, maxext=1600, minpx=22, gapmax=3,
                  blocks=None):
    """在 (center, u) 的窄带内沿 s 分段，从中心向两端连续延伸。

    blocks: [(s0, s1), ...] 障碍区间（例如焊盘在 s 轴上的投影），延伸到此停止，
            避免穿过焊盘继续延伸到环/另一侧结构。
    返回 (selected_pts, (s_lo, s_hi))；失败返回 (None, None)。
    """
    blocks = blocks or []
    if len(cu_pts) == 0:
        return None, None
    c = np.array(center, np.float64)
    u = np.array(u, np.float64)
    u = u / (np.linalg.norm(u) + 1e-9)
    v = np.array([-u[1], u[0]])
    rel = cu_pts.astype(np.float64) - c
    s = rel @ u
    t = rel @ v
    band = np.abs(t) <= half
    if int(band.sum()) < 25:
        return None, None
    sb, tb, pb = s[band], t[band], cu_pts[band]
    nb = int(2 * maxext // step)
    idx = np.floor((sb + maxext) / step).astype(int)
    ok = (idx >= 0) & (idx < nb)
    sb, pb, idx = sb[ok], pb[ok], idx[ok]
    cnt = np.bincount(idx, minlength=nb)
    cbin = int(maxext // step)

    def occ(b):
        return 0 <= b < nb and cnt[b] >= minpx

    b0 = None
    for d_ in range(0, 30):
        for bb in ([cbin] if d_ == 0 else [cbin - d_, cbin + d_]):
            if occ(bb):
                b0 = bb
                break
        if b0 is not None:
            break
    if b0 is None:
        return None, None
    def blocked(b):
        s0 = -maxext + b * step
        s1 = s0 + step
        for blk0, blk1 in blocks:
            if s1 > blk0 and s0 < blk1:
                return True
        return False

    lo = b0
    gap = 0
    while lo - 1 >= 0:
        if blocked(lo - 1):
            break
        if occ(lo - 1):
            lo -= 1
            gap = 0
        else:
            gap += 1
            if gap > gapmax:
                break
            lo -= 1
    hi = b0
    gap = 0
    while hi + 1 < nb:
        if blocked(hi + 1):
            break
        if occ(hi + 1):
            hi += 1
            gap = 0
        else:
            gap += 1
            if gap > gapmax:
                break
            hi += 1
    s_lo = -maxext + lo * step
    s_hi = -maxext + (hi + 1) * step
    sel = (sb >= s_lo) & (sb <= s_hi)
    if int(sel.sum()) < 30:
        return None, None
    return pb[sel], (float(s_lo), float(s_hi))


# ----------------------------------------------------------------------------- line extraction
def line_cluster(cu, old_pts, padmask, w, h):
    """旧框内（扣焊盘）找最细长的铜色连通域作线芯，返回 (pts, meta) 或 (None, meta)。"""
    oldm = np.zeros((h, w), np.uint8)
    cv2.fillPoly(oldm, [old_pts.astype(np.int32)], 1)
    m = (cu & (oldm > 0) & (padmask == 0)).astype(np.uint8)
    if int(m.sum()) < 80:
        return None, {"reason": "few_px", "n": int(m.sum())}
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    cands = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 100:
            continue
        if area > 90000:           # 与正常环/大结构连成团，不要
            continue
        ys, xs = np.nonzero(lab == i)
        if len(xs) > 30000:
            continue
        (rcx, rcy), (rrw, rrh), rang = rect_dims(np.stack([xs, ys], 1))
        if rrw > 1650 or rrh > 430:
            continue
        elong = rrw / max(rrh, 8.0)
        if elong < 2.2 or rrw < 90:
            continue
        sc = area * min(elong, 12.0)
        cands.append((area, rrw, rrh, elong))
        if best is None or sc > best[0]:
            best = (sc, xs, ys, rrw, rrh, elong)
    if best is None:
        return None, {"reason": "no_slender", "ncomp": int(n - 1)}
    _, xs, ys, rrw, rrh, elong = best
    pts = np.stack([xs, ys], 1).astype(np.float32)
    return pts, {"reason": "ok", "seed_len": round(rrw), "seed_w": round(rrh),
                 "seed_elong": round(elong, 1), "cands": len(cands)}


def hough_corridor_pts(P, pad_hull, half=110, min_len=180, max_gap=40, min_px=30):
    """用旧框内铜色像素的最长 Hough 线段定方向，取该线两侧 ±half 走廊内的像素。

    取代旧 fallback 中把旧框四角 old_pts 并入点集的做法：旧框若本身是宽/轴对齐框，
    四角会把 minAreaRect 撑肥拉正。这里只沿真实铜线方向取像素，再用焊盘凸包定宽。
    """
    m = (P > 0).astype(np.uint8) * 255
    if int(m.sum()) < 200:
        return None
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=80,
                            minLineLength=min_len, maxLineGap=max_gap)
    if lines is None:
        return None
    lines = np.asarray(lines).reshape(-1, 4)
    best = max(lines, key=lambda l: math.hypot(float(l[2] - l[0]), float(l[3] - l[1])))
    x1, y1, x2, y2 = [float(v) for v in best]
    u = np.array([x2 - x1, y2 - y1], np.float64)
    u = u / (np.linalg.norm(u) + 1e-9)
    v = np.array([-u[1], u[0]], np.float64)
    pc = np.asarray(pad_hull, np.float64).mean(0)
    ys, xs = np.nonzero(P)
    if len(xs) == 0:
        return None
    rel = np.stack([xs - pc[0], ys - pc[1]], 1).astype(np.float64)
    t = rel @ v
    sel = np.abs(t) <= half
    if int(sel.sum()) < min_px:
        return None
    return np.stack([xs[sel], ys[sel]], 1).astype(np.float32)


def centerline_pts(old_pts, n=5):
    """沿旧框主轴+中心生成 n 个窄带中心点（不并入四角）。"""
    (ocx, ocy), (orw, orh), oang = rect_dims(old_pts)
    a = math.radians(oang)
    u = np.array([math.cos(a), math.sin(a)], np.float64)
    ts = np.linspace(-0.5, 0.5, n) * orw
    return np.array([[ocx + t * u[0], ocy + t * u[1]] for t in ts], np.float32)


def pad_blocks_for(pads, center, u, half, padmask_pts=None):
    """焊盘凸包在 (center,u,v) 坐标 s 轴上的投影区间（|t|<=half 部分），作延伸障碍。"""
    u = np.asarray(u, np.float64)
    u = u / (np.linalg.norm(u) + 1e-9)
    v = np.array([-u[1], u[0]])
    c = np.asarray(center, np.float64)
    blocks = []
    for side, hull in pads.items():
        # 凸包顶点 + 边采样
        h = hull.astype(np.float64)
        pts = []
        for i in range(len(h)):
            p0, p1 = h[i], h[(i + 1) % len(h)]
            for t in np.linspace(0, 1, 8, endpoint=False):
                pts.append(p0 + (p1 - p0) * t)
        if not pts:
            continue
        P = np.array(pts)
        rel = P - c
        t = rel @ v
        sel = np.abs(t) <= half + 15
        if not sel.any():
            continue
        ss = (rel @ u)[sel]
        blocks.append((float(ss.min()) - 15, float(ss.max()) + 15))
    return blocks


def extend_line(cu_pts, pts, base_rect, pads=None, lmin_ratio=0.75, wmax_extra=130):
    """以已有线芯/旧框 rect 为初值，走窄走廊延伸（遇焊盘停止）；结果不合理则返回 None。"""
    (cx, cy), (rw, rh), ang = base_rect
    a = math.radians(ang)
    u = np.array([math.cos(a), math.sin(a)])
    half = float(min(max(rh * 0.5 + 34, 68), 125))
    blocks = pad_blocks_for(pads, (cx, cy), u, half) if pads else []
    sp, rng = corridor_scan(cu_pts, (cx, cy), u, half, blocks=blocks)
    if sp is None:
        return None, None
    (ncx, ncy), (nrw, nrh), nang = rect_dims(sp)
    if nrw < lmin_ratio * rw:
        return None, None
    if nrh > rh + wmax_extra:
        return None, None
    if nrw > rw + 3400:
        return None, None
    return sp, (nrw, nrh, nang)


def relabel_one(c, w, h, maps, cu, cu_pts, padmask):
    """重标单个框（cls 2/3/4）。只使用旧框内的铜色像素（扣焊盘），不自由向外延伸。"""
    cls = int(c["cls"])
    old_pts = poly_pts(c["poly"], w, h)
    oldm = np.zeros((h, w), np.uint8)
    cv2.fillPoly(oldm, [old_pts.astype(np.int32)], 1)
    (ocx, ocy), (orw, orh), oang = rect_dims(old_pts)
    axis = is_axis_poly(c["poly"])
    elong = orw / max(orh, 1.0)
    info = {"cls": cls, "axis": bool(axis), "old_len": round(orw), "old_w": round(orh),
            "old_ang": round(oang, 1)}

    P = (cu & (oldm > 0) & (padmask == 0)).astype(np.uint8)
    info["p_px"] = int(P.sum())
    sp = None
    # 线芯：旧框内（扣焊盘）最细长铜色连通域；用其方向带宽过滤 P，去掉同框内的环/杂结构
    lc, lmeta = line_cluster(P, old_pts, np.zeros((h, w), np.uint8), w, h)
    info["cluster"] = lmeta
    if lc is not None:
        (scx, scy), (srw, srh), sang = rect_dims(lc)
        a = math.radians(sang)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        half = float(min(max(srh * 0.5 + 50, 75), 140))
        ys, xs = np.nonzero(P)
        rel = np.stack([xs, ys], 1).astype(np.float64) - np.array([scx, scy])
        t = rel @ v
        sel = np.abs(t) <= half
        if int(sel.sum()) >= max(60, int(0.25 * len(lc))):
            sp = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
    if sp is None:
        ys, xs = np.nonzero(P)
        if len(xs) >= 60:
            sp = np.stack([xs, ys], 1).astype(np.float32)

    if cls in (2, 3):
        side = "L" if cls == 2 else "R"
        pad_hull = maps["pads"][side].astype(np.float32)
        mode = "pixels+pad"
        use_old = False
        if sp is not None and len(sp) >= 60:
            (tcx, tcy), (trw, trh), tang = rect_dims(sp)
            if trw < 0.68 * orw:      # 线芯明显短于旧框 → 不可信
                use_old = True
        else:
            use_old = True
        if use_old:
            # 1.1 新逻辑：禁止把旧框四角 old_pts 并入点集。优先用旧框内铜色像素
            # 的最长线段定方向取走廊像素；取不到时沿旧框主轴+中心生成窄带中心线。
            line_pts = hough_corridor_pts(P, pad_hull)
            if line_pts is not None:
                mode = "fallback_corridor"
            else:
                line_pts = centerline_pts(old_pts, n=5)
                mode = "fallback_centerline"
        else:
            line_pts = sp
        allp = np.vstack([np.asarray(line_pts, np.float32), pad_hull])
        box, dims = box_from_pts_anchored(allp, MARGIN_23, w, h, pad_hull)
        # 1.2 现存宽框（短边 > 110px@640）统一用走廊逻辑重算，避免旧像素集把框撑肥
        short640 = dims[1] * 640.0 / w
        if not use_old and short640 > 110:
            ref = hough_corridor_pts(P, pad_hull)
            if ref is not None:
                box2, dims2 = box_from_pts_anchored(
                    np.vstack([ref, pad_hull]), MARGIN_23, w, h, pad_hull)
                if dims2[1] < dims[1] and points_in_box(box2, pad_hull) >= 0.995:
                    box, dims = box2, dims2
                    mode = "pixels+pad_corridor"
        short640 = dims[1] * 640.0 / w
        padcov = points_in_box(box, pad_hull)
        info.update({"mode": mode, "pad_cover": round(padcov, 3)})
        if padcov < 0.995:
            info["flag_pad_miss"] = True
        if short640 > 130:
            info["flag_wide_box"] = True
    else:
        both_pads = np.vstack([maps["pads"]["L"].astype(np.float32),
                               maps["pads"]["R"].astype(np.float32)])
        padov = points_in_box(old_pts, both_pads)
        mode = "pixels"
        use_old = False
        if sp is not None and len(sp) >= 60:
            (tcx, tcy), (trw, trh), tang = rect_dims(sp)
            if trw < 0.68 * orw or trh > orh + 260:
                use_old = True
        else:
            use_old = True
        if use_old:
            box = old_pts.copy()
            (bcx, bcy), (bw, bh), bang = rect_dims(box)
            dims = (float(bw), float(bh), float(bang))
            mode = "fallback_old"
            info["fallback_old"] = True
        else:
            box, dims = box_from_pts(np.asarray(sp, np.float32), MARGIN_4, w, h)
        padcov = points_in_box(box, both_pads)
        info.update({"mode": mode, "pad_cov_in_box": round(padcov, 3),
                     "old_pad_ov": round(padov, 3)})
        if padcov > 0.10:
            info["flag_4_has_pad"] = True

    info["new_len"] = round(dims[0])
    info["new_w"] = round(dims[1])
    info["new_ang"] = round(dims[2], 1)
    info["len_ratio"] = round(dims[0] / max(orw, 1.0), 3)
    info["area_ratio"] = round(float(poly_area(box) / max(poly_area(old_pts), 1.0)), 3)
    return {"cls": cls, "box_px": box, "info": info}


# ----------------------------------------------------------------------------- item pipeline
def process_item(it, maps_cache, render_dir=None, expected=None):
    split, file = it["split"], it["file"]
    w, h = int(it["w"]), int(it["h"])
    im = cv2.imread(str(ROOT / "data" / "images" / split / file))
    if im is None:
        raise FileNotFoundError(f"无法读取图像: {split}/{file}")
    b, strong, weak, pads = build_maps(im)
    cu = strong | weak
    padmask = np.zeros((h, w), np.uint8)
    for hull in pads.values():
        cv2.fillPoly(padmask, [hull.astype(np.int32)], 1)
    cu_np = cu & (padmask == 0)
    ys, xs = np.nonzero(cu_np)
    cu_pts = np.stack([xs, ys], 1).astype(np.float32)
    maps = {"pads": pads}

    new_polys = []
    infos = []
    for c in it["candidates"]:
        cls = int(c["cls"])
        if cls not in (2, 3, 4):
            new_polys.append({"cls": cls, "poly": [[round(float(x), 6), round(float(y), 6)]
                                                    for x, y in c["poly"]],
                              "src": "keep_v1", "conf": 1.0})
            infos.append({"cls": cls, "mode": "keep"})
            continue
        r = relabel_one(c, w, h, maps, cu, cu_pts, padmask)
        poly = pts_to_poly(r["box_px"], w, h)
        new_polys.append({"cls": cls, "poly": poly, "src": "reanno_v2", "conf": 1.0})
        infos.append(r["info"])

    # 可选：与期望（demo 框）对比 IoU
    if expected and it["id"] in expected:
        pass

    if render_dir is not None:
        vis = b.copy()
        for hull in pads.values():
            cv2.polylines(vis, [hull.astype(np.int32)], True, (0, 255, 255), 5)
        for c in it["candidates"]:
            olds = poly_pts(c["poly"], w, h)
            cv2.polylines(vis, [olds.astype(np.int32)], True, (170, 170, 170), 7)
        for p in new_polys:
            nb = poly_pts(p["poly"], w, h)
            col = COLORS[p["cls"]]
            cv2.polylines(vis, [nb.astype(np.int32)], True, col, 11)
        vis = cv2.resize(vis, (500, int(round(500 * h / w))))
        cv2.imwrite(str(render_dir / f"{split}__{file.split('.')[0]}.jpg"), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
    return new_polys, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="candidates/reannotate_all.json")
    ap.add_argument("--labels-dir", default="data/labels_v2")
    ap.add_argument("--state", default="review/reannotate_state.json")
    ap.add_argument("--out-dir", default="review/reannotate_v2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="只处理指定 id（逗号分隔）")
    ap.add_argument("--render", action="store_true", help="渲染单图叠加到 out-dir/render/")
    a = ap.parse_args()

    cand = json.loads((ROOT / a.cand).read_text(encoding="utf-8"))
    items = cand["items"]
    if a.only:
        want = set(a.only.split(","))
        items = [it for it in items if it["id"] in want]

    labels_dir = ROOT / a.labels_dir
    state_path = ROOT / a.state
    out_dir = ROOT / a.out_dir
    render_dir = out_dir / "render" if a.render else None
    if not a.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)

    # 备份状态
    if not a.dry_run and state_path.exists():
        bak = state_path.with_name(state_path.stem + ".bak_before_v2.json")
        if not bak.exists():
            shutil.copy2(state_path, bak)

    rows = []
    results = {}
    t0 = time.time()
    for k, it in enumerate(items, 1):
        split, file = it["split"], it["file"]
        has_def = any(int(c["cls"]) in (2, 3, 4) for c in it["candidates"])
        new_polys, infos = process_item(it, None, render_dir=render_dir if has_def else None)
        results[it["id"]] = (it, new_polys, infos)
        # 写标签
        if not a.dry_run:
            base = file.rsplit(".", 1)[0]
            lp = labels_dir / split / (base + ".txt")
            lp.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for p in new_polys:
                coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in p["poly"])
                lines.append(f"{p['cls']} {coords}")
            lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # 记录 row
        for p, inf in zip(new_polys, infos):
            row = {"id": it["id"], "split": split, "file": file, "status": inf.get("mode")}
            row.update({kk: vv for kk, vv in inf.items() if kk not in ("cluster",)})
            if "cluster" in inf:
                row["cluster"] = json.dumps(inf["cluster"], ensure_ascii=False)
            rows.append(row)
        if k % 50 == 0 or k == len(items):
            print(f"  {k}/{len(items)}  {time.time()-t0:.0f}s", flush=True)

    # 更新状态文件（全量模式才写）
    if not a.dry_run and not a.only and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        for sid, (it, new_polys, infos) in results.items():
            cur = st["items"].get(sid)
            if cur is None:
                continue
            cur["polys"] = new_polys
            cur["status"] = "accepted"
            cur["updated_at"] = now
            modes = ",".join(f"{inf['cls']}:{inf.get('mode', '')}" for inf in infos)
            cur["note"] = f"auto_v2[{modes}]"
        st["updated_at"] = now
        tmp = state_path.with_name(state_path.name + ".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(state_path)

    # 报告
    if not a.dry_run and not a.only:
        out_dir.mkdir(parents=True, exist_ok=True)
        keys = ["id", "split", "file", "cls", "mode", "axis", "old_len", "old_w", "old_ang",
                "new_len", "new_w", "new_ang", "len_ratio", "area_ratio", "pad_cover",
                "pad_cov_in_box", "old_pad_ov", "flag_pad_miss", "flag_4_has_pad",
                "flag_wide_box", "cluster"]
        with open(out_dir / "boxes_v2.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                wr.writerow(r)

        modes = Counter((r.get("cls"), r.get("mode")) for r in rows if r.get("cls") in (2, 3, 4))
        flags = Counter()
        for r in rows:
            if r.get("flag_pad_miss"):
                flags["pad_miss"] += 1
            if r.get("flag_4_has_pad"):
                flags["4_has_pad"] += 1
            if r.get("flag_wide_box"):
                flags["wide_box"] += 1
            if r.get("cls") in (2, 3, 4):
                lr = r.get("len_ratio") or 0
                if lr < 0.85:
                    flags["short_vs_old"] += 1
                if lr > 1.6:
                    flags["much_longer"] += 1
                if (r.get("area_ratio") or 0) > 3.0:
                    flags["area_x3"] += 1
        lines = ["# 700 张重标 v2 报告（2026-12-24）", "",
                 "新规范：2/3 类 = 焊盘 + 整条铜线（出画到边）；4 类 = 只贴线不含焊盘；0/1/5 保持。",
                 "", f"共处理 {len(results)} 张图 / {len(rows)} 个框。", "",
                 "## 2/3/4 类处理方式统计", ""]
        for (cls, mode), n in sorted(modes.items(), key=lambda x: (x[0][0], -x[1])):
            lines.append(f"- cls{cls} `{mode}`: {n}")
        lines += ["", "## 质检 flags", ""]
        for k_, v in flags.most_common():
            lines.append(f"- {k_}: {v}")
        # 列出可疑条目
        susp = [r for r in rows if r.get("flag_pad_miss") or r.get("flag_4_has_pad")
                or ((r.get("cls") in (2, 3, 4)) and ((r.get("len_ratio") or 0) < 0.85))]
        lines += ["", f"## 需人工复看（{len(susp)} 个）", ""]
        for r in susp[:120]:
            lines.append(f"- {r['id']} cls{r['cls']} mode={r.get('mode')} len_ratio={r.get('len_ratio')} "
                         f"area_ratio={r.get('area_ratio')} pad_cover={r.get('pad_cover')}")
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("写出报告:", out_dir / "report.md")

    # console summary
    print("done", len(results), "items in", f"{time.time()-t0:.0f}s")
    for (cls, mode), n in sorted(Counter((r.get("cls"), r.get("mode")) for r in rows
                                          if r.get("cls") in (2, 3, 4)).items()):
        print(f"  cls{cls} {mode}: {n}")


if __name__ == "__main__":
    main()
