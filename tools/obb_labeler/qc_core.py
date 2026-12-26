"""音圈 OBB 标签质检核心（预检脚本与网页标注服务共用，保证口径一致）。

防错目标（对应历史问题）：
  - 2/3 类 train 窄 / val 宽双峰错位（旧 fallback 并入旧四角导致）→ 监控短边中位差与宽框比例；
  - 官方培训视频实测口径（2026-12-25 核对原视频，非二次示意图）：
      * 2/3 类以焊盘为基点 + 向外伸出的杂散/超长铜线，不必也不应外扩包全整片焊盘
        （官方实测焊盘覆盖率 19%~92% 均可，短边 S@640 约 22~46，整图短边约 88~180px）；
      * 穿过主线圈的长铜线用独立 4 类窄框贴线（4 类实测 S@640 约 23~51），不与 2/3 框交叉重叠；
      * 0 类 normal 框约 1620~1730 × 1607~1683 px（包线圈环+两焊盘，不顶满全图宽）；
      * 5 类 missing 框覆盖整个线圈环，官方实测约 1496×1468 px（不能框整图）；
      * 各铜线框(2/3/4)尽量不交叉/重叠（官方 2+4+3 组合示例两两重叠均为 0）；与 1/5 线圈大区域框重叠属正常，不提示。
  - 1 类与 5 类互斥、0 类单独存在 → 硬规则（拦截写入正式标签文件）；
  - 四点自交/退化/非凸 → 硬规则（拒绝非法几何）；
  - 尺寸/重叠/焊盘接触/重复/拆线提示均为软提醒，可保存但提示人工确认。
"""
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]
CLASS_SHORT = ["Normal", "位移", "左焊盘", "右焊盘", "线圈铜", "缺线"]
COLORS_HEX = {0: "#d4d8dd", 1: "#e879f9", 2: "#38bdf8", 3: "#fb923c", 4: "#4ade80", 5: "#facc15"}

LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")
PAD_ROI = {"L": (380, 1540, 1030, 2130), "R": (1450, 1540, 2100, 2130)}
PAD_FALLBACK = {"L": (430, 1595, 940, 2055), "R": (1520, 1595, 2030, 2055)}

WIDE_SHORT_640 = 60.0         # 2/3 类宽框软提醒阈值（官方实测约 22~46，留裕量到 60）
LONG_PAD_23_PX = 1300.0       # 2/3 框长边软提醒阈值（原图像素；官方实测约 520~954）
PAD_TOUCH_MIN = 0.05          # 2/3 与对应焊盘接触提示下限（焊盘凸包面积覆盖率，仅提示完全脱盘）
OVERLAP_RATIO_MIN = 0.05      # 任意两框重叠占较小框面积比例软提醒阈值
BIMODAL_DIFF_MAX = 12.0       # train/val 短边中位数差上限（px@640）


# ------------------------------------------------------------------ geometry helpers
def _shoelace(pts):
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
                   for i in range(n))) / 2.0


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_cross(p1, p2, q1, q2):
    d1, d2 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    d3, d4 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    return ((d1 > 0 > d2) or (d2 > 0 > d1)) and ((d3 > 0 > d4) or (d4 > 0 > d3))


def self_intersect(pts):
    if len(pts) != 4:
        return False
    return (_seg_cross(pts[0], pts[1], pts[2], pts[3])
            or _seg_cross(pts[1], pts[2], pts[3], pts[0]))


def order_quad(pts):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    out = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return out


def is_convex_quad(pts):
    if len(pts) != 4:
        return False
    signs = []
    for i in range(4):
        c = _cross(pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4])
        if abs(c) < 1e-12:
            return False
        signs.append(c > 0)
    return all(signs) or not any(signs)


def rect_dims_px(pts_px):
    """返回 ((cx, cy), long, short, angle_deg)，angle_deg 为长边方向角（度，[0,180)）。

    直接用 cv2.boxPoints 最长边向量的 atan2 计算角度，不依赖 OpenCV angle 字段的边对应约定。
    """
    (cx, cy), _, _ = cv2.minAreaRect(np.asarray(pts_px, np.float32))
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(pts_px, np.float32))).astype(np.float64)
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    e_long = max(edges, key=lambda e: float(np.hypot(e[0], e[1])))
    long_ = float(np.hypot(e_long[0], e_long[1]))
    short_ = float(min(np.hypot(e[0], e[1]) for e in edges))
    a = math.degrees(math.atan2(float(e_long[1]), float(e_long[0]))) % 180.0
    return (float(cx), float(cy)), long_, short_, a


def rect_from_dims(cx, cy, rw, rh, ang_deg):
    a = math.radians(ang_deg)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    c = np.array([cx, cy], float)
    hl, hs = rw / 2.0, rh / 2.0
    return [c - hl * u - hs * v, c + hl * u - hs * v,
            c + hl * u + hs * v, c - hl * u + hs * v]


def box_from_pts(allp, margin, w, h):
    (cx, cy), long_, short_, a = rect_dims_px(allp)
    pts = np.array(rect_from_dims(cx, cy, long_ + 2 * margin, short_ + 2 * margin, a), np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w)
    pts[:, 1] = np.clip(pts[:, 1], 0, h)
    return pts


def box_from_pts_anchored(allp, margin, w, h, anchor_pts):
    """框出画时沿长轴收缩出画端、保持含焊盘的一端不动，避免四角独立 clip 切掉焊盘。"""
    (cx, cy), long_, short_, ang = rect_dims_px(allp)
    rw, rh = long_ + 2 * margin, short_ + 2 * margin
    box = np.array(rect_from_dims(cx, cy, rw, rh, ang), np.float32)
    if box[:, 0].min() >= 0 and box[:, 0].max() <= w and box[:, 1].min() >= 0 and box[:, 1].max() <= h:
        return box
    a = math.radians(ang)
    u = np.array([math.cos(a), math.sin(a)], np.float64)
    v = np.array([-u[1], u[0]], np.float64)
    c = np.array([cx, cy], np.float64)
    ac = np.asarray(anchor_pts, np.float64).reshape(-1, 2).mean(0)
    e1, e2 = c + 0.5 * rw * u, c - 0.5 * rw * u
    near = e1 if np.linalg.norm(e1 - ac) <= np.linalg.norm(e2 - ac) else e2
    d = (near - c) / (np.linalg.norm(near - c) + 1e-9)
    dd = -d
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
        return box
    pts = np.array([near - 0.5 * rh * v,
                    near + 0.5 * rh * v,
                    near + 0.5 * rh * v + length * dd,
                    near - 0.5 * rh * v + length * dd], np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w)
    pts[:, 1] = np.clip(pts[:, 1], 0, h)
    return pts


def hull_of(pts):
    h = cv2.convexHull(np.asarray(pts, np.float32).reshape(-1, 1, 2)).reshape(-1, 2)
    return h.astype(np.float32)


def inter_area(hull_a, hull_b):
    if len(hull_a) < 3 or len(hull_b) < 3:
        return 0.0
    try:
        area, _ = cv2.intersectConvexConvex(hull_a.astype(np.float32), hull_b.astype(np.float32))
        return float(area)
    except cv2.error:
        return 0.0


def Q_area_shoelace_px(pts_px):
    return float(abs(cv2.contourArea(np.asarray(pts_px, np.float32))))


def poly_area_px(hull):
    return float(cv2.contourArea(hull.astype(np.float32)))


def min_area_rect_quad(pts_px):
    """四点凸多边形的最小外接旋转矩形四角（直接 cv2.boxPoints，按质心极角排序）。"""
    pts = np.asarray(pts_px, np.float32).reshape(-1, 2)
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    return order_quad([[float(x), float(y)] for x, y in box])


def _rect_from_center_u(cc, u, hl, hs):
    v = np.array([-u[1], u[0]], np.float64)
    raw = [cc + sa * hl * u + sb * hs * v for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return np.array(raw, np.float64)


def rectify_quad_px(pts_px, w, h):
    """把任意四点规整为【画面内标准旋转矩形】四点。

    方法：
      1) 取最小外接旋转矩形 (中心 c, 长 L, 宽 S, 长轴角 a)；
      2) 若外接矩形的 x/y 跨度不超过画幅，直接沿 x/y 平移其包围盒进入 [0,w]x[0,h]
         （包围盒平移不改变矩形形状与方向，仅需一个标量位移，绝无浮点死循环）；
      3) 仅当某方向跨度超过画幅时，二分沿长轴收缩 L，保持短边宽度与方向不变，
         再包围盒推回画面。最终四点保证为标准矩形。
    """
    w_f, h_f = float(w), float(h)
    quad = min_area_rect_quad(pts_px)
    (cx, cy), L, S, a = rect_dims_px(np.array(quad, np.float32))
    u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))], np.float64)

    def spans(hl):
        box = _rect_from_center_u(np.array([0.0, 0.0]), u, hl, S / 2)
        return float(box[:, 0].max() - box[:, 0].min()), float(box[:, 1].max() - box[:, 1].min())

    def push_in(hl):
        cc = np.array([cx, cy], np.float64)
        box = _rect_from_center_u(cc, u, hl, S / 2)
        dx, dy = 0.0, 0.0
        if box[:, 0].min() < 0:
            dx = -box[:, 0].min()
        if box[:, 0].max() + dx > w_f:
            dx = w_f - box[:, 0].max()
        if box[:, 1].min() < 0:
            dy = -box[:, 1].min()
        if box[:, 1].max() + dy > h_f:
            dy = h_f - box[:, 1].max()
        cc2 = np.array([min(max(cc[0] + dx, 0.0), w_f), min(max(cc[1] + dy, 0.0), h_f)])
        out = _rect_from_center_u(cc2, u, hl, S / 2)
        out[:, 0] = np.clip(out[:, 0], 0.0, w_f)
        out[:, 1] = np.clip(out[:, 1], 0.0, h_f)
        return order_quad([[float(x), float(y)] for x, y in out])

    sx, sy = spans(L / 2)
    if sx <= w_f and sy <= h_f:
        return push_in(L / 2)

    lo, hi = 4.0, L / 2
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        sx, sy = spans(mid)
        if sx <= w_f and sy <= h_f:
            lo = mid
        else:
            hi = mid
    return push_in(lo)


def clean_polys(raw, w=None, h=None):
    """校验并规范化四点列表；返回清洗后的 polys，抛 ValueError（硬格式错误）。"""
    out = []
    for i, p in enumerate(raw or []):
        if not isinstance(p, dict):
            raise ValueError(f"第 {i + 1} 个框格式错误")
        try:
            cls = int(p.get("cls"))
        except (TypeError, ValueError):
            raise ValueError(f"第 {i + 1} 个框 class 非法")
        if cls not in range(6):
            raise ValueError(f"第 {i + 1} 个框 class_id={cls} 越界(0~5)")
        pts = p.get("poly")
        if not isinstance(pts, (list, tuple)) or len(pts) != 4:
            raise ValueError(f"第 {i + 1} 个框必须有 4 个点")
        poly = []
        for q in pts:
            if not isinstance(q, (list, tuple)) or len(q) < 2:
                raise ValueError(f"第 {i + 1} 个框点格式错误")
            try:
                x, y = float(q[0]), float(q[1])
            except (TypeError, ValueError):
                raise ValueError(f"第 {i + 1} 个框坐标非数字")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"第 {i + 1} 个框坐标非法")
            poly.append([min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)])
        ww, hh = float(w or 2500), float(h or 2480)
        pts_px_in = np.array([[x * ww, y * hh] for x, y in poly], np.float64)
        if abs(cv2.contourArea(pts_px_in.astype(np.float32))) < 200.0:
            raise ValueError(f"第 {i + 1} 个框面积过小（<200 px²），无法作为有效标注")
        # 统一规整为标准旋转矩形（出画沿长轴收缩/平移回界，绝不逐点 clip 成梯形）
        quad_px = rectify_quad_px(pts_px_in, ww, hh)
        poly = [[min(max(x / ww, 0.0), 1.0), min(max(y / hh, 0.0), 1.0)] for x, y in quad_px]
        area_px = _shoelace(poly) * (ww * hh)
        if area_px < 400.0:
            raise ValueError(f"第 {i + 1} 个框面积过小（<400 px²），无法作为有效标注")
        item = {
            "cls": cls,
            "poly": [[round(x, 6), round(y, 6)] for x, y in poly],
            "src": str(p.get("src", "manual"))[:40],
            "conf": float(p.get("conf", 1.0)) if isinstance(p.get("conf", 1.0), (int, float)) else 1.0,
        }
        if isinstance(p.get("id"), str):
            item["id"] = p["id"][:32]
        out.append(item)
    return out


# ------------------------------------------------------------------ image maps / pad cache
def build_maps(im):
    b = cv2.LUT(im, LUT)
    B, G, R = [b[:, :, i].astype(np.float32) for i in range(3)]
    weak = ((R - (G + B) / 2 > 9) & (R > 38))
    strong = ((R - (G + B) / 2 > 16) & (R > 65))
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
        pads[side] = hull.astype(np.float32)
    return b, weak, strong, pads


class PadCache:
    """焊盘凸包像素坐标缓存（只由图像决定，落盘复用；查找瞬时完成）。"""

    def __init__(self, cache_file, images_dir):
        self.cache_file = Path(cache_file)
        self.images_dir = Path(images_dir)
        self.data = {}
        if self.cache_file.exists():
            try:
                import json
                self.data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def get(self, split, fname):
        key = f"{split}/{fname}"
        if key not in self.data:
            im = cv2.imread(str(self.images_dir / split / fname), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(str(self.images_dir / split / fname))
            _, _, _, pads = build_maps(im)
            self.data[key] = {s: [[round(float(x), 1), round(float(y), 1)] for x, y in pads[s]]
                              for s in ("L", "R")}
        return self.data[key]

    def save(self):
        import json
        tmp = self.cache_file.with_name(self.cache_file.name + ".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.cache_file)


# ------------------------------------------------------------------ QC
def qc_polys(polys, w, h, pad_hulls, split="train", medians=None):
    """返回 (boxes_metrics, hard_errors, warnings)。

    hard_errors: 写正式标签文件前必须为空的项（1+5 共存、0 混框等）。
    warnings:    可保存但需人工确认的提示（焊盘覆盖、宽框、4 类含焊盘、重复/拆线等）。
    """
    hard, warns = [], []
    hulls = []
    metrics = []
    scale640 = 640.0 / max(w, h)
    pad_area = {s: max(poly_area_px(hull_of(pad_hulls[s])), 1.0) for s in ("L", "R")}
    pad_hull_norm = {s: hull_of(np.array(pad_hulls[s], np.float32)) for s in ("L", "R")}

    for i, b in enumerate(polys):
        pts_px = np.array([[x * w, y * h] for x, y in b["poly"]], np.float32)
        hull = hull_of(pts_px)
        area = max(poly_area_px(hull), 1.0)
        (_, _), long_px, short_px, ang = rect_dims_px(pts_px)
        coverL = inter_area(hull, pad_hull_norm["L"]) / pad_area["L"]
        coverR = inter_area(hull, pad_hull_norm["R"]) / pad_area["R"]
        cls = int(b["cls"])
        m = {
            "idx": i, "cls": cls,
            "long_px": round(long_px, 1), "short_px": round(short_px, 1),
            "short640": round(short_px * scale640, 1), "angle": round(ang, 1),
            "area_px": round(area, 0),
            "padL_cover": round(coverL, 4), "padR_cover": round(coverR, 4),
            "box_pad_overlap_ratio": round(max(inter_area(hull, pad_hull_norm["L"]),
                                               inter_area(hull, pad_hull_norm["R"])) / area, 4),
        }
        metrics.append(m)
        hulls.append(hull)

        # 非矩形兜底检查（正常 clean_polys 已保证矩形；此处防外部直接写入非矩形四点）
        fill_ratio = Q_area_shoelace_px(pts_px) / max(long_px * short_px, 1.0)
        m["rect_fill"] = round(fill_ratio, 4)
        if fill_ratio < 0.995:
            warns.append({"idx": i, "code": "NON_RECT",
                          "msg": f"#{i+1} {cls}类：四点非标准旋转矩形（矩形填充度 {fill_ratio*100:.1f}%），"
                                 f"训练时会被按最小外接矩形扩大，请重新规整为矩形"})

        if cls in (0, 1, 5):
            # 标准模板类框尺寸核对（原图像素）
            Lp, Sp = m["long_px"], m["short_px"]
            if cls == 0:
                if Lp > 2000 or Sp > 1950:
                    warns.append({"idx": i, "code": "NORMAL_SIZE",
                                  "msg": f"#{i+1} 0类：normal 框偏大（约 {Lp:.0f}×{Sp:.0f}px，旧底稿多为满宽 2500×2180）。"
                                         f"官方视频 normal 实测约 1620~1730×1607~1683px，包住线圈环与两焊盘即可、不顶左右画边；"
                                         f"满宽框与官方框 IoU 仅约 0.49~0.51，建议按官方模板收窄"})
                elif Lp < 1450 or Sp < 1400 or min(coverL, coverR) < 0.85:
                    warns.append({"idx": i, "code": "NORMAL_SIZE",
                                  "msg": f"#{i+1} 0类：normal 框偏小或焊盘未包全（约 {Lp:.0f}×{Sp:.0f}px，"
                                         f"左右焊盘覆盖 {coverL*100:.1f}%/{coverR*100:.1f}%）。官方 normal 两焊盘覆盖率均为 100%"})
            elif cls == 5:
                if Lp < 1360 or Sp < 1340:
                    warns.append({"idx": i, "code": "MISS_SIZE",
                                  "msg": f"#{i+1} 5类：missing 框偏小（约 {Lp:.0f}×{Sp:.0f}px）。"
                                         f"官方视频缺圈框实测约 1496×1468px 覆盖整个线圈所在环（1170×1130 与官方框 IoU 仅约 0.60）"})
                elif Lp > 2050 and Sp > 2050:
                    warns.append({"idx": i, "code": "MISS_SIZE",
                                  "msg": f"#{i+1} 5类：missing 框过大（约 {Lp:.0f}×{Sp:.0f}px），接近整张图；官方要求覆盖线圈环但不要整图都框"})

        if cls in (2, 3):
            side = "L" if cls == 2 else "R"
            cov = coverL if side == "L" else coverR
            side_cn = "左" if side == "L" else "右"
            # 仅提示“完全脱盘”（与对应焊盘重叠面积为 0）；框角搭到/压住焊盘一部分即算有接触，
            # 不要求焊盘面积覆盖 >=5% 或框面积重叠 >=3%（细铜线窄框贴焊盘边缘时覆盖面积本来就小）。
            inter_pad_px = inter_area(hulls[i], pad_hull_norm[side])
            if inter_pad_px <= 1.0:
                warns.append({"idx": i, "code": "PAD_FAR",
                              "msg": f"#{i+1} {cls}类：与对应{side_cn}焊盘完全不重叠（零接触）。"
                                     f"若该框是焊盘引出的杂铜请让框端搭到焊盘；若只是独立线圈杂铜请确认是否归 4 类（仅提示不阻止保存）"})
            if m["short640"] > WIDE_SHORT_640:
                warns.append({"idx": i, "code": "WIDE_BOX",
                              "msg": f"#{i+1} {cls}类：框偏宽，短边 {m['short640']:.1f}px@640 > {WIDE_SHORT_640:.0f}"
                                     f"（官方 2/3 实测短边约 22~46px@640，焊盘覆盖率 19%~92% 即可，不要求包全焊盘）；"
                                     f"请收窄贴焊盘局部/铜线，勿外扩包全焊盘或大片背景"})
            elif m["short640"] < 12:
                warns.append({"idx": i, "code": "NARROW_BOX",
                              "msg": f"#{i+1} {cls}类：短边仅 {m['short640']:.1f}px@640（官方实测约 22~46），请确认铜线完整在框内"})
            if m["long_px"] > LONG_PAD_23_PX:
                warns.append({"idx": i, "code": "LONG_PAD",
                              "msg": f"#{i+1} {cls}类：长边 {m['long_px']:.0f}px 过长（官方 2/3 实测约 520~954px）。"
                                     f"若长铜线穿过主线圈，官方做法是拆成 2/3 焊盘侧框 + 4 类贴线窄框（如 C1_18、C1_35 的 2+4 / 3+4），"
                                     f"不要用一个跨线圈巨框包住整根长铜线"})
        elif cls == 4:
            if m["short640"] > 70:
                warns.append({"idx": i, "code": "WIDE_4",
                              "msg": f"#{i+1} 4类：短边 {m['short640']:.1f}px@640 偏宽（官方 4 类贴线框实测约 23~51px@640，"
                                     f"整图短边约 90~200px），请收窄只贴铜线"})
            if m["box_pad_overlap_ratio"] > 0.12:
                warns.append({"idx": i, "code": "CLS4_PAD",
                              "msg": f"#{i+1} 4类：框与焊盘区域重叠 {m['box_pad_overlap_ratio']*100:.1f}%。"
                                     f"官方要求 4 类框尽量不进入焊盘区域；焊盘侧缺陷/向外伸线归 2/3，跨线圈段单独用 4 类窄框"})

    # 缺陷铜线框之间重叠/交叉检查（官方反复强调 2/3/4 拆框不要交叉、重叠；组合示例两两重叠为 0）
    # 注：1 类位移框与 5 类缺圈框都是框住整个线圈环的大区域框（约 1216×1214 / 1496×1468），
    #     与焊盘铜线框(2/3/4)边缘重叠不可避免；比赛按类别分别做 IoU 匹配，跨类别重叠不扣分，
    #     故 1/5 区域大框与任何框重叠均不报 OVERLAP_BOX（仍检查同类重复框 DUP_BOX）。
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            ci, cj = int(polys[i]["cls"]), int(polys[j]["cls"])
            inter_all = inter_area(hulls[i], hulls[j])
            if inter_all > 0 and not ({ci, cj} & {1, 5}):
                min_a = min(metrics[i]["area_px"], metrics[j]["area_px"])
                r_small = inter_all / max(min_a, 1.0)
                if r_small > OVERLAP_RATIO_MIN:
                    warns.append({"idx": i, "code": "OVERLAP_BOX",
                                  "msg": f"#{i+1}({ci}类) 与 #{j+1}({cj}类) 框重叠交叉（重叠占较小框 {r_small*100:.1f}%）。"
                                         f"官方要求各框尽量不交叉/重叠：可缩短其中一端、调整角度，或把跨线圈段独立成 4 类贴线框"})
            if ci != cj:
                continue
            inter = inter_area(hulls[i], hulls[j])
            union = metrics[i]["area_px"] + metrics[j]["area_px"] - inter
            iou = inter / union if union > 1 else 0.0
            if iou > 0.6:
                warns.append({"idx": i, "code": "DUP_BOX",
                              "msg": f"#{i+1} 与 #{j+1} 同为 {ci} 类且 IoU={iou:.2f} > 0.6，疑似重复框"})
            elif iou < 0.3 and ci in (2, 3, 4):
                ai = math.radians(metrics[i]["angle"])
                aj = math.radians(metrics[j]["angle"])
                da = abs((metrics[i]["angle"] - metrics[j]["angle"] + 90) % 180 - 90)
                if da < 12:
                    ui = np.array([math.cos(ai), math.sin(ai)])
                    vi = np.array([-ui[1], ui[0]])
                    p_i = np.array([[x * w, y * h] for x, y in polys[i]["poly"]], np.float32)
                    p_j = np.array([[x * w, y * h] for x, y in polys[j]["poly"]], np.float32)
                    perp = abs(float(np.mean((p_j - p_i.mean(0)) @ vi)))
                    si, sj = sorted(p_i @ ui), sorted(p_j @ ui)
                    overlap_along = min(si[-1], sj[-1]) - max(si[0], sj[0])
                    min_len = min(metrics[i]["long_px"], metrics[j]["long_px"])
                    if perp < 90 and overlap_along > 0.5 * min_len:
                        warns.append({"idx": i, "code": "SPLIT_LINE",
                                      "msg": f"#{i+1} 与 #{j+1} 同向且共线（垂直间距 {perp:.0f}px），"
                                             f"请确认是否为同一根连续铜线被拆成两框（规则：一根连续铜线一个框）"})

    cls_set = [int(b["cls"]) for b in polys]
    if 1 in cls_set and 5 in cls_set:
        hard.append("硬规则拦截：1 类（线圈位移）与 5 类（缺线圈）互斥，不能同图共存（草稿已保留，未写入标签文件）")
    if 0 in cls_set and len(polys) > 1:
        hard.append("硬规则拦截：0 类 Normal_Coil 必须单独存在，不能与缺陷框同图（草稿已保留，未写入标签文件）")
    return metrics, hard, warns


def read_txt_polys(p):
    out = []
    p = Path(p)
    if not p.exists():
        return None
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if not t:
            continue
        if len(t) != 9:
            raise ValueError(f"{p.name}: 行不是 9 个字段: {ln[:40]}")
        cls = int(t[0])
        pts = [[float(t[1 + 2 * k]), float(t[2 + 2 * k])] for k in range(4)]
        out.append({"cls": cls, "poly": pts, "src": "txt", "conf": 1.0})
    return out
