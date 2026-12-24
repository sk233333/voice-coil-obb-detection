#!/usr/bin/env python3
"""规则引擎：为每张图生成 OBB 候选框（candidates/<split>_candidates.json）。

原则：只给"候选"，不写 data/labels；吃不准的图打 flags 交给人工审核。

检测项：
  1. 铜色厚带（开运算后仍成块的铜，非正常细环） -> Coil_displacement(1)，框=厚带旋转框；
     同时在线圈原位补 Coil_missing(5) 候选（线圈座已空，图上全部缺陷都列出）
  2. 无厚带且环带铜色强度 < 5                 -> Coil_missing(5)，框=线圈环位置
  3. 有环且环心偏移 > 0.05                    -> Coil_displacement(1)，框=线圈实际包围盒
  4. 底座下方细长竖直线段                     -> Left/Right_Pad_Stray_Copper(2/3)，框=焊盘+丝延伸
  5. normal 判定改严：线圈环与焊盘允许区之外的细铜线（全方向，含侧边/顶部/底部）
     一旦检出（面积 >= STRAY_TRIGGER）不得给 Normal_Coil，改按线所在位置预判
     2/3/4 类（焊盘侧=2/3、顶部/线圈侧=4），框=焊盘∪线 或 线包围盒，并打 need_check。
  6. 以上都没有                               -> Normal_Coil(0)，框=完整产品模板（按环心平移）

同一张图可同时给出「线圈类缺陷 + 焊盘长丝」多个不同类别候选（flag: multi_defect）。

用法：
    python scripts/autolabel.py --split val
    python scripts/autolabel.py --split train --out candidates/train_candidates.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
ROOT = Path(__file__).resolve().parent.parent
LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")

CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]

# ---- 特征 / 模板参数（基于 train/val 实测）----
S = 400
YY, XX = np.mgrid[0:S, 0:S]
RAD = np.sqrt(((XX - S / 2 + 0.5) / (S / 2)) ** 2 + ((YY - S / 2 + 0.5) / (S / 2)) ** 2)
RING = (RAD > 0.41) & (RAD < 0.50)

COIL_MISSING_THR = 5.0          # 环带铜色强度阈值
RING_OFFSET_THR = 0.05          # 环心归一化偏移阈值
BAND_AREA_THR = 1500            # 厚铜带面积（开运算后）判定阈值；原 400 会把正常线圈环底部弧段(约800px)误判为厚铜带（val 真 band 最小 2388）
BAND_MIN_COMP = 800             # 计入厚铜带的最小连通域面积
TAIL_Y0 = 1850                  # 长丝检测区域（原图 y）
TAIL_X0, TAIL_X1 = 250, 2250

# 全域杂铜检测（允许区：线圈环半径 STRAY_R + 左右焊盘矩形）
STRAY_R = 980                   # 线圈环/工装允许半径（原图 px）
STRAY_PAD_L = (400, 1560, 1010, 2060)
STRAY_PAD_R = (1440, 1560, 2070, 2060)
STRAY_TRIGGER = 120             # 域外杂铜总像素阈值（40 张干净 normal 最大 21，22 张缺陷最小 188）
STRAY_COMP_MIN = 50             # 计入主杂铜连通域的最小面积


# ---- 人工复核覆盖（2026-12-22 21:55）：4 类必须框整根游离铜线，不能只框允许区外的残段 ----
# C1_2424：一根线从画面上缘 (996,0) 穿过线圈环/中心孔到下方 (1180,1780)，全长约 1790px，取整线旋转框。
# C1_3862：复核出三根游离线：两根接在线圈环上（左水平、右上斜线，4 类），一根从自由端一路搭到左焊盘（2 类）。
# C1_3736：右侧两根斜线整段都在框内（保持原框即可）。
# ---- 人工复核覆盖（2026-12-23 重标 16 张被拒样本）----
# 被拒原因：normal 漏检暗/细杂铜线；stray 规则框是轴对齐大矩形不贴线且 2/3/4 类别按焊盘归属判错；
# 2/3 类框未覆盖焊盘或只框了残段；多缺陷图漏第二根线；5 类缺线圈图漏残留铜丝；1 类环偏移图漏两根线。
# 全部按「焊在左焊盘=2 / 焊在右焊盘=3 / 不接焊盘或从环/外壳散出=4」重判，并改为贴线旋转框（含 2/3 类焊盘）。
# ---- 人工复核覆盖（2026-12-23 重标 16 张被拒样本）----
# 被拒原因：normal 漏检暗/细杂铜线；stray 规则框是轴对齐大矩形不贴线且 2/3/4 类别按焊盘归属判错；
# 2/3 类框未覆盖焊盘或只框了残段；多缺陷图漏第二根线；5 类缺线圈图漏残留铜丝；1 类环偏移图漏两根线。
# 全部按「焊在左焊盘=2 / 焊在右焊盘=3 / 不接焊盘或从环/外壳散出=4」重判，并改为贴线旋转框（含 2/3 类焊盘）。
# 键名必须用完整文件名（含 .bmp.bmp），否则主循环 p.name 匹配不上。
MANUAL_OVERRIDE = {
    "C1_2424.bmp.bmp": [
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.38594, 0.00343], [0.42799, 0.0], [0.48639, 0.72675], [0.44434, 0.73018]]},
    ],
    "C1_2431.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.562, 0.63992], [0.81, 0.63992], [0.81, 1.0], [0.562, 1.0]]},
    ],
    "C1_2522.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.0, 0.62379], [0.826, 0.62379], [0.826, 0.83589], [0.0, 0.83589]]},
    ],
    "C1_2663.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.66412, 0.83395], [0.596, 0.014], [0.76189, 0.0], [0.83001, 0.81995]]},
    ],
    "C1_2737.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.576, 0.0], [0.828, 0.0], [0.828, 0.83065], [0.576, 0.83065]]},
    ],
    "C1_2742.bmp.bmp": [
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.19, 0.63992], [0.384, 0.63992], [0.384, 1.0], [0.19, 1.0]]},
    ],
    "C1_2749.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.576, 0.0], [0.828, 0.0], [0.828, 0.83065], [0.576, 0.83065]]},
    ],
    "C1_2864.bmp.bmp": [
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.148, 0.617], [0.416, 0.617], [0.416, 1.0], [0.148, 1.0]]},
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.786922, 0.934826], [0.665354, 0.876469], [0.893612, 0.332888], [0.997547, 0.37815]]},
    ],
    "C1_2764.bmp.bmp": [
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.37718, 1.0], [0.08277, 1.0], [0.09738, 0.61265], [0.39179, 0.62361]]},
    ],
    "C1_2816.bmp.bmp": [
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.27771, 0.78633], [0.11713, 0.40301], [0.18724, 0.37317], [0.34782, 0.75649]]},
    ],
    "C1_2883.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.66883, 0.91649], [0.49054, 0.66925], [1.0, 0.29005], [1.0, 0.53729]]},
    ],
    "C1_2927.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.82459, 0.8212], [0.0, 0.79032], [0.0, 0.59271], [0.83171, 0.6236]]},
    ],
    "C1_2931.bmp.bmp": [
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.19829, 0.83601], [0.0, 0.22944], [0.21523, 0.13936], [0.42984, 0.75382]]},
    ],
    "C1_2942.bmp.bmp": [
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.70196, 0.8941], [0.0, 0.50834], [0.0, 0.42322], [0.74497, 0.80898]]},
    ],
    "C1_2963.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.78764, 0.85291], [0.0, 0.46636], [0.0, 0.26211], [0.87582, 0.64866]]},
    ],
    "C1_2987.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.0, 0.86156], [0.0, 0.68253], [0.82382, 0.60234], [0.84041, 0.78137]]},
    ],
    "C1_3042.bmp.bmp": [
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.42186, 0.89831], [0.01242, 0.20011], [0.12599, 0.13243], [0.53543, 0.83063]]},
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.3868, 1.0], [0.1732, 1.0], [0.1732, 0.62298], [0.3868, 0.62298]]},
    ],
    "C1_3062.bmp.bmp": [
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.21171, 0.84909], [0.12147, 0.65029], [0.67231, 0.3962], [0.76255, 0.59501]]},
    ],
    "C1_3716.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.8276, 0.79113], [0.414, 0.79113], [0.414, 0.62218], [0.8276, 0.62218]]},
    ],
    "C1_3736.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.8268, 0.78427], [0.2356, 0.78427], [0.2356, 0.62298], [0.8268, 0.62298]]},
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[1.0, 0.51694], [0.9212, 0.51694], [0.9212, 0.4], [1.0, 0.4]]},
    ],
    "C1_3826.bmp.bmp": [
        {"cls": 5, "name": "Coil_missing", "conf": 0.55, "src": "coil_missing_rule", "poly": [[0.266, 0.27218], [0.734, 0.27218], [0.734, 0.72782], [0.266, 0.72782]]},
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.15358, 0.78094], [0.0, 0.40403], [0.07785, 0.35795], [0.24515, 0.74022]]},
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.37578, 0.28839], [0.35224, 0.27806], [0.39295, 0.18384], [0.41649, 0.19417]]},
    ],
    "C1_3862.bmp.bmp": [
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.09685, 0.35324], [0.09432, 0.32678], [0.36264, 0.30073], [0.36516, 0.32719]]},
        {"cls": 4, "name": "Coil_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.40182, 0.34496], [0.37257, 0.30526], [0.79358, 0.0], [0.82283, 0.02979]]},
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_full_manual", "poly": [[0.34085, 0.85201], [0.12025, 0.73909], [0.45645, 0.07164], [0.67706, 0.18456]]},
    ],
    "C1_4977.bmp.bmp": [
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.60605, 0.82116], [0.48266, 0.27861], [0.73367, 0.2206], [0.85706, 0.76315]]},
    ],
    "C1_4724.bmp.bmp": [
        {"cls": 1, "name": "Coil_displacement", "conf": 0.55, "src": "ring_offset_rule", "poly": [[0.1525, 0.2525], [0.6925, 0.2525], [0.6925, 0.74], [0.1525, 0.74]]},
        {"cls": 2, "name": "Left_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.3868, 1.0], [0.1732, 1.0], [0.1732, 0.62298], [0.3868, 0.62298]]},
        {"cls": 3, "name": "Right_Pad_Stray_Copper", "conf": 0.55, "src": "wire_dark_manual", "poly": [[0.81076, 1.0], [0.57049, 1.0], [0.59472, 0.60948], [0.83499, 0.6242]]},
    ],
}
MANUAL_OVERRIDE_FLAGS = {
    "C1_2424.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2431.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2522.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2663.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2737.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2742.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2749.bmp.bmp": ["stray_copper", "need_check"],
    "C1_2864.bmp.bmp": ["stray_copper", "need_check", "multi_defect"],
    "C1_2764.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2816.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2883.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2927.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2931.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2942.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2963.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_2987.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_3042.bmp.bmp": ["relabel16", "stray_copper", "need_check", "multi_defect"],
    "C1_3062.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_3716.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_3736.bmp.bmp": ["relabel16", "stray_copper", "need_check", "multi_defect"],
    "C1_3826.bmp.bmp": ["relabel16", "coil_missing", "stray_copper", "need_check", "multi_defect"],
    "C1_3862.bmp.bmp": ["relabel16", "stray_copper", "need_check", "multi_defect"],
    "C1_4977.bmp.bmp": ["relabel16", "stray_copper", "need_check"],
    "C1_4724.bmp.bmp": ["relabel16", "displaced_coil", "stray_copper", "need_check", "multi_defect"],
}

# 模板：相对环心 (cx, cy) 的像素偏移量（原图 2500x2480 实测）
NORMAL_HALF_H_UP = 1140         # 产品外框上缘 = cy - 1140
NORMAL_HALF_H_DN = 1040         # 产品外框下缘 = cy + 1040
RING_HALF_W = 585               # 线圈环外接框半宽
RING_HALF_H = 565               # 线圈环外接框半高
DEF_CX, DEF_CY = 1250, 1240     # 缺环图用默认中心
# 焊盘模板（像素）
PAD_L = (475, 1587, 925, 1872)
PAD_R = (1525, 1587, 2025, 1872)


def rect_poly(x0, y0, x1, y1, w, h):
    """轴对齐矩形 -> 四点归一化多边形（左上→右上→右下→左下）。"""
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [[round(min(max(x / w, 0.0), 1.0), 5), round(min(max(y / h, 0.0), 1.0), 5)]
            for x, y in pts]


def fit_poly_to_unit(pts):
    """把归一化多边形整体平移进 [0,1]²；放不下时逐点截断。"""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    dx = dy = 0.0
    if maxx - minx <= 1.0:
        if minx < 0:
            dx = -minx
        elif maxx > 1:
            dx = 1.0 - maxx
    if maxy - miny <= 1.0:
        if miny < 0:
            dy = -miny
        elif maxy > 1:
            dy = 1.0 - maxy
    return [[round(min(1.0, max(0.0, x + dx)), 5), round(min(1.0, max(0.0, y + dy)), 5)]
            for x, y in pts]


def classify_stray(x0, x1, y0, y1, w, h):
    """按杂铜所在位置预判类别：2=左焊盘、3=右焊盘、4=主线圈（结果一律 need_check）。"""
    cx = (x0 + x1) / 2.0
    # 左边缘出线（左侧/左上/左下）-> 左焊盘
    if x0 <= 0.06 * w and y0 >= 0.15 * h:
        return 2
    # 底部出线：贴着左侧的短丝=左焊盘；其余长丝沿底部从右焊盘拖出 -> 右焊盘
    if y1 >= 0.86 * h:
        if x0 < 0.18 * w or (x1 < 0.45 * w and (x1 - x0) < 0.05 * w):
            return 2
        return 3
    # 顶部出线：偏左（x 中心 < 0.38w）多为左焊盘拉出；偏中/右为线圈杂铜
    if y0 <= 0.20 * h and x1 < 0.85 * w:
        return 2 if cx < 0.38 * w else 4
    # 右边缘出线：中上部窄条多为线圈杂铜，其余为右焊盘
    if x1 >= 0.94 * w:
        if y0 >= 0.38 * h and y1 <= 0.56 * h:
            return 4
        return 3
    return 4


def stray_copper(im, w, h):
    """全图（全方向）检允许区之外的铜色细线，返回面积、主连通域 bbox 与类别预判。"""
    b = cv2.LUT(im, LUT).astype(np.float32)
    cu = ((b[:, :, 2] - (b[:, :, 1] + b[:, :, 0]) / 2 > 14) & (b[:, :, 2] > 60)).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    allowed = r < STRAY_R
    x0, y0, x1, y1 = STRAY_PAD_L
    allowed[y0:y1, x0:x1] = True
    x0, y0, x1, y1 = STRAY_PAD_R
    allowed[y0:y1, x0:x1] = True
    sm = ((cu > 0) & (~allowed)).astype(np.uint8)
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    total = int(sm.sum())
    out = {"stray_area": total, "stray_box": None, "stray_cls": None}
    if total < STRAY_TRIGGER:
        return out
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm, 8)
    if n <= 1:
        return out
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= STRAY_COMP_MIN]
    if not keep:
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 20]
    if not keep:
        return out
    mask = np.isin(lab, keep)
    ys, xs = np.nonzero(mask)
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    # stray_area 用全部域外铜像素（含暗细线上零散铜点），用于触发判定
    out["stray_area"] = total
    out["stray_box"] = [bx0, by0, bx1, by1]
    out["stray_cls"] = classify_stray(bx0, bx1, by0, by1, w, h)
    return out


def features(im, w, h):
    """返回特征 dict（含长丝线段列表，原图坐标；band_rect 为归一化四点）。"""
    b = cv2.LUT(im, LUT)
    s = cv2.resize(b, (S, S), interpolation=cv2.INTER_AREA)
    bb, gg, rr = [s[:, :, i].astype(np.float32) for i in range(3)]
    cu = ((rr - (gg + bb) / 2 > 14) & (rr > 60)).astype(np.uint8)

    coil = float(np.clip(rr - (gg + bb) / 2, 0, None)[RING].mean())
    ring_cu = cu & RING.astype(np.uint8)
    ys, xs = np.nonzero(ring_cu)
    cx, cy = (float(xs.mean() / S), float(ys.mean() / S)) if len(xs) > 50 else (None, None)

    # 厚铜带：线圈绕组脱位后斜压在产品上，开运算去掉细引线仍成块
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    thick = cv2.morphologyEx(cu, cv2.MORPH_OPEN, k)
    n, lab, st, cent = cv2.connectedComponentsWithStats(thick, 8)
    band_area, band_xy, band_rect = 0, None, None
    if n > 1:
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= BAND_MIN_COMP]
        if keep:
            mask = np.isin(lab, keep).astype(np.uint8)
            band_area = int(mask.sum())
            ys2, xs2 = np.nonzero(mask)
            band_xy = [round(float(xs2.mean() / S), 3), round(float(ys2.mean() / S), 3)]
            rect = cv2.minAreaRect(np.stack([xs2, ys2], 1).astype(np.float32))
            (rcx, rcy), (rw, rh), ang = rect
            pad = 3.0
            box = cv2.boxPoints(((rcx, rcy), (rw + pad * 2, rh + pad * 2), ang))
            band_rect = fit_poly_to_unit([[float(x) / S, float(y) / S] for x, y in box])

    # 环状主体包围盒（环偏移时用于框住线圈实际位置）
    ring_bbox = None
    m2 = cv2.morphologyEx(cu, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n2, lab2, st2, cent2 = cv2.connectedComponentsWithStats(m2, 8)
    if n2 > 1:
        kb = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
        x, y, bw_, bh_, area2 = st2[kb]
        if area2 >= 300:
            pad = 2
            ring_bbox = [(x - pad) / S, (y - pad) / S, (x + bw_ + pad) / S, (y + bh_ + pad) / S]

    # 长丝：底座下方细长近竖直线段（原图分辨率）
    c = cv2.LUT(im[TAIL_Y0:, TAIL_X0:TAIL_X1], LUT)
    b2, g2, r2 = [c[:, :, j].astype(np.float32) for j in range(3)]
    m = ((r2 - (g2 + b2) / 2 > 16) & (r2 > 70)).astype("uint8") * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ls = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=45, minLineLength=110, maxLineGap=18)
    segs = []
    if ls is not None:
        for x1, y1, x2, y2 in np.asarray(ls).reshape(-1, 4):
            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
            if dy > 90 and dx < 0.55 * dy:
                s = [int(x1) + TAIL_X0, int(y1) + TAIL_Y0,
                     int(x2) + TAIL_X0, int(y2) + TAIL_Y0]
                # 整段都落在焊盘矩形内部的是焊点小翘丝，不算伸出长丝（2026-12-23 08:58）
                in_pad = False
                for pad in (STRAY_PAD_L, STRAY_PAD_R):
                    if (pad[0] <= min(s[0], s[2]) and max(s[0], s[2]) <= pad[2]
                            and pad[1] <= min(s[1], s[3]) and max(s[1], s[3]) <= pad[3]):
                        in_pad = True
                if not in_pad:
                    segs.append(s)
    stray = stray_copper(im, w, h)
    return {"coil": round(coil, 2), "cx": cx, "cy": cy,
            "band_area": band_area, "band_xy": band_xy, "band_rect": band_rect,
            "ring_bbox": ring_bbox, "segs": segs,
            "stray_area": stray["stray_area"], "stray_box": stray["stray_box"],
            "stray_cls": stray["stray_cls"]}


def side_slices(segs, w):
    """按线段中点 x 分左右，合并同侧线段 bbox。
    左焊盘线从左侧（约 0.15~0.37w）下落；0.38w 以右的底部线段多为右焊盘斜拉过来的线，归 R。"""
    out = {}
    for side, lo, hi in (("L", 0, w * 0.38), ("R", w * 0.38, w)):
        ss = [s for s in segs if lo <= (s[0] + s[2]) / 2 < hi]
        if ss:
            out[side] = (min(min(s[0], s[2]) for s in ss), min(min(s[1], s[3]) for s in ss),
                         max(max(s[0], s[2]) for s in ss), max(max(s[1], s[3]) for s in ss))
    return out


def build_candidates(ft, w, h):
    cands, flags = [], []
    band = ft["band_area"] > BAND_AREA_THR
    missing = (not band) and ft["coil"] < COIL_MISSING_THR
    sides = side_slices(ft["segs"], w)
    coil_defect = None

    if band:
        # 线圈绕组脱位：框住斜压的铜环带
        cands.append({"cls": 1, "name": CLASSES[1], "conf": 0.80, "src": "band_rule",
                      "poly": ft["band_rect"]})
        flags.append("displaced_coil")
        coil_defect = "displaced"
        # 线圈已被整圈移出原位：原位（线圈座）为空，按“图上所有缺陷都列出”补一个 Coil_missing 候选
        x0, y0 = DEF_CX - RING_HALF_W, DEF_CY - RING_HALF_H
        x1, y1 = DEF_CX + RING_HALF_W, DEF_CY + RING_HALF_H
        cands.append({"cls": 5, "name": CLASSES[5], "conf": 0.65, "src": "displaced_site_rule",
                      "poly": rect_poly(x0, y0, x1, y1, w, h)})
        flags.append("coil_site_empty")
        flags.append("multi_defect")
    elif missing:
        x0, y0 = DEF_CX - RING_HALF_W, DEF_CY - RING_HALF_H
        x1, y1 = DEF_CX + RING_HALF_W, DEF_CY + RING_HALF_H
        cands.append({"cls": 5, "name": CLASSES[5], "conf": 0.85, "src": "coil_missing_rule",
                      "poly": rect_poly(x0, y0, x1, y1, w, h)})
        flags.append("coil_missing")
        coil_defect = "missing"
    else:
        # 有铜环：看环心是否偏离中心
        off = 0.0
        if ft["cx"] is not None:
            off = max(abs(ft["cx"] - 0.5), abs(ft["cy"] - 0.5))
        if ft["cx"] is not None and off > RING_OFFSET_THR:
            if ft["ring_bbox"] is not None:
                x0, y0, x1, y1 = [max(0.0, min(1.0, v)) for v in ft["ring_bbox"]]
            else:
                cxp, cyp = ft["cx"] * w, ft["cy"] * h
                x0, x1 = (cxp - RING_HALF_W) / w, (cxp + RING_HALF_W) / w
                y0, y1 = (cyp - RING_HALF_H) / h, (cyp + RING_HALF_H) / h
            poly = [[round(x0, 5), round(y0, 5)], [round(x1, 5), round(y0, 5)],
                    [round(x1, 5), round(y1, 5)], [round(x0, 5), round(y1, 5)]]
            cands.append({"cls": 1, "name": CLASSES[1], "conf": 0.60, "src": "ring_offset_rule",
                          "poly": poly})
            flags.append("displaced_coil")
            flags.append("need_check")
            coil_defect = "displaced"
        elif not sides:
            if ft.get("stray_cls") and ft["stray_area"] >= STRAY_TRIGGER:
                # 全图检出允许区外多余铜线：不得给 Normal_Coil，按位置预判 2/3/4 类
                cls = ft["stray_cls"]
                x0, y0, x1, y1 = ft["stray_box"]
                if cls == 2:
                    x0, y0 = min(x0, PAD_L[0]), min(y0, PAD_L[1])
                    x1, y1 = max(x1, PAD_L[2]), max(y1, PAD_L[3])
                elif cls == 3:
                    x0, y0 = min(x0, PAD_R[0]), min(y0, PAD_R[1])
                    x1, y1 = max(x1, PAD_R[2]), max(y1, PAD_R[3])
                x0, y0 = max(0, x0 - 40), max(0, y0 - 40)
                x1, y1 = min(w, x1 + 40), min(h, y1 + 40)
                cands.append({"cls": cls, "name": CLASSES[cls], "conf": 0.55,
                              "src": "stray_copper_rule",
                              "poly": rect_poly(x0, y0, x1, y1, w, h)})
                flags.append("stray_copper")
                flags.append("need_check")
                coil_defect = f"stray_{cls}"
            elif ft["cx"] is not None:
                cyp = ft["cy"] * h
                y0 = cyp - NORMAL_HALF_H_UP
                y1 = cyp + NORMAL_HALF_H_DN
                cands.append({"cls": 0, "name": CLASSES[0], "conf": 0.85, "src": "normal_template",
                              "poly": rect_poly(0, y0, w, y1, w, h)})
            else:
                flags.append("no_ring_no_tail")

    # 焊盘长丝可与其他缺陷共存（多缺陷图）
    for side, box in sides.items():
        px0, py0, px1, py1 = PAD_L if side == "L" else PAD_R
        x0 = min(px0, box[0] - 40)
        y0 = min(py0, box[1] - 40)
        x1 = max(px1, box[2] + 40)
        y1 = max(py1, box[3] + 40)
        cls = 2 if side == "L" else 3
        cands.append({"cls": cls, "name": CLASSES[cls], "conf": 0.85, "src": "tail_rule",
                      "poly": rect_poly(x0, y0, x1, y1, w, h)})

    if coil_defect and sides:
        flags.append("multi_defect")
    if not cands:
        flags.append("manual")
    return cands, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    folder = ROOT / "data" / "images" / args.split
    files = sorted(p for p in folder.iterdir() if p.is_file())
    out_path = Path(args.out) if args.out else ROOT / "candidates" / f"{args.split}_candidates.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items, stat = [], {}
    for i, p in enumerate(files, 1):
        im = cv2.imread(str(p))
        if im is None:
            print(f"WARN 无法读取 {p.name}")
            continue
        h, w = im.shape[:2]
        ft = features(im, w, h)
        cands, flags = build_candidates(ft, w, h)
        # 人工覆盖只针对 val（train 里存在同名但内容不同的图，不能套用）
        if args.split == "val" and p.name in MANUAL_OVERRIDE:
            cands, flags = MANUAL_OVERRIDE[p.name], MANUAL_OVERRIDE_FLAGS[p.name]
        hint = (f"coil={ft['coil']:.1f} tail={len(ft['segs'])} band={ft['band_area']} "
                f"stray={ft['stray_area']}"
                + (f" cx={ft['cx']:.3f} cy={ft['cy']:.3f}" if ft["cx"] is not None else ""))
        items.append({"file": p.name, "split": args.split, "w": w, "h": h,
                      "features": {"coil": ft["coil"], "ring_cx": ft["cx"], "ring_cy": ft["cy"],
                                   "tail_lines": len(ft["segs"]), "band_area": ft["band_area"],
                                   "band_xy": ft["band_xy"], "stray_area": ft["stray_area"],
                                   "stray_box": ft["stray_box"], "stray_cls": ft["stray_cls"]},
                      "hint": hint, "candidates": cands, "flags": flags})
        for c in cands:
            stat[c["name"]] = stat.get(c["name"], 0) + 1
        if i % 100 == 0:
            print(f"  {i}/{len(files)}", flush=True)

    data = {"split": args.split, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "params": {"coil_missing_thr": COIL_MISSING_THR, "ring_offset_thr": RING_OFFSET_THR,
                       "band_area_thr": BAND_AREA_THR, "stray_trigger": STRAY_TRIGGER},
            "items": items}
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1))

    print(f"\n写出 {out_path}  ({len(items)} 张)")
    print("候选类别统计：", stat)
    from collections import Counter
    fl = Counter(f for it in items for f in it["flags"])
    print("flags 统计：", dict(fl))
    multi = [it["file"] for it in items if len(it["candidates"]) > 1]
    print(f"多候选图 {len(multi)} 张：{multi[:10]}")
    none_ = [it["file"] for it in items if not it["candidates"]]
    print(f"无候选（需人工） {len(none_)} 张：{none_[:10]}")


if __name__ == "__main__":
    main()
