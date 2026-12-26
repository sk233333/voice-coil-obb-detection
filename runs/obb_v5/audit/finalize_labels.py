#!/usr/bin/env python3
"""阶段一：落盘经人工叠图复核后的训练标签版本目录、修标记录与校验报告。

- 复制全部 600 份训练标签到 runs/obb_v5/labels_v5/train/，仅对确认的 7 个 4 类框落盘修订；
- 争议框保留旧框并标 pending_confirm，待用户确认；
- 调参集 data/labels_v2/val 冻结不动；原始 data/labels_v2/train 不动。
"""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/audit"
DST = ROOT / "runs/obb_v5/labels_v5/train"
DST.mkdir(parents=True, exist_ok=True)
SRC = ROOT / "data/labels_v2/train"
IMGS = ROOT / "data/images/train"

# 人工叠图复核后确认采纳的修订（file -> (box_idx, new_poly, reason)）
ACCEPTED = {
    "C1_3466.bmp.bmp": (0, [[0.655453, 0.739102], [0.607761, 0.71182], [0.919533, 0.157986], [0.967225, 0.185269]],
                        "原 4 类框含右焊盘银白区；按可见铜线贴线收紧并保留到右上角端点"),
    "C1_3707.bmp.bmp": (0, [[0.017482, 0.113175], [0.06202, 0.104489], [0.091911, 0.26025], [0.047373, 0.268936]],
                        "fallback_old 旧框过宽；按可见铜线收紧为贴线四顶点"),
    "C1_4394.bmp.bmp": (0, [[0.545, 0.325], [0.605, 0.325], [0.635, 1.0], [0.585, 1.0]],
                        "原垂直大矩形含大量背景与右焊盘边缘；按可见细线从线圈内端(0.56,0.33)到下边(0.61,1.0)收窄，避开右焊盘"),
    "C1_4588.bmp.bmp": (0, [[0.33729, 0.777659], [0.318941, 0.692574], [0.877196, 0.570236], [0.895544, 0.655321]],
                        "原横向大框同时覆盖左右焊盘；收紧为可见横贯铜线的贴线窄带"),
    "C1_4619.bmp.bmp": (0, [[0.0, 0.853911], [0.0, 0.82586], [0.280166, 0.637981], [0.297502, 0.666033]],
                        "原斜框含左焊盘较多；沿铜线贴线收紧，焊盘覆盖由 0.127 降至 0.055"),
    "C1_4671.bmp.bmp": (0, [[0.556251, 0.834324], [0.547817, 0.798238], [0.871684, 0.721317], [0.880118, 0.757403]],
                        "原斜框含右焊盘面积过大；沿铜线收紧为贴线窄带，焊盘覆盖由 0.333 降至 0.104"),
    "C1_4916.bmp.bmp": (0, [[0.564361, 0.272985], [0.60628, 0.227207], [1.0, 0.61006], [0.9758, 0.655838]],
                        "原框宽度偏大；沿可见铜线收紧端点"),
}

# 争议框：保留旧框，标 pending_confirm
PENDING = {
    "C1_89.bmp.bmp": "长铜丝横贯左右两个焊盘，无法在不切断可见铜线的前提下满足「4 类不含焊盘」；保留旧框待用户确认口径",
    "C1_3594.bmp.bmp": "长铜丝横贯左右两个焊盘；分割线芯过短不可靠，保留旧框待用户确认",
    "C1_4411.bmp.bmp": "铜线自左上穿过左焊盘到下边缘；贴线收紧仍覆盖焊盘，保留旧框待确认",
    "C1_4693.bmp.bmp": "自动建议反而增大焊盘覆盖(0.232→0.304)，旧框更贴合整条铜线；保留旧框待确认",
    "C1_4821.bmp.bmp": "自动建议向右偏移且触及焊盘，旧框与可见铜线更贴合；保留旧框待确认",
}

CLASSES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
           "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]


def read_label(p):
    return [[float(x) if i else int(x) for i, x in enumerate(ln.split())]
            for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def fmt(row):
    return " ".join([str(int(row[0]))] + [f"{v:.6f}" for v in row[1:]])


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def seg_cross(p1, p2, q1, q2):
    d1, d2 = cross(p1, p2, q1), cross(p1, p2, q2)
    d3, d4 = cross(q1, q2, p1), cross(q1, q2, p2)
    return ((d1 > 0 > d2) or (d2 > 0 > d1)) and ((d3 > 0 > d4) or (d4 > 0 > d3))


def poly_iou(a, b):
    pa = np.array(a, np.float32).reshape(-1, 2)
    pb = np.array(b, np.float32).reshape(-1, 2)
    ha = cv2.convexHull(pa).reshape(-1, 2)
    hb = cv2.convexHull(pb).reshape(-1, 2)
    inter = cv2.intersectConvexConvex(ha, hb)[0]
    return float(inter / max(cv2.contourArea(ha) + cv2.contourArea(hb) - inter, 1e-6))


import cv2
import numpy as np


def main():
    props = list(csv.DictReader(open(OUT / "label_audit_proposals.csv")))
    prop_idx = {(r["file"], int(r["cls"]), int(r["box_idx"])): r for r in props}
    audit_names = set()
    for k in (4, 2, 3):
        audit_names |= set(x.strip() for x in (OUT / f"audit_names_cls{k}.txt").read_text().splitlines() if x.strip())

    changes = []
    img_names = sorted(f.name for f in IMGS.glob("*"))
    assert len(img_names) == 600
    for name in img_names:
        stem = name.rsplit(".", 1)[0]
        src = SRC / (stem + ".txt")
        rows = read_label(src)
        new_rows = [r[:] for r in rows]
        for bi, row in enumerate(rows):
            cid = int(row[0])
            if cid not in (2, 3, 4):
                continue
            old_poly = [[row[1 + 2 * i], row[2 + 2 * i]] for i in range(4)]
            p = prop_idx.get((name, cid, bi))
            if name in ACCEPTED and ACCEPTED[name][0] == bi:
                new_poly = ACCEPTED[name][1]
                assert int(new_rows[bi][0]) == cid
                iou = poly_iou(old_poly, new_poly)
                new_rows[bi] = [cid] + [v for pt in new_poly for v in pt]
                changes.append({
                    "file": name, "split": "train", "cls": cid, "box_idx": bi,
                    "old_poly": json.dumps(old_poly), "new_poly": json.dumps(new_poly),
                    "change_type": "pad_overlap_tighten" if cid == 4 else "geometry",
                    "reason": ACCEPTED[name][2], "review_status": "confirmed",
                    "iou_old_new": f"{iou:.4f}",
                    "padcov_old": p.get("padcov_old", "") if p else "",
                    "padcov_new": p.get("padcov_new", "") if p else "",
                    "evidence": "runs/obb_v5/overlays/cls4_fix_*.jpg; zoom_*.jpg",
                })
            elif name in PENDING and cid == 4:
                changes.append({
                    "file": name, "split": "train", "cls": cid, "box_idx": bi,
                    "old_poly": json.dumps(old_poly), "new_poly": json.dumps(old_poly),
                    "change_type": "none", "reason": PENDING[name],
                    "review_status": "pending_confirm",
                    "iou_old_new": "1.0000",
                    "padcov_old": p.get("padcov_old", "") if p else "",
                    "padcov_new": p.get("padcov_old", "") if p else "",
                    "evidence": "runs/obb_v5/overlays/cls4_fix_*.jpg; zoom_*.jpg",
                })
            elif name in audit_names:
                changes.append({
                    "file": name, "split": "train", "cls": cid, "box_idx": bi,
                    "old_poly": json.dumps(old_poly), "new_poly": json.dumps(old_poly),
                    "change_type": "none", "reason": "盲复核+统一口径后确认原框合规（焊盘覆盖与可见铜线端点均符合要求）",
                    "review_status": "confirmed",
                    "iou_old_new": "1.0000",
                    "padcov_old": p.get("padcov_old", "") if p else "",
                    "padcov_new": p.get("padcov_old", "") if p else "",
                    "evidence": "runs/obb_v5/overlays/scan_cls2_*.jpg; scan_cls3_*.jpg; cls4_fix_*.jpg",
                })
        (DST / (stem + ".txt")).write_text("\n".join(fmt(r) for r in new_rows) + ("\n" if new_rows else ""), encoding="utf-8")

    # 校验
    problems = []
    cls_img, cls_box = Counter(), Counter()
    total_boxes = 0
    for name in img_names:
        stem = name.rsplit(".", 1)[0]
        lp = DST / (stem + ".txt")
        rows = read_label(lp)
        total_boxes += len(rows)
        ids = []
        for ri, row in enumerate(rows):
            tag = f"{stem}.txt:{ri + 1}"
            if len(row) != 9:
                problems.append(f"{tag}: 字段数 {len(row)} != 9")
                continue
            cid = int(row[0])
            xy = row[1:]
            if cid not in range(6):
                problems.append(f"{tag}: 类别 ID {cid} 越界")
            if any(v < 0 or v > 1 for v in xy):
                problems.append(f"{tag}: 坐标未归一化到 0–1")
            pts = [(xy[2 * i], xy[2 * i + 1]) for i in range(4)]
            if seg_cross(pts[0], pts[1], pts[2], pts[3]) or seg_cross(pts[1], pts[2], pts[3], pts[0]):
                problems.append(f"{tag}: 四点自交")
            area = abs(sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))) / 2
            if area <= 1e-8:
                problems.append(f"{tag}: 无有效面积")
            ids.append(cid)
            cls_box[CLASSES[cid]] += 1
        for c in set(ids):
            cls_img[CLASSES[c]] += 1
        if 0 in ids and (len(ids) != 1 or any(c != 0 for c in ids)):
            problems.append(f"{stem}.txt: 0 类须单独且仅有一个")
        if 1 in ids and 5 in ids:
            problems.append(f"{stem}.txt: 1/5 类互斥规则被破坏")
        if 0 in ids and any(c != 0 for c in ids):
            problems.append(f"{stem}.txt: 正常框与缺陷框共现")

    fields = list(changes[0].keys())
    with open(OUT / "label_changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(changes)

    summary = {
        "labels_dir": "runs/obb_v5/labels_v5/train",
        "train_images": len(img_names),
        "label_files": len(list(DST.glob("*.txt"))),
        "total_boxes": total_boxes,
        "class_image_counts": dict(sorted(cls_img.items())),
        "class_box_counts": dict(sorted(cls_box.items())),
        "audited_boxes": len(changes),
        "confirmed_changes": sum(1 for c in changes if c["change_type"] != "none"),
        "pending_confirm": sum(1 for c in changes if c["review_status"] == "pending_confirm"),
        "validation_problems": problems,
        "frozen_val_used": "data/labels_v2/val（冻结，未修改）",
        "original_train_untouched": "data/labels_v2/train（未修改）",
        "label_dir_sha256": hashlib.sha256(b"".join(
            (name.rsplit(".", 1)[0] + ".txt").encode() + (DST / (name.rsplit(".", 1)[0] + ".txt")).read_bytes()
            for name in img_names)).hexdigest(),
    }
    (OUT / "label_validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    assert not problems, problems[:10]


if __name__ == "__main__":
    main()
