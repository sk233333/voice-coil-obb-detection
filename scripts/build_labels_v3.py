#!/usr/bin/env python3
"""由 labels_v2 基线 + Step 1 重算几何 + Step 2 裁决构建 data/labels_v3。

输入：
  - data/labels_v2/{train,val}         基线（保留人工修订：拆并框、类别修正、1/5 去重）
  - review/reannotate_v3/labels_raw    修改后 reannotate_v2.py 的全量重算结果（仅取 2/3 几何）
  - runs/obb_v5/labels_v5/train        已确认的 7 个 4 类收紧框
  - runs/obb_v5/audit/label_audit_proposals.csv  争议框的收紧建议（仅 C1_4411 采用）
输出：
  - data/labels_v3/{train,val}
  - review/reannotate_v3_state.json    更新后的复核状态
  - review/reannotate_v3/build_report.json
"""
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H = 2500, 2480
SPLITS = ("train", "val")
# 2.1 裁决：5 个 pending_confirm 争议框，统一按「一根连续线一框；仅经过焊盘但不在焊盘端接 → 4 类只贴线」
# 处理：C1_4411 采用审计给出的更紧贴线框；其余 4 个保留已覆盖整条连续线的旧框。
ADJUDICATE_KEEP = {"C1_89", "C1_3594", "C1_4693", "C1_4821"}
ADJUDICATE_TIGHTEN = {"C1_4411"}


def read_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.split()
        if s:
            rows.append((int(float(s[0])), [float(v) for v in s[1:9]]))
    return rows


def write_rows(path, rows):
    lines = []
    for cls, quad in rows:
        lines.append(f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(quad[0::2], quad[1::2])))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def quad_to_px(quad):
    return (np.array(quad, np.float32).reshape(4, 2) * [W, H]).astype(np.float32)


def px_to_quad(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    out = []
    for x, y in pts:
        out.append(round(float(min(max(x / W, 0.0), 1.0)), 6))
        out.append(round(float(min(max(y / H, 0.0), 1.0)), 6))
    return out


def poly_iou(a, b):
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    inter = max(0.0, float(cv2.intersectConvexConvex(a, b)[0]))
    union = area_a + area_b - inter
    return float(np.clip(inter / union, 0.0, 1.0)) if union > 0 else 0.0


def snap_rect(quad):
    """A2：规整为最小外接旋转矩形四点（CCW 顺序，归一化并裁剪到画面内）。"""
    q = quad_to_px(quad)
    rect = cv2.minAreaRect(q)
    box = cv2.boxPoints(rect).astype(np.float32)
    center = box.mean(0)
    order = np.argsort(np.arctan2(box[:, 1] - center[1], box[:, 0] - center[0]))
    box = box[order]
    box[:, 0] = np.clip(box[:, 0], 0, W)
    box[:, 1] = np.clip(box[:, 1], 0, H)
    return px_to_quad(box), poly_iou(q, box)


def main():
    raw_dir = ROOT / "review/reannotate_v3/labels_raw"
    if not raw_dir.exists():
        shutil.move(str(ROOT / "data/labels_v3"), str(raw_dir))
    proposals = {}
    prop_csv = ROOT / "runs/obb_v5/audit/label_audit_proposals.csv"
    for r in csv.DictReader(prop_csv.open(encoding="utf-8-sig")):
        if r["cls"] == "4" and r.get("new_poly"):
            proposals[r["file"].split(".")[0]] = json.loads(r["new_poly"])

    out_root = ROOT / "data/labels_v3"
    report = {"splits": {}, "adjudicated": {}, "a2": {}, "cls4_v5_applied": []}
    for split in SPLITS:
        dst = out_root / split
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        cls23_replaced = 0
        cls23_kept = 0
        a2_changed = 0
        a2_low = []
        for p in sorted((ROOT / "data/labels_v2" / split).glob("*.txt")):
            rows = read_rows(p)
            raw_rows = read_rows(raw_dir / split / p.name)
            v5_rows = read_rows(ROOT / "runs/obb_v5/labels_v5/train" / p.name) if split == "train" else None
            out_rows = []
            # 2/3：仅当该类数量与重算一致时替换几何
            for cls in (0, 1, 5):
                for c, quad in rows:
                    if c == cls:
                        out_rows.append((c, quad))
            for cls in (2, 3):
                old_c = [quad for c, quad in rows if c == cls]
                new_c = [quad for c, quad in raw_rows if c == cls]
                if len(old_c) == len(new_c):
                    for quad in new_c:
                        out_rows.append((cls, quad))
                    cls23_replaced += len(new_c)
                else:
                    for quad in old_c:
                        out_rows.append((cls, quad))
                    cls23_kept += len(old_c)
            # 4 类：train 用 labels_v5（含 7 个确认收紧框），val 用 labels_v2
            src4 = v5_rows if v5_rows is not None else rows
            for c, quad in src4:
                if c != 4:
                    continue
                stem = p.name.split(".")[0]
                if split == "train" and stem in ADJUDICATE_TIGHTEN and stem in proposals:
                    quad = proposals[stem]
                    report["adjudicated"][f"train::{stem}"] = "tightened_to_wire"
                elif split == "train" and stem in ADJUDICATE_KEEP:
                    report["adjudicated"][f"train::{stem}"] = "kept_full_wire_single_box"
                out_rows.append((4, quad))
            # A2：2/3/4 规整为 minAreaRect
            final_rows = []
            for cls, quad in out_rows:
                if cls in (2, 3, 4):
                    new_quad, iou = snap_rect(quad)
                    if iou < 0.999:
                        a2_changed += 1
                    if iou < 0.85:
                        a2_low.append((p.name, cls, round(iou, 3)))
                    final_rows.append((cls, new_quad))
                else:
                    final_rows.append((cls, quad))
            # 保持与原始行序相近：按类排序会改变行序无妨；按类号稳定排序
            final_rows.sort(key=lambda x: x[0])
            write_rows(dst / p.name, final_rows)
        report["splits"][split] = {
            "files": len(list(dst.glob("*.txt"))),
            "cls23_replaced": cls23_replaced,
            "cls23_kept_unchanged_count_mismatch": cls23_kept,
            "a2_changed": a2_changed,
            "a2_low_iou": a2_low,
        }
        if split == "train":
            report["cls4_v5_applied"] = [
                p.name for p in sorted((ROOT / "runs/obb_v5/labels_v5/train").glob("*.txt"))
                if p.read_text() != (ROOT / "data/labels_v2/train" / p.name).read_text()
            ]

    # 更新状态文件（与 labels_v3 同步）
    st_path = ROOT / "review/reannotate_v3_state.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    now = "2026-12-24 23:30:00"
    for iid, item in st["items"].items():
        split, fname = item["split"], item["file"]
        lp = out_root / split / (Path(fname).stem + ".txt")
        if not lp.exists():
            # 文件名规则：C1_102.bmp.bmp -> C1_102.bmp.txt
            lp = out_root / split / (fname.replace(".bmp", "") + ".txt")
        rows = read_rows(lp)
        item["polys"] = [{"cls": c, "poly": [[q[0], q[1]], [q[2], q[3]], [q[4], q[5]], [q[6], q[7]]],
                          "src": "reanno_v3", "conf": 1.0} for c, q in rows]
        item["status"] = "accepted"
        item["updated_at"] = now
    st["updated_at"] = now
    st_path.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "review/reannotate_v3/build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
