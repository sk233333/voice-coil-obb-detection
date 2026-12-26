#!/usr/bin/env python3
"""汇总 5 折 x 2 种子留出筛查结果，挑出跨种子一致的 2/3/4 漏标候选并渲染复核图。"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v6/kfold"


def poly_iou(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    ia = max(0.0, float(cv2.intersectConvexConvex(a, b)[0]))
    ua = cv2.contourArea(a) + cv2.contourArea(b) - ia
    return ia / ua if ua > 0 else 0.0


def main():
    rows = list(csv.DictReader((OUT / "candidates_234.csv").open(encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[(r["image"], int(r["cls"]))].append(r)
    stable = []
    for (img, cls), rs in by.items():
        seeds = {int(r["seed"]) for r in rs}
        if seeds != {83, 84}:
            # 只在一个种子出现：记录但不作为稳定候选
            continue
        a = [r for r in rs if int(r["seed"]) == 83]
        b = [r for r in rs if int(r["seed"]) == 84]
        for ra in a:
            pa = np.array(json.loads(ra["poly"]), np.float32) * [2500, 2480]
            best = None
            for rb in b:
                pb = np.array(json.loads(rb["poly"]), np.float32) * [2500, 2480]
                iou = poly_iou(pa, pb)
                if best is None or iou > best[0]:
                    best = (iou, rb)
            if best and best[0] >= 0.5:
                rb = best[1]
                cmin = min(float(ra["conf"]), float(rb["conf"]))
                stable.append({"image": img, "cls": cls, "iou_seed": round(best[0], 3),
                               "conf_s83": float(ra["conf"]), "conf_s84": float(rb["conf"]),
                               "conf_min": round(cmin, 4), "poly": ra["poly"]})
    stable.sort(key=lambda x: -x["conf_min"])
    fields = ["image", "cls", "iou_seed", "conf_s83", "conf_s84", "conf_min", "poly"]
    with (OUT / "candidates_stable.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(stable)
    print("total preds", len(rows), "stable cross-seed", len(stable))
    # 渲染：>=0.10 高置信候选
    high = [s for s in stable if s["conf_min"] >= 0.10]
    print("high conf>=0.10", len(high))
    review = OUT / "review"
    review.mkdir(exist_ok=True)
    tiles = []
    for i, s in enumerate(high[:40]):
        im = cv2.imread(str(ROOT / "data/images/train" / s["image"]))
        if im is None:
            continue
        q = (np.array(json.loads(s["poly"]), np.float32) * [2500, 2480]).astype(np.int32)
        cv2.polylines(im, [q], True, (0, 0, 255), 18)
        cx, cy = q.mean(0).astype(int)
        x0, y0 = max(0, cx - 600), max(0, cy - 600)
        x1, y1 = min(2500, cx + 600), min(2480, cy + 600)
        crop = im[y0:y1, x0:x1]
        crop = cv2.resize(crop, (400, 400))
        cv2.putText(crop, f'{s["image"]} c{s["cls"]} {s["conf_min"]:.2f}', (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(review / f'{i:02d}_{s["image"]}_c{s["cls"]}.jpg'), crop)
        tiles.append(crop)
    while tiles and len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        rows_img = [np.hstack(tiles[i * 4:(i + 1) * 4]) for i in range(len(tiles) // 4)]
        cv2.imwrite(str(review / "stable_candidates_grid.jpg"), np.vstack(rows_img))


if __name__ == "__main__":
    main()
