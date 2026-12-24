#!/usr/bin/env python3
"""阶段一：按方向/贴边/对比度/难例分数+随机，为 2/3 类各抽取 30 张训练图，并列出全部 4 类图。

产出：
  - audit_sample_plan.json   抽样口径与名单
  - audit_names_cls4.txt / audit_names_cls2.txt / audit_names_cls3.txt
  - box_difficulty_features.csv  训练图 2/3/4 框的几何/对比度/难例特征
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/wxx/my_project/bs1")
OUT = ROOT / "runs/obb_v5/audit"
sys.path.insert(0, str(ROOT / "scripts"))
import reannotate_v2 as rv  # noqa: E402  (仅用 build_maps 与几何工具，不写原标签)

LUT = np.array([min(255, int(((i / 255.0) ** 0.40) * 255)) for i in range(256)]).astype("uint8")


def read_label(stem):
    p = ROOT / "data/labels_v2/train" / (stem + ".txt")
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) >= 9:
            out.append((int(t[0]), np.array([[float(t[1 + 2 * i]), float(t[2 + 2 * i])] for i in range(4)], np.float32)))
    return out


def angle_deg(pts):
    (cx, cy), (rw, rh), ang = rv.rect_dims(pts)
    return ((ang + 90) % 180)


def main():
    manifest = list(csv.DictReader(open(OUT / "split_manifest.csv", encoding="utf-8")))
    train_rows = [r for r in manifest if r["split"] == "train"]
    cands = {it["file"]: it for it in json.load(open(ROOT / "candidates/train_candidates.json"))["items"]}
    v2flags = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "review/reannotate_v2/boxes_v2.csv", encoding="utf-8-sig")):
        if r["split"] == "train":
            v2flags[r["file"]][r["cls"]] = r

    feats = []
    for r in train_rows:
        name = r["image_rel"].split("/")[-1]
        stem = name.rsplit(".", 1)[0]
        boxes = read_label(stem)
        im = cv2.imread(str(ROOT / r["image_rel"]))
        # 轻量特征：仅在下采样提亮图上算对比度，避免 600 张全分辨率分割带来的高内存占用
        small = cv2.resize(cv2.LUT(im, LUT), (500, 496), interpolation=cv2.INTER_AREA)
        lum_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cand = cands.get(name, {})
        cfeat = cand.get("features", {})
        for bi, (cid, poly) in enumerate(boxes):
            if cid not in (2, 3, 4):
                continue
            pts = rv.poly_pts(poly, im.shape[1], im.shape[0])
            mask = np.zeros((496, 500), np.uint8)
            cv2.fillPoly(mask, [(pts * [500 / im.shape[1], 496 / im.shape[0]]).astype(np.int32)], 1)
            padcov = ""
            padcov_any = ""
            contrast = float(lum_small[mask > 0].std()) if (mask > 0).any() else 0.0
            cu_in = 0
            ang = angle_deg(pts)
            touch = int(bool((pts[:, 0] <= 1).any() or (pts[:, 0] >= im.shape[1] - 1).any() or
                             (pts[:, 1] <= 1).any() or (pts[:, 1] >= im.shape[0] - 1).any()))
            v2f = v2flags.get(name, {}).get(str(cid), {})
            # 难例分数：优先用重标 flags / fallback，其次用候选启发式的置信度与铜线长度
            flags = []
            if v2f.get("flag_pad_miss") == "True":
                flags.append("pad_miss")
            if v2f.get("flag_4_has_pad") == "True":
                flags.append("4_has_pad")
            if v2f.get("mode") in ("fallback_geom", "fallback_old"):
                flags.append(v2f["mode"])
            hint_conf = max([c.get("conf", 0) for c in cand.get("candidates", [])] or [0])
            diff = (3.0 if flags else 0.0) + (1.5 - hint_conf) + (1.0 if touch else 0.0) \
                   + (0.5 if contrast < 30 else 0.0) + min(cfeat.get("tail_max_len", 0) / 600.0, 1.0)
            feats.append({
                "file": name, "cls": cid, "box_idx": bi,
                "angle_deg": round(ang, 1), "angle_bin": f"{int(ang // 30) * 30:03d}",
                "touches_border": touch, "contrast_std": round(contrast, 1),
                "cu_px_in_box": cu_in, "pad_cover_target": round(padcov, 4) if padcov != "" else "",
                "pad_cover_any": round(padcov_any, 4) if padcov_any != "" else "",
                "v2_mode": v2f.get("mode", ""), "v2_flags": ";".join(flags),
                "hint_conf": round(hint_conf, 3), "tail_max_len": cfeat.get("tail_max_len", 0),
                "difficulty": round(diff, 3),
                "near_dup_group": r["near_dup_group"],
            })
    with open(OUT / "box_difficulty_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(feats[0].keys()))
        w.writeheader()
        w.writerows(feats)

    # 4 类：全部
    c4 = sorted({x["file"] for x in feats if x["cls"] == 4})
    assert len(c4) == 23, len(c4)
    rng = np.random.default_rng(83)
    plan = {"sampling_seed": 83, "budget": {"cls4": 23, "cls2": 30, "cls3": 30},
            "criteria": "按方向(angle_bin)、贴边(touches_border)、对比度(contrast_std)、难例分数(difficulty)分层抽样并保留随机图；4 类全量覆盖"}

    for cls in (2, 3):
        pool = [x for x in feats if x["cls"] == cls]
        by_file = defaultdict(list)
        for x in pool:
            by_file[x["file"]].append(x)
        def score(f): return max(x["difficulty"] for x in by_file[f])
        def angle(f): return by_file[f][0]["angle_deg"]
        def touch(f): return any(x["touches_border"] for x in by_file[f])
        def contrast(f): return min(x["contrast_std"] for x in by_file[f])
        files = sorted(by_file)
        # 分层：难例 12、少数方向 6、贴边 6、低对比 3、随机补足至 30
        sel = []
        def add(cand, n):
            nonlocal sel
            for f in cand:
                if len(sel) >= n:
                    break
                if f not in sel:
                    sel.append(f)
        add(sorted(files, key=lambda f: -score(f)), 12)
        # 少数方向优先（以整体方向分布计）
        angcnt = Counter(x["angle_bin"] for x in pool)
        add(sorted(files, key=lambda f: (angcnt[by_file[f][0]["angle_bin"]], -score(f))), 18)
        add(sorted([f for f in files if touch(f)], key=lambda f: -score(f)), 24)
        add(sorted(files, key=lambda f: contrast(f)), 27)
        rest = [f for f in files if f not in sel]
        add(list(rng.permutation(rest)), 30)
        sel = sel[:30]
        plan[f"cls{cls}"] = {
            "selected": sel,
            "strata": {
                "high_difficulty": sorted(files, key=lambda f: -score(f))[:12],
                "minority_angle": sorted(files, key=lambda f: (angcnt[by_file[f][0]["angle_bin"]], -score(f)))[:12],
                "border_touch": sorted([f for f in files if touch(f)], key=lambda f: -score(f))[:10],
                "low_contrast": sorted(files, key=lambda f: contrast(f))[:10],
                "random_fill": list(rng.permutation(rest))[:10],
            },
            "pool_size": len(files),
        }
        (OUT / f"audit_names_cls{cls}.txt").write_text("\n".join(sel) + "\n", encoding="utf-8")
        print(f"cls{cls}: pool={len(files)}, selected={len(sel)}, "
              f"flagged={sum(1 for f in sel if any(x['v2_flags'] for x in by_file[f]))}, "
              f"border={sum(1 for f in sel if touch(f))}")
    (OUT / "audit_names_cls4.txt").write_text("\n".join(c4) + "\n", encoding="utf-8")
    plan["cls4"] = {"selected": c4, "pool_size": len(c4), "strata": "全部含 4 类训练图"}
    (OUT / "audit_sample_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print("total unique audit images:", len(set(c4) | set(plan["cls2"]["selected"]) | set(plan["cls3"]["selected"])))


if __name__ == "__main__":
    main()
