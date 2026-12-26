"""Build frozen image lists for E0/E1/E2 (seed 83 and seed 84).

E0 control list: exact v4 sampling list for the same seed (frozen artifact from
runs/obb_v4/native/sampling.csv / runs/obb_v4/native/seed84/sampling.csv).
E1: identical image order to E0, revised labels.
E2: per-class hard-example list on revised labels: same quotas/priority as v4,
    group 0/1/4/5 identical to E0, groups 2 and 3 reselected with per-class
    error-aware difficulty (40% hard first, then random fill), exact-template
    cap of at most 2 images per template for classes 2/3.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, NAMES, PRIORITY, QUOTAS, V4, V5, poly_iou, read_label_file

import cv2
import numpy as np


def label_rows(labels_dir, image):
    return read_label_file(labels_dir / f"{Path(image).stem}.txt")


def image_info(image, labels_dir):
    rows = label_rows(labels_dir, image)
    classes = sorted({c for c, _ in rows})
    group = next(c for c in PRIORITY if c in classes)
    signatures = defaultdict(list)
    for c, quad in rows:
        # exact 4-corner template, rounded pixel coordinates (same notion as v4)
        pts = [(int(round(quad[i] * 640)), int(round(quad[i + 1] * 640))) for i in range(0, 8, 2)]
        signatures[c].append(tuple(sorted(pts)))
    return dict(image=image, classes=classes, group=group,
                signatures={str(c): sorted(v) for c, v in signatures.items()})


def load_e0(seed):
    src = V4 / "native/sampling.csv" if seed == 83 else V4 / f"native/seed84/sampling.csv"
    rows = list(csv.DictReader(src.open()))
    assert len(rows) == 211, (src, len(rows))
    return [dict(image=r["image"], group=int(r["group"]), selection=r["selection"],
                 difficulty=float(r["training_difficulty"]), label_source="carried_from_v4")
            for r in rows]


def compute_class_difficulty(images, labels_dir):
    """Per-image per-class score from saved BASE predictions (train_predictions.npz)."""
    preds = np.load(V5 / "errors/train_predictions.npz", allow_pickle=True)
    files = list(preds["files"])
    err_rows = list(csv.DictReader((V5 / "errors/train_error_cases.csv").open()))
    err_count = defaultdict(Counter)  # (image, cls) -> error type counts
    for r in err_rows:
        if r["gt_class"] not in ("-1", ""):
            err_count[(r["image"], int(r["gt_class"]))][r["error_type"]] += 1
    info = {}
    for image in images:
        h, w = cv2.imread(str(DATA / "images/train" / image)).shape[:2]
        idx = files.index(image)
        sel = np.flatnonzero(preds["file_idx"] == idx)
        ppoly = [cv2.convexHull(p) for p in preds["poly"][sel]]
        pconf = preds["conf"][sel]
        pcls = preds["cls"][sel]
        rows = label_rows(labels_dir, image)
        gts = []
        for c, quad in rows:
            pts = (np.array(quad, np.float32).reshape(4, 2) * np.array([w, h], np.float32)).astype(np.float32)
            gts.append((c, cv2.convexHull(pts)))
        iou_all = np.zeros((len(gts), len(ppoly)), np.float32)
        for gi, (gc, gp) in enumerate(gts):
            for pi, pp in enumerate(ppoly):
                iou_all[gi, pi] = poly_iou(gp, pp)
        per_class = {}
        for c in range(6):
            gi_c = [i for i, (gc, _) in enumerate(gts) if gc == c]
            if not gi_c:
                continue
            matches = []
            for gi in gi_c:
                best = 0.0
                for pi in range(len(ppoly)):
                    if pcls[pi] == c:
                        best = max(best, float(iou_all[gi, pi]) * float(np.sqrt(max(pconf[pi], 0.0))))
                matches.append(best)
            spurious = [float(pconf[pi]) for pi in range(len(ppoly))
                        if pcls[pi] == c and (len(gts) == 0 or float(iou_all[:, pi].max()) < 0.3)]
            worst_fp = max(spurious) if spurious else 0.0
            ec = err_count.get((image, c), Counter())
            err_penalty = (2.0 * ec.get("misclass", 0) + 1.5 * ec.get("not_found", 0)
                           + 1.5 * ec.get("localization", 0) + 0.5 * ec.get("low_confidence", 0)) / len(gi_c)
            score = 0.8 * (1.0 - float(np.mean(matches))) + 0.2 * worst_fp + 0.5 * err_penalty
            per_class[str(c)] = dict(difficulty=round(score, 6),
                                     mean_best_match=round(float(np.mean(matches)), 6),
                                     worst_fp=round(worst_fp, 6),
                                     error_rows=dict(ec), gt_boxes=len(gi_c))
        info[image] = per_class
    return info


def build_e2(seed, images_info, e0_rows, class_diff):
    rng = random.Random(seed)
    e0_by_image = {r["image"]: r for r in e0_rows}
    selected = []
    relaxed = 0
    for image, info in images_info.items():
        group = info["group"]
        if group in (1, 4, 5):
            selected.append(dict(image=image, group=group, selection="rare", difficulty="",
                                 detail="all_rare_group"))
    # group 0 keeps the control selection (isolates 2/3/4 per-class sampling change)
    for image, info in images_info.items():
        if info["group"] == 0 and image in e0_by_image:
            r = e0_by_image[image]
            selected.append(dict(image=image, group=0, selection=r["selection"],
                                 difficulty=f'{class_diff[image]["0"]["difficulty"]:.6f}',
                                 detail="same_as_e0_group0"))
    # groups 2 and 3: 40% hard by class-specific error-aware difficulty, then random fill
    stats = {}
    for cls in (2, 3):
        group = [im for im, info in images_info.items() if info["group"] == cls]
        n = min(QUOTAS[cls], len(group))
        hard_n = round(n * 0.4)
        def hard_key(im):
            d = class_diff[im].get(str(cls), {})
            return (-d.get("difficulty", 0.0), im)
        ordered = sorted(group, key=hard_key)
        chosen = {}
        tmpl_count = Counter()
        def shape(im):
            return json.dumps(images_info[im]["signatures"].get(str(cls), []), sort_keys=True)
        for role, seq, cap in (("hard", ordered, hard_n), ("random", None, n)):
            if role == "random":
                remaining = [im for im in group if im not in chosen]
                rng.shuffle(remaining)
                seq = remaining
            got = 0
            for im in seq:
                if len(chosen) >= cap:
                    break
                sh = shape(im)
                if tmpl_count[sh] >= 2:
                    continue
                chosen[im] = role
                tmpl_count[sh] += 1
                got += 1
            if role == "random" and len(chosen) < n:
                # fill any remaining real samples, recording the cap relaxation
                for im in seq:
                    if len(chosen) >= n:
                        break
                    if im in chosen:
                        continue
                    chosen[im] = "random_cap_relaxed"
                    tmpl_count[shape(im)] += 1
                    relaxed += 1
        assert len(chosen) == n, (cls, len(chosen), n)
        for im, role in chosen.items():
            d = class_diff[im].get(str(cls), {})
            selected.append(dict(image=im, group=cls, selection=role,
                                 difficulty=f'{d.get("difficulty", 0):.6f}',
                                 detail=json.dumps({"error_rows": d.get("error_rows", {}),
                                                    "mean_best_match": d.get("mean_best_match"),
                                                    "worst_fp": d.get("worst_fp")}, sort_keys=True)))
        stats[str(cls)] = dict(group_size=len(group), quota=QUOTAS[cls], selected=len(chosen),
                               hard=sum(1 for v in chosen.values() if v == "hard"),
                               random=sum(1 for v in chosen.values() if v == "random"),
                               random_cap_relaxed=sum(1 for v in chosen.values() if v == "random_cap_relaxed"),
                               unique_templates=len(tmpl_count),
                               templates_over_2={k: v for k, v in tmpl_count.items() if v > 2})
    selected.sort(key=lambda r: r["image"])
    return selected, {"groups": stats, "template_cap_relaxed": relaxed}


def list_report(name, rows, labels_dir, images_info):
    class_img = Counter()
    class_box = Counter()
    for r in rows:
        labels = label_rows(labels_dir, r["image"])
        cs = {c for c, _ in labels}
        for c in cs:
            class_img[c] += 1
        for c, _ in labels:
            class_box[c] += 1
    class4_imgs = {im for im, info in images_info.items() if 4 in info["classes"]}
    included = {r["image"] for r in rows}
    tmpl = {}
    for cls in (2, 3, 4):
        c = Counter()
        for im in included:
            sig = images_info[im]["signatures"].get(str(cls), [])
            if sig:
                c[json.dumps(sig, sort_keys=True)] += 1
        tmpl[str(cls)] = {"unique": len(c), "max_repeat": max(c.values()) if c else 0,
                          "templates_over_2": sum(1 for v in c.values() if v > 2)}
    return {"name": name, "images": len(rows),
            "image_order_first10": [r["image"] for r in rows[:10]],
            "selection_counts": dict(Counter(r["selection"] for r in rows)),
            "group_counts": dict(sorted(Counter(r["group"] for r in rows).items())),
            "class_image_counts": {NAMES[c]: class_img[c] for c in range(6)},
            "class_box_counts": {NAMES[c]: class_box[c] for c in range(6)},
            "class4_images_total": len(class4_imgs),
            "class4_images_included": len(class4_imgs & included),
            "all_class4_included": class4_imgs <= included,
            "template_repeats": tmpl}


def write_list(path, rows, labels_dir):
    fields = ["image", "group", "selection", "difficulty", "label_source", "detail"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k, "") for k in fields}, "label_source": labels_dir.name})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--out-dir", type=Path, default=V5 / "lists")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p.name for p in (DATA / "images/train").glob("*.bmp"))
    assert len(images) == 600
    labels_v2 = DATA / "labels_v2/train"
    labels_v5 = V5 / "labels_v5/train"
    info_v2 = {im: image_info(im, labels_v2) for im in images}
    info_v5 = {im: image_info(im, labels_v5) for im in images}
    e0 = load_e0(args.seed)
    e1 = [dict(r) for r in e0]
    class_diff = compute_class_difficulty(images, labels_v2)
    e2, e2_meta = build_e2(args.seed, info_v5, e0, class_diff)
    assert len(e0) == len(e1) == len(e2) == 211, (len(e0), len(e1), len(e2))
    write_list(args.out_dir / f"e0_seed{args.seed}.csv", e0, labels_v2)
    write_list(args.out_dir / f"e1_seed{args.seed}.csv", e1, labels_v5)
    write_list(args.out_dir / f"e2_seed{args.seed}.csv", e2, labels_v5)
    report = {
        "seed": args.seed,
        "labels_v2_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in sorted(labels_v2.glob("*.txt")))).hexdigest(),
        "labels_v5_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in sorted(labels_v5.glob("*.txt")))).hexdigest(),
        "priority": list(PRIORITY), "quotas": QUOTAS,
        "total_positions_per_epoch": 211,
        "e2_selection_meta": e2_meta,
        "lists": [list_report("e0", e0, labels_v2, info_v2),
                  list_report("e1", e1, labels_v5, info_v5),
                  list_report("e2", e2, labels_v5, info_v5)],
    }
    # cross-list overlap
    s0, s1, s2 = ({r["image"] for r in x} for x in (e0, e1, e2))
    report["overlap"] = {"e0_e1": len(s0 & s1), "e0_e2": len(s0 & s2), "e1_e2": len(s1 & s2)}
    report["list_sha256"] = {f"e{i}_seed{args.seed}": hashlib.sha256((args.out_dir / f"e{i}_seed{args.seed}.csv").read_bytes()).hexdigest()
                             for i in (0, 1, 2)}
    (args.out_dir / f"sampling_summary_seed{args.seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("seed", "total_positions_per_epoch", "e2_selection_meta", "overlap", "list_sha256")}, indent=2))
    for r in report["lists"]:
        print(r["name"], r["images"], r["selection_counts"], r["group_counts"],
              "cls4", r["class4_images_included"], "/", r["class4_images_total"],
              "tmpl", r["template_repeats"])


if __name__ == "__main__":
    main()
