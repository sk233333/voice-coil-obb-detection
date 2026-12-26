"""Derived metrics from saved prediction caches (no re-inference).

For each pair of npz caches computes, on the same 2000 paired image-bootstrap
resamples (seed 17, identical index draws to evaluate.compare):
  * polygon mAP50, mAP50-95, AP75, five-defect mean AP50-95
  * fixed-threshold diagnostic recall at conf=0.05, polygon IoU >= 0.50 (TP/GT)
  * five-defect mean delta and per-class deltas with 95% intervals
  * template-free validation subgroup (83 images without identical four-point
    training pad templates) for classes 2/3/4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, DATA, NAMES, V5, load_v4_eval

import numpy as np

EV = load_v4_eval()
DEFECT = [1, 2, 3, 4, 5]
RECALL_CONF = 0.05
RECALL_IOU_COL = 0  # threshold 0.50


def subset_archive(archive, keep):
    keep = np.asarray(sorted(keep), dtype=int)
    remap = -np.ones(len(archive["files"]), dtype=int)
    remap[keep] = np.arange(len(keep))
    mask = np.isin(archive["image"], keep)
    return {
        "files": archive["files"][keep],
        "targets": archive["targets"][keep],
        "cls": archive["cls"][mask],
        "score": archive["score"][mask],
        "image": remap[archive["image"][mask]],
        "hit": archive["hit"][mask],
        "split_sha256": archive["split_sha256"],
    }


def template_images():
    """17 val images whose class 2/3 label exactly matches a training pad template."""
    def quads(directory, split):
        out = {}
        for p in sorted((directory / split).glob("*.txt")):
            rows = []
            for ln in p.read_text().splitlines():
                parts = ln.split()
                if parts:
                    rows.append((int(parts[0]), np.array(list(map(float, parts[1:])), np.float64).reshape(4, 2)))
            out[p.name] = rows
        return out
    train = quads(DATA / "labels_v2", "train")
    val = quads(DATA / "labels_v2", "val")
    tset = {2: set(), 3: set()}
    for rows in train.values():
        for c, q in rows:
            if c in (2, 3):
                tset[c].add(tuple(sorted((round(float(x), 4), round(float(y), 4)) for x, y in q)))
    hit = {}
    for name, rows in val.items():
        image = name[:-4] + ".bmp"  # C1_2504.bmp.txt -> C1_2504.bmp.bmp
        for c, q in rows:
            if c in (2, 3):
                key = tuple(sorted((round(float(x), 4), round(float(y), 4)) for x, y in q))
                if key in tset[c]:
                    hit.setdefault(image, []).append(c)
    return hit


def metrics_for(base, cand, samples, seed, label):
    for key in ("files", "targets", "split_sha256"):
        if not np.array_equal(base[key], cand[key]):
            raise ValueError(f"Mismatch in {key}")
    scorers = [EV.Scorer(base), EV.Scorer(cand)]
    n = len(base["files"])
    ones = np.ones(n, dtype=np.int64)

    def pt_ap(s):
        return s.ap(ones)
    base_ap, cand_ap = pt_ap(scorers[0]), pt_ap(scorers[1])

    def recall_inputs(archive):
        tp = np.zeros((n, 6))
        for cls in range(6):
            sel = (archive["cls"] == cls) & (archive["score"] >= RECALL_CONF)
            if sel.any():
                img = archive["image"][sel]
                hit = archive["hit"][sel][:, RECALL_IOU_COL].astype(float)
                np.add.at(tp[:, cls], img, hit)
        return tp, archive["targets"].astype(float)

    b_tp, gt = recall_inputs(base)
    c_tp, _ = recall_inputs(cand)
    b_rec = b_tp.sum(0) / np.maximum(gt.sum(0), 1)

    def point(b_ap, c_ap, b_tp, c_tp, gt, keep_mask=None):
        if keep_mask is None:
            keep_mask = np.ones(6, bool)
        out = {}
        for name, arr in (("baseline", b_ap), ("candidate", c_ap)):
            out[name] = {
                "polygon_mAP50": float(arr[:, 0].mean()),
                "polygon_mAP50_95": float(arr.mean()),
                "polygon_AP75": float(arr[:, 5].mean()),
                "five_defect_mean_AP50_95": float(arr[DEFECT].mean()),
                "classes": {NAMES[i]: {"AP50": float(arr[i, 0]),
                                       "AP50_95": float(arr[i].mean()),
                                       "AP75": float(arr[i, 5]),
                                       "recall_conf005_iou05_TP": int(round(b_tp[:, i].sum() if name == "baseline" else c_tp[:, i].sum())),
                                       "recall_conf005_iou05_GT": int(round(gt[:, i].sum())),
                                       "recall_conf005_iou05": float((b_tp[:, i].sum() if name == "baseline" else c_tp[:, i].sum()) / max(gt[:, i].sum(), 1))}
                                       for i in range(6)},
            }
        return out

    result = {
        "label": label, "split_sha256": str(base["split_sha256"]),
        "baseline_sha256": str(base["weight_sha256"]), "candidate_sha256": str(cand["weight_sha256"]),
        "recall_definition": "conf >= 0.05 and polygon IoU >= 0.50, matched TP / GT per class, saved per-image matches",
        "bootstrap": {"samples": samples, "seed": seed},
        "point": point(base_ap, cand_ap, b_tp, c_tp, gt),
    }
    # Same 2000 resample index draws as evaluate.compare
    rng = np.random.default_rng(seed)
    deltas = {k: [] for k in ("total_ap5095", "five_defect_ap5095", "ap75_total",
                              "five_defect_recall", "five_defect_ap75")}
    class_ap = []
    class_ap75 = []
    class_recall_delta = []
    class_recall_base = []
    class_recall_cand = []
    skipped_ap = 0
    skipped_recall = 0
    for _ in range(samples):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        left = scorers[0].ap(counts)
        right = scorers[1].ap(counts)
        if left is None or right is None:
            skipped_ap += 1
            continue
        per_cls = right - left
        class_ap.append(per_cls.mean(axis=1))
        class_ap75.append((right[:, 5] - left[:, 5]))
        deltas["total_ap5095"].append(float(per_cls.mean()))
        deltas["five_defect_ap5095"].append(float(per_cls[DEFECT].mean()))
        deltas["ap75_total"].append(float((right[:, 5] - left[:, 5]).mean()))
        deltas["five_defect_ap75"].append(float((right[DEFECT, 5] - left[DEFECT, 5]).mean()))
        b_r = (counts[:, None] * b_tp).sum(0) / np.maximum((counts[:, None] * gt).sum(0), 1e-12)
        c_r = (counts[:, None] * c_tp).sum(0)
        g_r = (counts[:, None] * gt).sum(0)
        valid = g_r > 0
        if valid.all():
            c_rec = c_r / g_r
            class_recall_delta.append(c_rec - b_r)
            class_recall_base.append(b_r)
            class_recall_cand.append(c_rec)
            deltas["five_defect_recall"].append(float((c_rec[DEFECT] - b_r[DEFECT]).mean()))
        else:
            skipped_recall += 1

    def pct(vals):
        return np.percentile(vals, [2.5, 97.5]).tolist()

    result["paired_bootstrap"] = {
        "ap_resamples_used": len(deltas["total_ap5095"]),
        "ap_resamples_missing_class_skipped": skipped_ap,
        "recall_resamples_used": len(class_recall_delta),
        "recall_resamples_missing_class_skipped": skipped_recall,
        "total_AP50_95_delta": float((cand_ap - base_ap).mean()),
        "total_AP50_95_delta_ci95": pct(deltas["total_ap5095"]),
        "five_defect_mean_AP50_95_delta": float((cand_ap - base_ap)[DEFECT].mean()),
        "five_defect_mean_AP50_95_delta_ci95": pct(deltas["five_defect_ap5095"]),
        "AP75_delta": float((cand_ap[:, 5] - base_ap[:, 5]).mean()),
        "AP75_delta_ci95": pct(deltas["ap75_total"]),
        "five_defect_AP75_delta": float((cand_ap[DEFECT, 5] - base_ap[DEFECT, 5]).mean()),
        "five_defect_AP75_delta_ci95": pct(deltas["five_defect_ap75"]),
        "five_defect_mean_recall_delta": float((c_tp.sum(0) / gt.sum(0) - b_rec)[DEFECT].mean()),
        "five_defect_mean_recall_delta_ci95": pct(deltas["five_defect_recall"]),
        "class_AP50_95_delta": {NAMES[i]: float((cand_ap - base_ap)[i].mean()) for i in range(6)},
        "class_AP50_95_delta_ci95": {NAMES[i]: pct(np.asarray(class_ap)[:, i]) for i in range(6)},
        "class_AP75_delta": {NAMES[i]: float((cand_ap[i, 5] - base_ap[i, 5])) for i in range(6)},
        "class_AP75_delta_ci95": {NAMES[i]: pct(np.asarray(class_ap75)[:, i]) for i in range(6)},
        "class_recall_delta": {NAMES[i]: float((c_tp.sum(0) / gt.sum(0) - b_rec)[i]) for i in range(6)},
        "class_recall_delta_ci95": {NAMES[i]: pct(np.asarray(class_recall_delta)[:, i]) for i in range(6)},
        "class_recall_baseline_TP_GT": {NAMES[i]: [int(round(b_tp[:, i].sum())), int(round(gt[:, i].sum()))] for i in range(6)},
        "class_recall_candidate_TP_GT": {NAMES[i]: [int(round(c_tp[:, i].sum())), int(round(gt[:, i].sum()))] for i in range(6)},
    }
    return result


def ap_selected(archive, counts, classes=(2, 3, 4)):
    """101-point polygon AP restricted to selected classes (allows zero-GT other classes)."""
    targets = archive["targets"][:, list(classes)]
    truth = counts @ targets
    if (truth == 0).any():
        return None
    out = np.zeros((len(classes), len(EV.THRESHOLDS)))
    for j, cls in enumerate(classes):
        sel = np.flatnonzero(archive["cls"] == cls)
        order = sel[np.argsort(-archive["score"][sel], kind="stable")]
        images = archive["image"][order]
        tp = archive["hit"][order]
        weight = counts[images]
        nz = weight > 0
        if not nz.any():
            continue
        w = weight[nz, None]
        hits = np.cumsum(tp[nz] * w, axis=0)
        precision = hits / np.cumsum(weight[nz])[:, None]
        precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        precision = np.vstack((precision, np.zeros((1, len(EV.THRESHOLDS)))))
        recall = hits / truth[j]
        for col in range(len(EV.THRESHOLDS)):
            ranks = np.searchsorted(recall[:, col], EV.RECALL_POINTS, side="left")
            out[j, col] = precision[ranks, col].mean()
    return out


def template_subgroup(base, cand, samples, seed):
    hit = template_images()
    tmpl_files = set(hit)
    assert len(tmpl_files) == 17, len(tmpl_files)
    all_files = [str(f) for f in base["files"]]
    keep_other = [i for i, f in enumerate(all_files) if f not in tmpl_files]
    keep_tmpl = [i for i, f in enumerate(all_files) if f in tmpl_files]
    assert len(keep_other) == 83 and len(keep_tmpl) == 17
    out = {"template_definition": "class 2/3 exact four-point label matching a training template",
           "template_instances_in_val": {str(k): len(v) for k, v in hit.items()},
           "template_images": sorted(tmpl_files),
           "groups": {}}
    for gname, keep in (("all_100", list(range(len(all_files)))), ("template_17", keep_tmpl),
                        ("template_free_83", keep_other)):
        b = subset_archive(base, keep)
        c = subset_archive(cand, keep)
        ones = np.ones(len(keep), dtype=np.int64)
        bap, cap = ap_selected(b, ones), ap_selected(c, ones)
        n = len(keep)
        rng = np.random.default_rng(seed)
        deltas234 = []
        skipped = 0
        for _ in range(samples):
            counts = np.bincount(rng.integers(n, size=n), minlength=n)
            la, ra = ap_selected(b, counts), ap_selected(c, counts)
            if la is None or ra is None:
                skipped += 1
                continue
            deltas234.append(float((ra - la).mean()))
        group = {
            "images": n,
            "class2_3_4_mean_AP50_95_baseline": float(bap.mean()),
            "class2_3_4_mean_AP50_95_candidate": float(cap.mean()),
            "class2_3_4_mean_delta": float((cap - bap).mean()),
            "class2_3_4_mean_delta_ci95": np.percentile(deltas234, [2.5, 97.5]).tolist() if deltas234 else None,
            "resamples_used": len(deltas234), "resamples_missing_class_skipped": skipped,
            "classes": {NAMES[i]: {"AP50_baseline": float(bap[j, 0]), "AP50_candidate": float(cap[j, 0]),
                                    "AP50_95_baseline": float(bap[j].mean()),
                                    "AP50_95_candidate": float(cap[j].mean()),
                                    "AP50_95_delta": float(cap[j].mean() - bap[j].mean()),
                                    "gt_boxes": int(b["targets"][:, i].sum()),
                                    "positive_images": int((b["targets"][:, i] > 0).sum())}
                        for j, i in enumerate((2, 3, 4))},
        }
        out["groups"][gname] = group
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    with np.load(args.base) as base, np.load(args.candidate) as cand:
        res = metrics_for(base, cand, args.samples, args.seed, f"{args.candidate.stem}_vs_{args.base.stem}")
        res["template_subgroup"] = template_subgroup(base, cand, args.samples, args.seed)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    pb = res["paired_bootstrap"]
    print(json.dumps({
        "out": str(args.out),
        "point_total": round(res["point"]["candidate"]["polygon_mAP50_95"], 4),
        "delta_total": round(pb["total_AP50_95_delta"], 4),
        "ci_total": [round(x, 4) for x in pb["total_AP50_95_delta_ci95"]],
        "five_defect_delta": round(pb["five_defect_mean_AP50_95_delta"], 4),
        "five_defect_ci": [round(x, 4) for x in pb["five_defect_mean_AP50_95_delta_ci95"]],
        "AP75_delta": round(pb["AP75_delta"], 4),
        "AP75_ci": [round(x, 4) for x in pb["AP75_delta_ci95"]],
        "five_defect_recall_delta": round(pb["five_defect_mean_recall_delta"], 4),
        "recall_delta_ci": [round(x, 4) for x in pb["five_defect_mean_recall_delta_ci95"]],
        "tmpl_free_234": {k: round(v, 4) if isinstance(v, float) else v for k, v in res["template_subgroup"]["groups"]["template_free_83"].items() if k in ("images", "class2_3_4_mean_delta", "class2_3_4_mean_delta_ci95")},
        "skipped": [pb["ap_resamples_missing_class_skipped"], pb["recall_resamples_missing_class_skipped"]],
    }, indent=2))


if __name__ == "__main__":
    main()
