"""One fixed-640 pass of BASE over the 600 original training images.

Writes:
  errors/train_error_cases.csv   one row per ground-truth box and per high-confidence false positive
  errors/train_error_summary.json
  errors/train_predictions.npz   raw predictions kept for overlay drawing / audits

Rules (initial version, inspected via overlays afterwards):
  * inference: imgsz 640, bbox/rect=False, batch 1, conf=0.001, rotated NMS iou=0.7, max_det=300
  * polygons: convex hull of the original 4 corners (GT) and of the predicted corners (pred)
  * normal matching: per image, per class, greedy one-to-one at polygon IoU >= 0.50 and conf >= 0.05
  * unmatched GT diagnosis (candidate pool = unassigned predictions with conf >= 0.001):
      misclass       different-class candidate, conf >= 0.05, IoU >= 0.50
      localization   same-class candidate, 0.15 <= IoU < 0.50
      low_confidence same-class candidate, IoU >= 0.50, conf < 0.05
      not_found      none of the above
  * unmatched predictions with conf >= 0.05 are recorded as false_positive rows
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, DATA, DIAG_CONF, MATCH_IOU, NAMES, V5, load_v4_eval, pin_cores, read_label_file

import cv2
import numpy as np
import torch

EV = load_v4_eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=BASE)
    ap.add_argument("--out-dir", type=Path, default=V5 / "errors")
    ap.add_argument("--rule-order", choices=["literal", "iou_first"], default="literal",
                    help="diagnosis precedence for candidates that satisfy several rules")
    args = ap.parse_args()
    cores = pin_cores(4)
    torch.set_num_threads(len(cores))
    cv2.setNumThreads(1)
    from ultralytics import YOLO
    import ultralytics
    import hashlib

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted((DATA / "images/train").glob("*.bmp"))
    assert len(images) == 600, len(images)
    model = YOLO(str(args.weights), task="obb")
    assert [model.names[i] for i in range(6)] == NAMES

    rows = []
    summary = {"weights": str(args.weights),
               "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
               "ultralytics": ultralytics.__version__,
               "inference": {"imgsz": 640, "batch": 1, "rect": False, "conf": 0.001, "iou": 0.7, "max_det": 300},
               "rules": {"diag_conf": DIAG_CONF, "match_iou": MATCH_IOU,
                         "localization_min_iou": 0.15, "rule_order": args.rule_order},
               "images": 0, "gt_boxes": 0, "error_type_by_class": {}, "unmatched_gt_by_class": {},
               "false_positives_by_class": {}, "images_with_error_by_class": {}}
    type_by_class = defaultdict(Counter)
    unmatched_by_class = Counter()
    fp_by_class = Counter()
    images_with_error = defaultdict(Counter)
    files = []
    flat = {"file_idx": [], "cls": [], "conf": [], "poly": []}
    pred_offset = 0
    for index, image in enumerate(images):
        files.append(image.name)
        label = DATA / "labels_v2/train" / f"{image.stem}.txt"
        label_rows = read_label_file(label)
        result = model.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300,
                               device="cpu", half=False, rect=False, augment=False, verbose=False,
                               save=False)[0]
        h, w = result.orig_shape
        obb = result.obb
        pred_poly = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
        pred_conf = obb.conf.cpu().numpy().astype(np.float32)
        pred_cls = obb.cls.cpu().numpy().astype(np.int32)
        n_pred = len(pred_conf)
        assert n_pred <= 300
        if n_pred:
            flat["file_idx"].append(np.full(n_pred, index, np.int32))
            flat["cls"].append(pred_cls)
            flat["conf"].append(pred_conf)
            flat["poly"].append(pred_poly)

        gt = []
        for gi, (cls, quad) in enumerate(label_rows):
            verts = np.array(quad, np.float32).reshape(4, 2) * np.array([w, h], np.float32)
            poly = cv2.convexHull(verts)
            gt.append((gi, cls, poly))
        assert len(gt) == len(label_rows)
        pred_hulls = [cv2.convexHull(p) for p in pred_poly]
        # IoU matrix: rows = GT, cols = predictions (all confidences).
        iou = np.zeros((len(gt), n_pred), np.float32)
        for r, (_, _, gpoly) in enumerate(gt):
            for c in range(n_pred):
                iou[r, c] = EV.intersect_over_union(gpoly, pred_hulls[c])

        assigned = np.zeros(n_pred, bool)
        matched_gt = {}
        # Normal condition: per class, greedy one-to-one, conf >= 0.05, IoU >= 0.50.
        for cls in range(6):
            rows_gt = [r for r, (_, gc, _) in enumerate(gt) if gc == cls]
            cols = np.flatnonzero(pred_cls == cls)
            cols = cols[pred_conf[cols] >= DIAG_CONF]
            cols = cols[np.argsort(-pred_conf[cols], kind="stable")]
            free = set(rows_gt)
            for c in cols:
                if not free or iou[:, c].max() <= 0:
                    continue
                r = max(free, key=lambda r: iou[r, c])
                if iou[r, c] >= MATCH_IOU:
                    free.remove(r)
                    matched_gt[r] = (c, float(iou[r, c]))
                    assigned[c] = True

        # Diagnosis for unmatched GT.
        for r, (gi, cls, _) in enumerate(gt):
            summary["gt_boxes"] += 1
            if r in matched_gt:
                c, val = matched_gt[r]
                rows.append(dict(image=image.name, gt_index=gi, gt_class=cls, gt_class_name=NAMES[cls],
                                 error_type="correct", candidate_class=int(pred_cls[c]),
                                 candidate_class_name=NAMES[int(pred_cls[c])],
                                 candidate_score=round(float(pred_conf[c]), 6), iou=round(val, 4),
                                 candidate_pred_index=int(c)))
                type_by_class[cls]["correct"] += 1
                continue
            pool = np.flatnonzero((~assigned) & (iou[r] > 0))
            def pick(cands):
                if not len(cands):
                    return None
                return int(max(cands, key=lambda c: (iou[r, c], pred_conf[c])))
            # misclass: unassigned different-class high-confidence candidate with IoU >= 0.50
            wrong_cls = [c for c in pool if pred_cls[c] != cls and pred_conf[c] >= DIAG_CONF
                         and iou[r, c] >= MATCH_IOU]
            loc = [c for c in pool if pred_cls[c] == cls and 0.15 <= iou[r, c] < MATCH_IOU]
            low = [c for c in pool if pred_cls[c] == cls and iou[r, c] >= MATCH_IOU
                   and pred_conf[c] < DIAG_CONF]
            wrong_pick = max(wrong_cls, key=lambda c: (pred_conf[c], iou[r, c])) if wrong_cls else None
            loc_pick = pick(loc)
            low_pick = pick(low)
            if args.rule_order == "literal":
                order = [("misclass", wrong_pick), ("localization", loc_pick), ("low_confidence", low_pick)]
            else:
                # Prefer the strongest evidence: a high-IoU same-class box, even low-scoring,
                # explains the miss better than a partially overlapping box.
                order = [("misclass", wrong_pick), ("low_confidence", low_pick), ("localization", loc_pick)]
            etype, c = next(((t, c) for t, c in order if c is not None), ("not_found", None))
            if c is not None:
                assigned[c] = True
                rows.append(dict(image=image.name, gt_index=gi, gt_class=cls, gt_class_name=NAMES[cls],
                                 error_type=etype, candidate_class=int(pred_cls[c]),
                                 candidate_class_name=NAMES[int(pred_cls[c])],
                                 candidate_score=round(float(pred_conf[c]), 6),
                                 iou=round(float(iou[r, c]), 4), candidate_pred_index=int(c)))
            else:
                rows.append(dict(image=image.name, gt_index=gi, gt_class=cls, gt_class_name=NAMES[cls],
                                 error_type="not_found", candidate_class=-1, candidate_class_name="none",
                                 candidate_score="", iou="", candidate_pred_index=-1))
            type_by_class[cls][etype] += 1
            unmatched_by_class[cls] += 1
            images_with_error[cls][etype] += 1

        # False positives: unmatched predictions with conf >= 0.05.
        for c in np.flatnonzero((~assigned) & (pred_conf >= DIAG_CONF)):
            best = float(iou[:, c].max()) if len(gt) else 0.0
            rows.append(dict(image=image.name, gt_index=-1, gt_class=-1, gt_class_name="background",
                             error_type="false_positive", candidate_class=int(pred_cls[c]),
                             candidate_class_name=NAMES[int(pred_cls[c])],
                             candidate_score=round(float(pred_conf[c]), 6), iou=round(best, 4),
                             candidate_pred_index=int(c)))
            fp_by_class[int(pred_cls[c])] += 1

        if (index + 1) % 100 == 0:
            print(f"[errcases] {index + 1}/600 images; {len(rows)} rows", flush=True)
        pred_offset += n_pred

    fields = ["image", "gt_index", "gt_class", "gt_class_name", "error_type", "candidate_class",
              "candidate_class_name", "candidate_score", "iou", "candidate_pred_index"]
    with (args.out_dir / "train_error_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(args.out_dir / "train_predictions.npz",
                        files=np.array(files, dtype=object),
                        file_idx=np.concatenate(flat["file_idx"]).astype(np.int32),
                        cls=np.concatenate(flat["cls"]).astype(np.int32),
                        conf=np.concatenate(flat["conf"]).astype(np.float32),
                        poly=np.concatenate(flat["poly"]).astype(np.float32))
    summary["images"] = len(files)
    summary["error_type_by_class"] = {NAMES[c]: dict(sorted(type_by_class[c].items())) for c in range(6)}
    summary["unmatched_gt_by_class"] = {NAMES[c]: int(unmatched_by_class[c]) for c in range(6)}
    summary["images_with_error_by_class"] = {NAMES[c]: dict(sorted(images_with_error[c].items())) for c in range(6)}
    summary["false_positives_by_class"] = {NAMES[c]: int(fp_by_class[c]) for c in range(6)}
    summary["total_predictions"] = int(sum(len(x) for x in flat["conf"]))
    summary["rows"] = {"gt_rows": sum(1 for r in rows if r["gt_class"] >= 0),
                       "false_positive_rows": sum(1 for r in rows if r["gt_class"] < 0)}
    (args.out_dir / "train_error_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("error_type_by_class", "unmatched_gt_by_class",
                                              "false_positives_by_class", "total_predictions")}, indent=2))
    print("core pin:", cores)


if __name__ == "__main__":
    main()
