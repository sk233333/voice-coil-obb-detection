"""Fixed 640 OBB inference and a local polygon-IoU, COCO 101-point AP estimate.

Commands:
  evaluate.py predict WEIGHTS OUTPUT.npz
  evaluate.py score INPUT.npz
  evaluate.py compare BASE.npz CANDIDATE.npz [--samples 2000] [--seed 17]
Each prediction is matched to at most one ground truth per class, threshold,
and image. Paired bootstrap resamples whole images, retaining their detections.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
NAMES = ["Normal_Coil", "Coil_displacement", "Left_Pad_Stray_Copper",
         "Right_Pad_Stray_Copper", "Coil_Stray_Copper", "Coil_missing"]


def intersect_over_union(a, b):
    area_a = cv2.contourArea(a)
    area_b = cv2.contourArea(b)
    intersection = max(0.0, float(cv2.intersectConvexConvex(a, b)[0]))
    union = area_a + area_b - intersection
    return np.clip(intersection / union, 0.0, 1.0) if union > 0 else 0.0


def match_boxes(gt, pred):
    """Predictions must be supplied in decreasing confidence order."""
    overlaps = np.array([[intersect_over_union(a, b) for a in gt] for b in pred])
    result = np.zeros((len(pred), len(THRESHOLDS)), dtype=bool)
    if not len(gt) or not len(pred):
        return result
    for col, threshold in enumerate(THRESHOLDS):
        free = np.ones(len(gt), dtype=bool)
        for row, ious in enumerate(overlaps):
            index = int(np.argmax(np.where(free, ious, -1)))
            if free[index] and ious[index] >= threshold:
                free[index] = False
                result[row, col] = True
    return result


def predict(weights, out):
    from ultralytics import YOLO
    import ultralytics

    model = YOLO(str(weights), task="obb")
    names = [model.names[i] for i in range(len(model.names))]
    if names != NAMES:
        raise ValueError(f"Wrong class names/order: {names}")
    images = sorted((ROOT / "data/images/val").glob("*.bmp"))
    if len(images) != 100:
        raise ValueError(f"Expected 100 original validation images, found {len(images)}")
    checksum = hashlib.sha256()
    targets = np.zeros((len(images), len(names)), dtype=np.int64)
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index, image in enumerate(images):
        label = ROOT / "data/labels_v2/val" / (image.stem + ".txt")
        checksum.update(image.name.encode() + b"\0" + label.read_bytes() + b"\0")
        # Include original image bytes in the evaluation split fingerprint.
        with image.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                checksum.update(chunk)
        prediction = model.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                                   max_det=300, device="cpu", half=False, rect=False,
                                   augment=False, verbose=False, save=False)[0]
        h, w = prediction.orig_shape
        gt = [[] for _ in NAMES]
        for line in label.read_text().splitlines():
            cls, *quad = line.split()
            vertices = np.array(quad, np.float32).reshape(4, 2)
            gt[int(cls)].append(cv2.convexHull(vertices * np.array([w, h], np.float32)))
        obb = prediction.obb
        polygons = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
        confidences = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)
        for cls in range(len(names)):
            targets[index, cls] = len(gt[cls])
            indices = np.flatnonzero(classes == cls)
            indices = indices[np.argsort(-confidences[indices], kind="stable")]
            if not len(indices):
                continue
            matched.extend(match_boxes(gt[cls], [cv2.convexHull(polygons[i]) for i in indices]))
            scores.extend(confidences[indices])
            cls_ids.extend([cls] * len(indices))
            image_ids.extend([index] * len(indices))
    if (targets.sum(axis=0) == 0).any():
        raise ValueError("At least one required class has no ground truth")
    result = dict(targets=targets, cls=np.asarray(cls_ids, dtype=int), score=np.asarray(scores),
                  image=np.asarray(image_ids, dtype=int), hit=np.asarray(matched, bool).reshape(-1, 10),
                  files=np.asarray([p.name for p in images]), split_sha256=checksum.hexdigest(),
                  weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  ultralytics=ultralytics.__version__)
    if out.suffix != ".npz":
        raise ValueError("Output filename must end in .npz")
    np.savez_compressed(out, **result)
    return result


class Scorer:
    def __init__(self, archive):
        self.targets = archive["targets"]
        self.rows = []
        for cls in range(len(NAMES)):
            sel = np.flatnonzero(archive["cls"] == cls)
            order = sel[np.argsort(-archive["score"][sel], kind="stable")]
            self.rows.append((archive["image"][order], archive["hit"][order]))

    def ap(self, multiplicity):
        truth = multiplicity @ self.targets
        result = np.zeros((len(NAMES), len(THRESHOLDS)))
        if (truth == 0).any():
            return None
        for cls, (images, tp) in enumerate(self.rows):
            weight = multiplicity[images]
            nonzero = weight > 0
            if not nonzero.any():
                continue
            weight = weight[nonzero, None]
            hits = np.cumsum(tp[nonzero] * weight, axis=0)
            precision = hits / np.cumsum(weight, axis=0)
            precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            precision = np.vstack((precision, np.zeros((1, precision.shape[1]))))
            recall = hits / truth[cls]
            for col in range(len(THRESHOLDS)):
                ranks = np.searchsorted(recall[:, col], RECALL_POINTS, side="left")
                result[cls, col] = precision[ranks, col].mean()
        return result


def report(scores):
    return {"polygon_mAP50": scores[:, 0].mean(),
            "polygon_mAP50_95": scores.mean(),
            "classes": {name: {"AP50": row[0], "AP50_95": row.mean()}
                        for name, row in zip(NAMES, scores)}}


def compare(base, candidate, samples, seed):
    for key in ("files", "targets", "split_sha256", "ultralytics"):
        if not np.array_equal(base[key], candidate[key]):
            raise ValueError(f"Mismatch between evaluated splits or settings: {key}")
    scorers = [Scorer(archive) for archive in (base, candidate)]
    n = len(base["files"])
    ones = np.ones(n, dtype=np.int64)
    baseline, new = (s.ap(ones) for s in scorers)
    rng = np.random.default_rng(seed)
    deltas = []
    class_deltas = []
    skipped = 0
    for _ in range(samples):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        left = scorers[0].ap(counts)
        if left is None:
            skipped += 1
            continue
        right = scorers[1].ap(counts)
        per_class = (right - left).mean(axis=1)
        class_deltas.append(per_class)
        deltas.append(per_class.mean())
    if not deltas:
        raise ValueError("No resamples contain all six required classes")
    class_intervals = np.percentile(class_deltas, [2.5, 97.5], axis=0).T
    return {"baseline": report(baseline), "candidate": report(new),
            "polygon_mAP50_95_delta": float((new - baseline).mean()),
            "paired_image_bootstrap_95pct": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "class_AP50_95_delta": dict(zip(NAMES, (new - baseline).mean(axis=1).tolist())),
            "class_paired_image_bootstrap_95pct": dict(zip(NAMES, class_intervals.tolist())),
            "bootstrap_seed": seed, "resamples_used": len(deltas),
            "resamples_missing_class_skipped": skipped,
            "split_sha256": str(base["split_sha256"]), "versions": str(base["ultralytics"]),
            "baseline_sha256": str(base["weight_sha256"]), "candidate_sha256": str(candidate["weight_sha256"])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("score")
    p.add_argument("archive", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=17)
    a = cli.parse_args()
    if a.cmd == "compare":
        with np.load(a.base) as base, np.load(a.candidate) as candidate:
            output = compare(base, candidate, a.samples, a.seed)
    else:
        archive = predict(a.weights, a.out) if a.cmd == "predict" else np.load(a.archive)
        output = report(Scorer(archive).ap(np.ones(len(archive["files"]), dtype=np.int64)))
    print(json.dumps(output, ensure_ascii=False, indent=2))
