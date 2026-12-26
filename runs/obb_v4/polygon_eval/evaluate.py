"""Fixed 640 OBB inference and a local polygon-IoU, COCO 101-point AP estimate.

Commands:
  evaluate.py predict WEIGHTS OUTPUT.npz [--labels-dir data/labels_v2/val]
  evaluate.py score INPUT.npz [--labels-dir DIR]
  evaluate.py compare BASE.npz CANDIDATE.npz [--samples 2000] [--seed 17] [--labels-dir DIR]
Each prediction is matched to at most one ground truth per class, threshold,
and image. Paired bootstrap resamples whole images, retaining their detections.

Inference parameters are LOCKED to the official evaluation protocol:
  imgsz=640, rect=False, conf=0.001, iou=0.7, max_det=300, half=False,
  augment=False, batch=1, device="cpu". Do not change them here.
NPZ archives also store raw GT and predicted polygons so a different label
directory can be re-scored without re-running inference (--labels-dir).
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


def load_gt(images, labels_dir):
    """读取指定标签目录的 GT 多边形与逐图逐类框数。返回 (targets, gt, checksum_hex)。"""
    labels_dir = Path(labels_dir)
    checksum = hashlib.sha256()
    targets = np.zeros((len(images), len(NAMES)), dtype=np.int64)
    gt = []
    for index, image in enumerate(images):
        label = labels_dir / (image.stem + ".txt")
        if not label.is_file():
            raise FileNotFoundError(f"Missing label for {image.name}: {label}")
        checksum.update(image.name.encode() + b"\0" + label.read_bytes() + b"\0")
        with image.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                checksum.update(chunk)
        h, w = cv2.imread(str(image)).shape[:2]
        per_class = [[] for _ in NAMES]
        for line in label.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls, *quad = parts
            vertices = np.array(quad, np.float32).reshape(4, 2)
            per_class[int(cls)].append(cv2.convexHull(vertices * np.array([w, h], np.float32)))
        for cls in range(len(NAMES)):
            targets[index, cls] = len(per_class[cls])
        gt.append(per_class)
    return targets, gt, checksum.hexdigest()


def _pack_polys(gt):
    g_img, g_cls, g_poly = [], [], []
    for index, per_class in enumerate(gt):
        for cls, polys in enumerate(per_class):
            for poly in polys:
                g_img.append(index)
                g_cls.append(cls)
                g_poly.append(np.asarray(poly, np.float32).reshape(4, 2))
    if g_poly:
        g_poly = np.stack(g_poly)
    else:
        g_poly = np.zeros((0, 4, 2), np.float32)
    return (np.asarray(g_img, dtype=int), np.asarray(g_cls, dtype=int), g_poly)


def _match_from_polys(gt, pred_polys_by_cls):
    """pred_polys_by_cls[cls] = list of (score, convex poly) 已按分数降序。"""
    matched, scores, cls_ids, image_ids = [], [], [], []
    for index, per_class in enumerate(gt):
        for cls, preds in enumerate(pred_polys_by_cls[index]):
            if not preds:
                continue
            scores_c = np.asarray([p[0] for p in preds], dtype=np.float32)
            order = np.argsort(-scores_c, kind="stable")
            polys = [preds[i][1] for i in order]
            matched.extend(match_boxes(per_class[cls], polys))
            scores.extend(scores_c[order])
            cls_ids.extend([cls] * len(polys))
            image_ids.extend([index] * len(polys))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    return (np.asarray(cls_ids, dtype=int), np.asarray(scores, dtype=np.float32),
            np.asarray(image_ids, dtype=int), hit)


def predict(weights, out, labels_dir=ROOT / "data/labels_v2/val"):
    from ultralytics import YOLO
    import ultralytics

    model = YOLO(str(weights), task="obb")
    names = [model.names[i] for i in range(len(model.names))]
    if names != NAMES:
        raise ValueError(f"Wrong class names/order: {names}")
    images = sorted((ROOT / "data/images/val").glob("*.bmp"))
    if len(images) != 100:
        raise ValueError(f"Expected 100 original validation images, found {len(images)}")
    targets, gt, split_sha = load_gt(images, labels_dir)
    if (targets.sum(axis=0) == 0).any():
        raise ValueError("At least one required class has no ground truth")
    cls_ids, scores, image_ids, matched = [], [], [], []
    p_img, p_cls, p_score, p_poly = [], [], [], []
    for index, image in enumerate(images):
        prediction = model.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                                   max_det=300, device="cpu", half=False, rect=False,
                                   augment=False, verbose=False, save=False)[0]
        obb = prediction.obb
        polygons = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
        confidences = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)
        for cls in range(len(names)):
            indices = np.flatnonzero(classes == cls)
            indices = indices[np.argsort(-confidences[indices], kind="stable")]
            if not len(indices):
                continue
            matched.extend(match_boxes(gt[index][cls], [cv2.convexHull(polygons[i]) for i in indices]))
            scores.extend(confidences[indices])
            cls_ids.extend([cls] * len(indices))
            image_ids.extend([index] * len(indices))
            for i in indices:
                p_img.append(index)
                p_cls.append(cls)
                p_score.append(confidences[i])
                p_poly.append(polygons[i].reshape(4, 2))
    if not matched:
        matched = []
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    g_img, g_cls, g_poly = _pack_polys(gt)
    result = dict(targets=targets, cls=np.asarray(cls_ids, dtype=int), score=np.asarray(scores),
                  image=np.asarray(image_ids, dtype=int), hit=hit,
                  files=np.asarray([p.name for p in images]), split_sha256=split_sha,
                  weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  ultralytics=ultralytics.__version__,
                  labels_dir=np.asarray(str(labels_dir)),
                  gt_image=g_img, gt_cls=g_cls, gt_poly=g_poly,
                  pred_image=np.asarray(p_img, dtype=int), pred_cls=np.asarray(p_cls, dtype=int),
                  pred_score=np.asarray(p_score, dtype=np.float32),
                  pred_poly=(np.stack(p_poly) if p_poly else np.zeros((0, 4, 2), np.float32)))
    if out.suffix != ".npz":
        raise ValueError("Output filename must end in .npz")
    np.savez_compressed(out, **result)
    return result


def rescore(archive, labels_dir):
    """用已存预测多边形按新标签目录重算 targets/hit/split_sha256（不重跑推理）。"""
    if "pred_poly" not in archive or "pred_image" not in archive:
        raise ValueError("Archive lacks stored predicted polygons; re-run predict")
    images = [ROOT / "data/images/val" / name for name in archive["files"]]
    targets, gt, split_sha = load_gt(images, labels_dir)
    if (targets.sum(axis=0) == 0).any():
        raise ValueError("At least one required class has no ground truth")
    per_image = [[[] for _ in NAMES] for _ in images]
    for img, cls, score, poly in zip(archive["pred_image"], archive["pred_cls"],
                                     archive["pred_score"], archive["pred_poly"]):
        per_image[int(img)][int(cls)].append((float(score), cv2.convexHull(poly.astype(np.float32))))
    cls_ids, scores, image_ids, hit = _match_from_polys(gt, per_image)
    out = {k: archive[k] for k in archive.files if k not in ("targets", "cls", "score", "image", "hit", "split_sha256")}
    out.update(targets=targets, cls=cls_ids, score=scores, image=image_ids, hit=hit,
               split_sha256=split_sha, labels_dir=np.asarray(str(labels_dir)))
    return out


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
    p.add_argument("--labels-dir", type=Path, default=ROOT / "data/labels_v2/val")
    p = sub.add_parser("score")
    p.add_argument("archive", type=Path)
    p.add_argument("--labels-dir", type=Path, default=None)
    p = sub.add_parser("compare")
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--labels-dir", type=Path, default=None)
    a = cli.parse_args()
    if a.cmd == "compare":
        with np.load(a.base) as base, np.load(a.candidate) as candidate:
            if a.labels_dir is not None:
                base = rescore(base, a.labels_dir)
                candidate = rescore(candidate, a.labels_dir)
            output = compare(base, candidate, a.samples, a.seed)
    else:
        archive = predict(a.weights, a.out, a.labels_dir) if a.cmd == "predict" else np.load(a.archive)
        if a.cmd == "score" and a.labels_dir is not None:
            archive = rescore(archive, a.labels_dir)
        output = report(Scorer(archive).ap(np.ones(len(archive["files"]), dtype=np.int64)))
    print(json.dumps(output, ensure_ascii=False, indent=2))
