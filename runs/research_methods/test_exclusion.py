"""Offline mutual-exclusion post-processing test on cached official-protocol predictions."""
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/obb_v4/polygon_eval"))
import evaluate as ev  # noqa: E402


def score_filtered(z, keep):
    p_img, p_cls, p_score, p_poly = z["p_img"][keep], z["p_cls"][keep], z["p_score"][keep], z["p_poly"][keep]
    n = len(z["files"])
    gt = [[[] for _ in range(6)] for _ in range(n)]
    for i, c, poly in zip(z["g_img"], z["g_cls"], z["g_poly"]):
        gt[i][c].append(cv2.convexHull(poly.astype(np.float32)))
    per_image = [[[] for _ in range(6)] for _ in range(n)]
    for i, c, s, poly in zip(p_img, p_cls, p_score, p_poly):
        per_image[i][c].append((float(s), cv2.convexHull(poly.astype(np.float32))))
    cls_ids, scores, image_ids, hit = ev._match_from_polys(gt, per_image)
    targets = np.zeros((n, 6), dtype=np.int64)
    for i in range(n):
        for c in range(6):
            targets[i, c] = len(gt[i][c])
    arch = {"targets": targets, "cls": cls_ids, "score": scores, "image": image_ids, "hit": hit}
    return ev.Scorer(arch).ap(np.ones(n, dtype=np.int64))


def run(path, name):
    with np.load(path) as z:
        z = dict(z)
    base_ap = score_filtered(z, np.ones(len(z["p_cls"]), bool))
    print(f"\n=== {name} baseline mAP50-95={base_ap.mean()*100:.4f}% ===")
    n_img = len(z["files"])
    pi, pc, ps = z["p_img"], z["p_cls"], z["p_score"]
    mx = np.zeros((n_img, 6))
    for c in range(6):
        for i in range(n_img):
            s = ps[(pi == i) & (pc == c)]
            if len(s):
                mx[i, c] = s.max()

    results = []
    # Rule B: 1 <-> 5 mutual suppression
    for t in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
        for k in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
            sup1 = (pc == 1) & (mx[pi, 5] >= t) & (ps < k * mx[pi, 5])
            sup5 = (pc == 5) & (mx[pi, 1] >= t) & (ps < k * mx[pi, 1])
            keep = ~(sup1 | sup5)
            ap = score_filtered(z, keep)
            results.append((ap.mean()*100, f"1<->5 t={t} k={k}", ap))
    # Rule C: soft score penalty instead of hard drop (factor on scores)
    for factor in [0.2, 0.4, 0.6, 0.8]:
        # scale scores of class 1 when mx5 > factor*mx1 (and vice versa) then re-rank? post-NMS score scaling only changes rank
        pass

    base_m = base_ap.mean()*100
    results.sort(key=lambda x: -x[0])
    print(f"Baseline per-cls AP: {[round(x*100,2) for x in base_ap.mean(1)]}")
    for m, desc, ap in results[:8]:
        print(f"{m:.4f}% (delta {m-base_m:+.4f}) | {desc} | per-cls AP: {[round(x*100,2) for x in ap.mean(1)]}")


if __name__ == "__main__":
    run(ROOT / "submission_tta/u6_s2_092/onnx_val.npz", "U6-TTA (52.65%)")
    run(ROOT / "runs/obb_v10_night/verified_lowlr_soup05/candidate/onnx_val.npz", "C0 night best (51.88%)")
