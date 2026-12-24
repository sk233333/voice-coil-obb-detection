"""Summarize both predetermined, fixed-epoch repeats and one paired diagnostic."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

work = Path(__file__).resolve().parent
v4 = work.parent
spec = importlib.util.spec_from_file_location("polygon_eval", v4 / "polygon_eval/evaluate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
base = np.load(v4 / "polygon_eval/v2_best.npz")
summary = {
    "comparison": "Prespecified six-epoch last checkpoint of seed 83; seed 84 used only as a repeat",
    "model_source": "runs/obb_v2_no_dark/weights/best.pt",
    "polygon_conf": 0.001, "square_probiou_conf": 0.01, "batch_shape": [1, 3, 640, 640],
    "split_sha256": str(base["split_sha256"]),
    "square_probiou_v2": json.loads((v4 / "head/fixed640/v2/metrics.json").read_text()),
    "outcomes": {},
}
for seed, directory, square_name in ((83, work, "native"), (84, work / "seed84", "native84")):
    metrics = json.loads((directory / "vs_v2.json").read_text())
    assert str(base["split_sha256"]) == metrics["split_sha256"]
    fixed = json.loads((directory / "fixed640" / square_name / "metrics.json").read_text())
    per_class = {name: row["AP50_95"] - metrics["baseline"]["classes"][name]["AP50_95"]
                 for name, row in metrics["candidate"]["classes"].items()}
    # The competition score uses all six classes. The following post-hoc
    # diagnostic characterizes how much of its change comes from the normal class.
    scorers = [module.Scorer(base), module.Scorer(np.load(directory / "polygon.npz"))]
    n = len(base["files"])
    rng = np.random.default_rng(17)
    defect_changes = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        left, right = [s.ap(counts) for s in scorers]
        if left is not None and right is not None:
            defect_changes.append((right[1:] - left[1:]).mean())
    summary["outcomes"][str(seed)] = {
        "polygon_mAP50": metrics["candidate"]["polygon_mAP50"],
        "polygon_mAP50_95": metrics["candidate"]["polygon_mAP50_95"],
        "delta_polygon_mAP50_95": metrics["polygon_mAP50_95_delta"],
        "paired_image_bootstrap_95pct": metrics["paired_image_bootstrap_95pct"],
        "per_class_polygon_AP50_95_changes": per_class,
        "posthoc_defect_only_mean_change": np.mean([v for k, v in per_class.items() if k != "Normal_Coil"]),
        "posthoc_defect_only_paired_interval": np.percentile(defect_changes, [2.5, 97.5]).tolist(),
        "square_ProbIoU_mAP50": fixed["mAP50"],
        "square_ProbIoU_mAP50_95": fixed["mAP50-95"],
        "weights_sha256": metrics["candidate_sha256"],
    }
def names(directory):
    with (directory / "sampling.csv").open() as stream:
        return {r["image"] for r in csv.DictReader(stream)}
a,b = names(work),names(work / "seed84")
summary["training_image_counts"] = {"seed83": len(a), "seed84": len(b), "shared": len(a & b)}
(work / "repeats_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
