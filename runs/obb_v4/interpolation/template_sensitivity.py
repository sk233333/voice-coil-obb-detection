"""Post-hoc report using fixed predictions, exact original class and unordered corners."""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

work = Path(__file__).resolve().parent
root = work.parents[2]
evaldir = work.parent / "polygon_eval"
spec = importlib.util.spec_from_file_location("polygon_eval", evaldir / "evaluate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def signatures(path):
    for line in path.read_text().splitlines():
        cls, *values = line.split()
        if cls not in {"2", "3"}:
            continue
        # Preserve all provided digits; compare independent of corner order.
        corners = sorted(zip(map(float, values[::2]), map(float, values[1::2])))
        yield (int(cls), *corners)


train = {sig for p in (root / "data/labels_v2/train").glob("*.txt") for sig in signatures(p)}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--candidate", type=Path, default=work / "val.npz")
parser.add_argument("--output", type=Path, default=work / "template_sensitivity.json")
args = parser.parse_args()
archives = [np.load(p) for p in (evaldir / "v2_best.npz", args.candidate)]
assert np.array_equal(archives[0]["files"], archives[1]["files"])
assert archives[0]["split_sha256"] == archives[1]["split_sha256"]
scorers = [module.Scorer(a) for a in archives]
hits = []
for name in archives[0]["files"]:
    labels = root / "data/labels_v2/val" / (Path(name).stem + ".txt")
    hits.append([sig[0] for sig in signatures(labels) if sig in train])

def per_class(scorer, weights, cls):
    if not weights @ scorer.targets[:, cls]:
        return None
    single = object.__new__(module.Scorer)
    single.targets = scorer.targets[:, cls:cls + 1]
    single.rows = [scorer.rows[cls]]
    return single.ap(weights)[0]

types = np.array([bool(v) for v in hits])
output = dict(post_hoc=True, template_definition="Class 2/3 with same class ID and exact four unordered corners present among original training labels",
              template_instances_by_class=dict(Counter(c for v in hits for c in v)), groups={})
for group, mask in (("all",np.ones(len(hits),bool)), ("template_image",types), ("other_images",~types)):
    n = mask.astype(int); t=scorers[0].targets
    group_row = {"images": int(n.sum()), "classes": {}}
    primary_delta = []
    defect_delta = []
    for cls, label in enumerate(module.NAMES):
        rows = [per_class(s,n,cls) for s in scorers]
        row = dict(positive_images=int(n @ (t[:,cls]>0)), gt_boxes=int(n @ t[:,cls]))
        if rows[0] is not None:
            row.update(baseline_AP50=float(rows[0][0]), candidate_AP50=float(rows[1][0]),
                       baseline_AP50_95=float(rows[0].mean()), candidate_AP50_95=float(rows[1].mean()),
                       change_AP50=float((rows[1]-rows[0])[0]), change_AP50_95=float((rows[1]-rows[0]).mean()))
            primary_delta.append(row['change_AP50_95'])
            if cls>0: defect_delta.append(row['change_AP50_95'])
        group_row["classes"][label]=row
    group_row["six_class_delta_mAP50_95"]=float(np.mean(primary_delta)) if len(primary_delta)==6 else None
    group_row["five_defect_delta_mAP50_95"]=float(np.mean(defect_delta)) if len(defect_delta)==5 else None
    if group == "other_images":
        selected_ids = np.flatnonzero(mask)
        rng = np.random.default_rng(17)
        samples = []
        for _ in range(2000):
            drawn = rng.choice(selected_ids, size=len(selected_ids), replace=True)
            weights = np.bincount(drawn, minlength=len(hits))
            base, new = [s.ap(weights) for s in scorers]
            if base is not None and new is not None:
                samples.append((new - base).mean())
        group_row["paired_image_95pct"] = np.percentile(samples,[2.5,97.5]).tolist()
        group_row["bootstrap_resamples_used"] = len(samples)
    output["groups"][group]=group_row
args.output.write_text(json.dumps(output, indent=2)+'\n')
for group,g in output['groups'].items():
    print(group, g['images'],g['six_class_delta_mAP50_95'],g['five_defect_delta_mAP50_95'])
    for name,r in g['classes'].items():
        print(name, r['positive_images'],r['gt_boxes'],[round(r[k]*100,2) if k in r else None for k in ['baseline_AP50','candidate_AP50','baseline_AP50_95','candidate_AP50_95']])
