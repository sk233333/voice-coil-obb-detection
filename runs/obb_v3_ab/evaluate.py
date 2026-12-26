"""Re-evaluate competing checkpoints and inspect class-4 candidates."""
import csv
import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.obb.val import OBBValidator
from ultralytics.utils.metrics import batch_probiou

work = Path(__file__).resolve().parent
root = work.parents[1]


class CoilValidator(OBBValidator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coil_rows = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for si, pred in enumerate(preds):
            target = self._prepare_batch(si, batch)
            boxes = target["bboxes"][target["cls"] == 4]
            if not len(boxes):
                continue
            overlaps = batch_probiou(boxes, pred["bboxes"])
            same_class = pred["cls"] == 4
            confident = pred["conf"] >= 0.05
            for index, overlap in enumerate(overlaps, 1):
                same_match = same_class & confident & (overlap >= 0.5)
                other_match = ~same_class & confident & (overlap >= 0.5)
                if same_match.any():
                    outcome = "matched"
                elif other_match.any():
                    outcome = "overlap_other_class"
                elif (same_class & confident & (overlap >= 0.15)).any():
                    outcome = "loose_same_class_box"
                elif (same_class & (overlap >= 0.5)).any():
                    outcome = "low_confidence_same_class"
                else:
                    outcome = "no_nearby_class4_candidate"

                row = {"image": Path(target["im_file"]).name, "object": index, "outcome": outcome}
                for key, values in (
                    ("same_class_max_probiou", overlap[same_class]),
                    ("same_class_score_at_probiou50", pred["conf"][same_class & (overlap >= 0.5)]),
                ):
                    row[key] = round(float(values.max()), 4) if len(values) else 0.0
                if other_match.any():
                    candidates = torch.where(other_match)[0]
                    best_other = candidates[pred["conf"][candidates].argmax()]
                    row["overlapping_other_class"] = int(pred["cls"][best_other])
                    row["overlapping_other_score"] = round(float(pred["conf"][best_other]), 4)
                self.coil_rows.append(row)

    def finalize_metrics(self):
        super().finalize_metrics()
        assert len(self.coil_rows) == 16
        fields = list(dict.fromkeys(key for row in self.coil_rows for key in row))
        with (self.save_dir / "coil_cases.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.coil_rows)


candidates = {
    "v2_best": root / "runs/obb_v2_no_dark/weights/best.pt",
    "a_best": root / "runs/obb_v3_a_crop/weights/best.pt",
    "a_last": root / "runs/obb_v3_a_crop/weights/last.pt",
    "b_best": root / "runs/obb_v3_b_full/weights/best.pt",
    "b_last": root / "runs/obb_v3_b_full/weights/last.pt",
}
for name in sys.argv[1:]:
    metrics = YOLO(str(candidates[name])).val(
        validator=CoilValidator,
        data=str(root / "data_clean_v2_no_dark.yaml"),
        imgsz=640, device="cpu", batch=8, workers=0, plots=False,
        project=str(work / "val"), name=name, exist_ok=True,
    )
    result = {"mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}
    result["classes"] = {
        str(cls): dict(zip(("precision", "recall", "AP50", "AP50-95"),
                           map(float, metrics.class_result(index))))
        for index, cls in enumerate(metrics.ap_class_index)
    }
    (work / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, result)
