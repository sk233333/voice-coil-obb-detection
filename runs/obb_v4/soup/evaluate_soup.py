"""Evaluate the prespecified equal-weight soup with the same 100-image val set as v3."""
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCES = [
    ROOT / "runs" / run / "weights/best.pt"
    for run in ("obb_v2_no_dark", "obb_v3_a_crop", "obb_v3_b_full")
]


def main():
    torch.set_num_threads(4)
    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in SOURCES]
    first = checkpoints[0]
    assert all(ckpt.get("ema") is None for ckpt in checkpoints)
    models = [ckpt["model"].float().eval() for ckpt in checkpoints]
    assert all(model.names == models[0].names and model.yaml == models[0].yaml for model in models)
    states = [model.state_dict() for model in models]
    assert all(state.keys() == states[0].keys() for state in states)
    counts = dict(float_tensors=0, bn_running_tensors=0, identical_integer_buffers=0)
    averaged = {}
    for key, value in states[0].items():
        values = [state[key] for state in states]
        assert all(x.shape == value.shape and x.dtype == value.dtype for x in values)
        if value.is_floating_point():
            assert all(torch.isfinite(x).all() for x in values)
            averaged[key] = torch.stack(values).mean(0)
            counts["float_tensors"] += 1
            if key.endswith(("running_mean", "running_var")):
                counts["bn_running_tensors"] += 1
            if key.endswith("running_var"):
                assert (averaged[key] >= 0).all()
        else:
            assert all(torch.equal(x, value) for x in values), f"nonidentical integer buffer: {key}"
            averaged[key] = value.clone()
            counts["identical_integer_buffers"] += 1

    model = models[0]
    model.load_state_dict(averaged, strict=True)
    ckpt = {key: first[key] for key in ("version", "license", "docs", "train_args")}
    ckpt.update(model=model, ema=None, optimizer=None, epoch=-1,
                soup_sources=[str(p.relative_to(ROOT)) for p in SOURCES])
    dest = OUT / "best.pt"
    torch.save(ckpt, dest)
    reloaded = YOLO(str(dest))
    state = reloaded.model.state_dict()
    assert state.keys() == averaged.keys() and all(torch.equal(state[k], avg) for k, avg in averaged.items())
    print("Verified exact reload of all averaged parameters, BN statistics, and integer buffers", counts, flush=True)
    metrics = reloaded.val(data=str(ROOT / "data_clean_v2_no_dark.yaml"), imgsz=640,
                           device="cpu", batch=8, workers=0, plots=False, verbose=True,
                           project=str(OUT), name="val", exist_ok=True)
    result = {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "classes": {
            str(cls): dict(zip(("precision", "recall", "AP50", "AP50-95"),
                               map(float, metrics.class_result(index))))
            for index, cls in enumerate(metrics.ap_class_index)
        },
        "images": sum(1 for _ in (ROOT / "data_clean_v2/images/val").glob("*.bmp")),
        "instances": int(sum(metrics.nt_per_class)),
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        "weights_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "weights_verified": counts,
    }
    assert result["images"] == 100 and result["instances"] == 116
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
