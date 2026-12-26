"""Export a baseline and candidate to private output directories and compare their ONNX results.

.venv/bin/python runs/obb_v4/polygon_eval/export_check.py CANDIDATE.pt NEW_OUTPUT_DIR
Writes one ready-to-upload zip for the candidate. It does not upload it.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/bs1-yolo")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bs1-mpl")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from evaluate import ROOT, Scorer, compare, predict, report

FORBIDDEN = {
    "NonMaxSuppression", "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
    "MatMulInteger", "ConvInteger",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_graph(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    if [output.name for output in model.graph.output] != ["output0"]:
        raise ValueError("Expected exactly one raw OBB output named output0")
    ops = {n.op_type for n in model.graph.node}
    bad = {op for op in ops if op in FORBIDDEN or op.startswith("QLinear")}
    if bad or any(node.domain not in ("", "ai.onnx") for node in model.graph.node):
        raise ValueError(f"Unexpected ONNX operator or domain: {bad}")
    if model.functions:
        raise ValueError("Export contains local function definitions")
    if path.stat().st_size > 300_000_000:
        raise ValueError("Export exceeds 300 MB")
    return {"onnx_bytes": path.stat().st_size, "onnx_sha256": digest(path),
            "ops_count": len(model.graph.node), "op_types": sorted(ops)}


def real_image_check(model_path, onnx_path):
    native = YOLO(str(model_path), task="obb").model.float().eval()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=session_options,
                                   providers=["CPUExecutionProvider"])
    boxes = 0.0
    scores = 0.0
    angles = 0.0
    letterbox = LetterBox(new_shape=(640, 640), auto=False, stride=32)
    images = sorted((ROOT / "data/images/val").glob("*.bmp"))
    selected = [images[i] for i in np.linspace(0, len(images)-1, 8, dtype=int)]
    for path in selected:
        bgr = cv2.imread(str(path))
        rgb = letterbox(image=bgr)[:, :, ::-1]
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(np.float32) / 255
        with torch.inference_mode():
            native_output = native(torch.from_numpy(x))[0].numpy()
        onnx_output = session.run(["output0"], {"images": x})[0]
        if native_output.shape != (1, 11, 8400) or onnx_output.shape != native_output.shape:
            raise ValueError("Unexpected output tensor at parity check")
        delta = np.abs(native_output - onnx_output)
        if not np.all(np.isfinite(delta)):
            raise ValueError("Non-finite output")
        boxes = max(boxes, float(delta[:, :4, :].max()))
        scores = max(scores, float(delta[:, 4:10, :].max()))
        angles = max(angles, float(delta[:, 10:, :].max()))
    limits = {"box_px": .02, "score": .0001, "angle_rad": .0001}
    if boxes > limits["box_px"] or scores > limits["score"] or angles > limits["angle_rad"]:
        raise ValueError(f"PyTorch/ONNX mismatch: box={boxes}, score={scores}, angle={angles}")
    return {"real_images": [p.name for p in selected], "input_shape": [1, 3, 640, 640],
            "max_abs_box_px": boxes, "max_abs_class_score": scores, "max_abs_angle_rad": angles,
            "tolerances": limits}


def build_artifacts(weights, work, labels_dir):
    work.mkdir()
    print(f"Exporting {weights} in {work}", flush=True)
    with TemporaryDirectory(dir=work) as tmp:
        staging_pt = Path(tmp) / "model.pt"
        shutil.copyfile(weights, staging_pt)
        model = YOLO(str(staging_pt), task="obb")
        exported = model.export(format="onnx", imgsz=640, batch=1, opset=17, dynamic=False,
                                simplify=True, half=False, int8=False, nms=False, device="cpu")
        model_path = work / "model.onnx"
        shutil.copyfile(exported, model_path)
    with (work / "format_check.log").open("w") as log:
        subprocess.run([sys.executable, str(ROOT / "scripts/verify_onnx.py"), "--model", str(model_path)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    result = {"weights": str(weights), "weights_sha256": digest(weights), **check_graph(model_path),
              "raw_output_parity": real_image_check(weights, model_path)}
    archive = predict(model_path, work / "onnx_val.npz", labels_dir=labels_dir)
    val = Scorer(archive).ap(np.ones(len(archive["files"]), dtype=int))
    result["validation"] = report(val)
    result["dataset_sha256"] = str(archive["split_sha256"])
    (work / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/obb_v2_no_dark/weights/best.pt")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--labels-dir", type=Path, default=ROOT / "data/labels_v2/val")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    archives = []
    for role, weights in (("baseline", args.baseline), ("candidate", args.candidate)):
        with (out / f"{role}.log").open("w") as log, redirect_stdout(log):
            archives.append(build_artifacts(weights.resolve(strict=True), out / role, args.labels_dir))
    delta = compare(*archives, args.samples, args.seed)
    delta["ultralytics_version"] = ultralytics.__version__
    delta["onnxruntime_version"] = ort.__version__
    package = out / "candidate" / "submission.zip"
    with zipfile.ZipFile(package, "x", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "candidate/model.onnx", arcname="model.onnx")
    with zipfile.ZipFile(package) as z:
        if z.namelist() != ["model.onnx"] or z.testzip() is not None:
            raise ValueError("Unexpected ZIP contents or CRC")
        if hashlib.sha256(z.read("model.onnx")).hexdigest() != digest(out / "candidate/model.onnx"):
            raise ValueError("Packaged ONNX changed")
    delta["candidate_zip_sha256"] = digest(package)
    (out / "compare.json").write_text(json.dumps(delta, indent=2) + "\n")
    print(json.dumps(delta, indent=2))


if __name__ == "__main__":
    main()
