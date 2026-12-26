"""Export a candidate .pt to official-format ONNX, run 16-item format check, full 100-img ONNX polygon eval, and zip it."""
import argparse, hashlib, json, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

w = Path(a.weights).resolve()
out_dir = Path(a.out).resolve()
out_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print(f"[1/5] Exporting {w} ...", flush=True)
model = YOLO(str(w), task='obb')
exported = Path(model.export(format='onnx', imgsz=640, batch=1, opset=17, dynamic=False, simplify=True, half=False))
onnx_path = out_dir / 'model.onnx'
if exported.resolve() != onnx_path:
    shutil.copyfile(exported, onnx_path)
    if exported.parent.name == 'weights':
        exported.unlink()
print(f"Exported in {time.time()-t0:.1f}s: {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)", flush=True)

print("[2/5] Running 16-item format self-check ...", flush=True)
r = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/verify_onnx.py'), '--model', str(onnx_path)],
                   capture_output=True, text=True, env=dict(__import__("os").environ, YOLO_CONFIG_DIR="/tmp/yolo_cfg_soup"))
(out_dir / 'format_check.log').write_text(r.stdout + '\n' + r.stderr)
print(r.stdout[-600:], flush=True)
if '[结论] 全部 16 项通过' not in r.stdout:
    raise RuntimeError('verify_onnx failed, see format_check.log')

print("[3/5] Full 100-image ONNX inference with official params ...", flush=True)
yolo = YOLO(str(onnx_path), task='obb')
names = [yolo.names[i] for i in range(len(yolo.names))]
assert names == ev.NAMES, names
images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
targets, gt, split_sha = ev.load_gt(images, ROOT / 'runs/obb_v8_probes/data/labels/val')
cls_ids, scores, image_ids, matched = [], [], [], []
p_img, p_cls, p_score, p_poly = [], [], [], []
t1 = time.time()
for index, image in enumerate(images):
    pred = yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                        max_det=300, device='cpu', half=False, rect=False,
                        augment=False, verbose=False, save=False)[0]
    obb = pred.obb
    polys = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
    confs = obb.conf.cpu().numpy()
    clss = obb.cls.cpu().numpy().astype(int)
    for cls in range(len(names)):
        idx = np.flatnonzero(clss == cls)
        idx = idx[np.argsort(-confs[idx], kind='stable')]
        if not len(idx): continue
        matched.extend(ev.match_boxes(gt[index][cls], [cv2.convexHull(polys[i]) for i in idx]))
        scores.extend(confs[idx])
        cls_ids.extend([cls] * len(idx))
        image_ids.extend([index] * len(idx))
        for i in idx:
            p_img.append(index); p_cls.append(cls); p_score.append(confs[i]); p_poly.append(polys[i].reshape(4, 2))
hit = np.asarray(matched, bool).reshape(-1, 10)
g_img, g_cls, g_poly = ev._pack_polys(gt)
npz_path = out_dir / 'onnx_val.npz'
np.savez(npz_path, targets=targets, cls=np.asarray(cls_ids, int), score=np.asarray(scores),
         image=np.asarray(image_ids, int), hit=hit, files=np.asarray([p.name for p in images]),
         split_sha256=split_sha, weight_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),
         ultralytics='onnxruntime', labels_dir=np.asarray(str(ROOT / 'runs/obb_v8_probes/data/labels/val')),
         g_img=g_img, g_cls=g_cls, g_poly=g_poly,
         p_img=np.asarray(p_img, int), p_cls=np.asarray(p_cls, int),
         p_score=np.asarray(p_score), p_poly=np.asarray(p_poly, np.float32).reshape(-1, 4, 2))
print(f"ONNX 100-img inference done in {time.time()-t1:.1f}s", flush=True)

a_npz = np.load(npz_path)
ap_mat = ev.Scorer(a_npz).ap(np.ones(100, int))
val_report = ev.report(ap_mat)

# Compare against champion lowlr_soup05 baseline archive
base_npz = ROOT / 'runs/obb_v10_night/verified_lowlr_soup05/candidate/onnx_val.npz'
b_npz = np.load(base_npz)
cmp = ev.compare(b_npz, a_npz, 2000, 17)

# 5-block stability (interleaved mod-5 weights smooth to avoid zero GT)
stability = []
sc_base = ev.Scorer(b_npz)
for k in range(5):
    mult = np.where(np.arange(100) % 5 == k, 1.0, 0.15)
    ca = ap_mat if k == -1 else ev.Scorer(a_npz).ap(mult)
    cb = sc_base.ap(mult)
    stability.append({'fold': k, 'cand': float(ca.mean()), 'base': float(cb.mean()), 'diff': float(ca.mean() - cb.mean())})

print("[4/5] Packing submission.zip ...", flush=True)
zip_path = out_dir / 'submission.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(onnx_path, arcname='model.onnx')
with zipfile.ZipFile(zip_path) as z:
    assert z.namelist() == ['model.onnx'] and z.testzip() is None

summary = dict(weights=str(w), weights_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),
               onnx_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
               zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
               zip_bytes=zip_path.stat().st_size, validation=val_report,
               compare_vs_lowlr_soup05=cmp, block_stability_vs_lowlr_soup05=stability,
               total_seconds=round(time.time() - t0, 1))
(out_dir / 'verification.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(dict(map50_95=val_report['polygon_mAP50_95'], map50=val_report['polygon_mAP50'],
                      classes={k: round(v['AP50_95']*100, 2) for k, v in val_report['classes'].items()},
                      block_diffs=[round(x['diff']*100, 2) for x in stability],
                      zip=str(zip_path)), ensure_ascii=False, indent=2), flush=True)
