"""Standard native YOLO11-OBB ONNX export + 16-check + official ONNX Runtime val + zip."""
import sys, shutil, subprocess, zipfile, hashlib, argparse, json
from pathlib import Path
import numpy as np, cv2

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pt', required=True)
    ap.add_argument('--outdir', required=True)
    a = ap.parse_args()
    src = Path(a.pt).resolve()
    outdir = Path(a.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    y = YOLO(str(src), task='obb')
    p = y.export(format='onnx', imgsz=640, opset=17, dynamic=False, half=False, simplify=True, device='cpu', verbose=False)
    dst = outdir / 'model.onnx'
    shutil.copy2(str(p), dst)
    print('Exported', dst, dst.stat().st_size, flush=True)

    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/verify_onnx.py'), '--model', str(dst)],
                       capture_output=True, text=True)
    (outdir / 'format_check.log').write_text(r.stdout + '\n' + r.stderr)
    print(r.stdout[-800:], flush=True)
    passed = '[结论] 全部 16 项通过' in r.stdout

    # Official ONNX Runtime evaluation on the exported ONNX
    y_onnx = YOLO(str(dst), task='obb')
    images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
    labels_dir = ROOT / 'runs/obb_v8_probes/data/labels/val'
    targets, gt, split_sha = ev.load_gt(images, labels_dir)
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index, image in enumerate(images):
        pred = y_onnx.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300,
                              device='cpu', half=False, rect=False, augment=False, verbose=False, save=False)[0].obb
        polys = pred.xyxyxyxy.cpu().numpy().astype(np.float32)
        confs = pred.conf.cpu().numpy()
        clss = pred.cls.cpu().numpy().astype(int)
        for c in range(6):
            idx = np.flatnonzero(clss == c)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist())
                cls_ids.extend([c]*len(idx))
                image_ids.extend([index]*len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10)
    np.savez(outdir / 'onnx_val.npz', targets=targets, cls=np.array(cls_ids,int), score=np.array(scores),
             image=np.array(image_ids,int), hit=hit, files=np.array([p.name for p in images]),
             split_sha256=split_sha, weight_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    apm = ev.Scorer(np.load(outdir / 'onnx_val.npz')).ap(np.ones(100, int))
    zip_path = outdir / 'submission.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(dst, arcname='model.onnx')
    res = {
        'pt': str(src), 'onnx': str(dst), 'zip': str(zip_path), 'verify_16_pass': passed,
        'onnx_map50_95': round(float(apm.mean())*100, 4), 'onnx_map50': round(float(apm[:,0].mean())*100, 2),
        'class_ap': [round(float(x)*100, 2) for x in apm.mean(1)],
        'zip_mb': round(zip_path.stat().st_size/1e6, 2),
        'zip_sha256': hashlib.sha256(zip_path.read_bytes()).hexdigest(),
    }
    (outdir / 'native_onnx_report.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
