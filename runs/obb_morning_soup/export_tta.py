"""Export single-file ONNX with horizontal-flip symmetry TTA (2<->3 class swap, s2 score scaling) inside the graph.

Input: 1x3x640x640 fp32. Output: (1, 11, 8400) raw candidates (NO NMS inside).
Branch 1 = original image (top-4200 candidates by max class score).
Branch 2 = horizontally flipped image, unflipped cx/angle, cls2<->cls3 score channels swapped, scores scaled by s2 (top-4200).
Concatenated to (1, 11, 8400). Only standard opset-17 ops; weights shared between branches.
"""
import argparse, hashlib, json, math, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

class OBBFlipTTA(nn.Module):
    def __init__(self, model, s2=0.92, k=4200):
        super().__init__()
        self.model = model
        self.s2 = float(s2)
        self.k = int(k)

    def _fwd(self, x):
        o = self.model(x)
        if isinstance(o, tuple):
            o = o[0]
        return o

    def forward(self, x):
        o1 = self._fwd(x)
        o2 = self._fwd(torch.flip(x, dims=[3]))
        # channels: 0..3 cx,cy,w,h | 4..9 cls0..cls5 | 10 angle
        o2u = torch.cat([
            640.0 - o2[:, 0:1, :], o2[:, 1:2, :], o2[:, 2:3, :], o2[:, 3:4, :],
            o2[:, 4:5, :] * self.s2, o2[:, 5:6, :] * self.s2,
            o2[:, 7:8, :] * self.s2, o2[:, 6:7, :] * self.s2,
            o2[:, 8:9, :] * self.s2, o2[:, 9:10, :] * self.s2,
            math.pi - o2[:, 10:11, :],
        ], dim=1)
        mx1 = o1[:, 4:10, :].amax(dim=1)
        mx2 = o2u[:, 4:10, :].amax(dim=1)
        idx1 = torch.topk(mx1, self.k, dim=1, largest=True, sorted=False)[1]
        idx2 = torch.topk(mx2, self.k, dim=1, largest=True, sorted=False)[1]
        g1 = torch.gather(o1, 2, idx1.unsqueeze(1).expand(-1, 11, -1))
        g2 = torch.gather(o2u, 2, idx2.unsqueeze(1).expand(-1, 11, -1))
        return torch.cat([g1, g2], dim=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--s2', type=float, default=0.92)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ref-meta', default=str(ROOT / 'submission_final/u6_520712/model.onnx'))
    a = ap.parse_args()

    w = Path(a.weights).resolve()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / 'model.onnx'

    t0 = time.time()
    ck = torch.load(w, map_location='cpu', weights_only=False)
    m = ck.get('model') or ck.get('ema')
    m = m.eval().float()
    from ultralytics.nn.modules.head import Detect
    for mod in m.modules():
        if isinstance(mod, Detect):
            mod.dynamic = False
            mod.export = True
            mod.format = 'onnx'
            mod.max_det = 300
            mod.xyxy = False

    wrapper = OBBFlipTTA(m, s2=a.s2, k=4200).eval()
    dummy = torch.zeros(1, 3, 640, 640, dtype=torch.float32)
    tmp_onnx = out_dir / '_raw_tta.onnx'
    print(f"Exporting TTA wrapper (s2={a.s2}) from {w} ...", flush=True)
    torch.onnx.export(wrapper, dummy, str(tmp_onnx), input_names=['images'], output_names=['output0'],
                      opset_version=17, do_constant_folding=True, dynamic_axes=None)
    model_onnx = onnx.load(str(tmp_onnx))
    # Copy exact Ultralytics metadata_props from verified reference
    ref_onnx = onnx.load(a.ref_meta)
    del model_onnx.metadata_props[:]
    for p in ref_onnx.metadata_props:
        mp = model_onnx.metadata_props.add()
        mp.key, mp.value = p.key, p.value
    # opset 17 checker
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, str(onnx_path))
    tmp_onnx.unlink(missing_ok=True)
    ops_used = sorted({n.op_type for n in model_onnx.graph.node})
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s. Ops: {ops_used}", flush=True)

    # 16-item check
    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/verify_onnx.py'), '--model', str(onnx_path)],
                       capture_output=True, text=True, env=dict(__import__('os').environ, YOLO_CONFIG_DIR='/tmp/yolo_cfg_soup'))
    (out_dir / 'format_check.log').write_text(r.stdout + '\n' + r.stderr)
    print(r.stdout[-1200:], flush=True)
    if '[结论] 全部 16 项通过' not in r.stdout:
        raise RuntimeError('verify_onnx failed!')

    # Official ONNX inference & polygon eval (same protocol as evaluate.py)
    from ultralytics import YOLO
    yolo = YOLO(str(onnx_path), task='obb')
    assert [yolo.names[i] for i in range(6)] == ev.NAMES
    images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
    targets, gt, split_sha = ev.load_gt(images, ROOT / 'runs/obb_v8_probes/data/labels/val')
    cls_ids, scores, image_ids, matched = [], [], [], []
    p_img, p_cls, p_score, p_poly = [], [], [], []
    t1 = time.time()
    for index, image in enumerate(images):
        pred = yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                            max_det=300, device='cpu', half=False, rect=False, augment=False, verbose=False, save=False)[0]
        obb = pred.obb
        polygons = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
        confs = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)
        for cls in range(6):
            idx = np.flatnonzero(classes == cls)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if not len(idx):
                continue
            matched.extend(ev.match_boxes(gt[index][cls], [cv2.convexHull(polygons[i]) for i in idx]))
            scores.extend(confs[idx])
            cls_ids.extend([cls] * len(idx))
            image_ids.extend([index] * len(idx))
            for i in idx:
                p_img.append(index); p_cls.append(cls); p_score.append(confs[i]); p_poly.append(polygons[i].reshape(4, 2))
    print(f"ONNX 100-img inference finished in {time.time()-t1:.1f}s ({(time.time()-t1)/100*1000:.1f} ms/img)", flush=True)
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    g_img, g_cls, g_poly = ev._pack_polys(gt)
    npz_path = out_dir / 'onnx_val.npz'
    np.savez(npz_path, targets=targets, cls=np.asarray(cls_ids, int), score=np.asarray(scores),
             image=np.asarray(image_ids, int), hit=hit, files=np.asarray([p.name for p in images]),
             split_sha256=split_sha, weight_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
             ultralytics=np.asarray(str(onnx_path)), labels_dir=np.asarray(str(ROOT / 'runs/obb_v8_probes/data/labels/val')),
             g_img=g_img, g_cls=g_cls, g_poly=g_poly,
             p_img=np.asarray(p_img, int), p_cls=np.asarray(p_cls, int),
             p_score=np.asarray(p_score), p_poly=np.asarray(p_poly, np.float32).reshape(-1, 4, 2))
    a_npz = np.load(npz_path)
    ap_mat = ev.Scorer(a_npz).ap(np.ones(100, int))
    val_report = ev.report(ap_mat)

    base_npz = ROOT / 'runs/obb_v10_night/verified_lowlr_soup05/candidate/onnx_val.npz'
    b_npz = np.load(base_npz)
    sc_base = ev.Scorer(b_npz)
    stability = []
    for k in range(5):
        mult = np.where(np.arange(100) % 5 == k, 1.0, 0.15)
        ca = ev.Scorer(a_npz).ap(mult)
        cb = sc_base.ap(mult)
        stability.append({'fold': k, 'cand': float(ca.mean()), 'base': float(cb.mean()), 'diff': float(ca.mean() - cb.mean())})

    zip_path = out_dir / 'submission.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(onnx_path, arcname='model.onnx')
    with zipfile.ZipFile(zip_path) as z:
        assert z.namelist() == ['model.onnx'] and z.testzip() is None

    summary = dict(weights=str(w), s2=a.s2,
                   onnx_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                   zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                   zip_bytes=zip_path.stat().st_size, validation=val_report,
                   block_stability_vs_lowlr_soup05=stability, ops_used=ops_used)
    (out_dir / 'verification.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(
        map50_95=round(val_report['polygon_mAP50_95'] * 100, 4),
        map50=round(val_report['polygon_mAP50'] * 100, 4),
        classes={k: round(v['AP50_95'] * 100, 2) for k, v in val_report['classes'].items()},
        block_diffs_vs_C0=[round(x['diff'] * 100, 2) for x in stability],
        zip=str(zip_path), zip_mb=round(zip_path.stat().st_size / 1e6, 2),
        zip_sha256=summary['zip_sha256'],
    ), ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
