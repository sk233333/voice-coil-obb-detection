"""Export per-class expert candidate ensemble (with per-branch multi-view/scale TTA) to ONE ONNX.

Graph structure (pure standard opset-17, no NMS inside, output exactly (1, 11, 8400)):
- For each unique (model_key, branch_key) used across classes, run shared backbone+head once on
  (optionally bilinear-resized and/or horizontally flipped) input.
- Map decoded cx,cy,w,h back to 640 letterbox coordinates; for horizontal flip use angle' = pi - theta
  and swap cls2 <-> cls3 score channels.
- For each class term (branch_key, weight, quota): TopK(quota) by max class score of the branch, Gather columns,
  multiply channels by constant vector [1,1,1,1, s0..s5 with only target class = weight, 1] (single Mul).
- Concat all terms' columns, pad with zeros to exactly 8400 columns.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

MODEL_PATHS = {
    'u6': str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'),
    'c0': str(ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'),
    's2': str(ROOT / 'runs/obb_v10_night/refine_n_transfer_01/weights/epoch4.pt'),
    's3': str(ROOT / 'runs/obb_v10_night/refine_mirror_n_17/weights/epoch8.pt'),
    's4': str(ROOT / 'runs/obb_v10_night/rare_rotate/refine_from51/weights/epoch1.pt'),
}

# branch_key format used in search: '<model>:<view>' where view in
# orig | h | v | hv | s512 | s576 | s704 | s768 | s576_h | s704_h
def parse_branch(ck):
    mk, view = ck.split(':')
    R, flip = 640, 'none'
    if view.startswith('s'):
        parts = view[1:].split('_')
        R = int(parts[0])
        if len(parts) > 1:
            flip = parts[1]
    elif view in ('orig', 'h', 'v', 'hv'):
        flip = 'none' if view == 'orig' else view
    else:
        raise ValueError(f'Unknown view {view}')
    return mk, R, flip

class MoEEnsembleONNX(nn.Module):
    def __init__(self, models, terms, total_cols=8400):
        """terms: list of (branch_key, cls_idx, weight, quota)."""
        super().__init__()
        self.mnames = nn.ModuleList([models[k] for k in sorted({t[0].split(':')[0] for t in terms})])
        self.mkeys = sorted({t[0].split(':')[0] for t in terms})
        self.terms = terms
        self.total_cols = total_cols
        self.unique_branches = sorted({t[0] for t in terms})

    def _fwd(self, m, x):
        o = m(x)
        return o[0] if isinstance(o, tuple) else o

    def forward(self, x):
        # cache per (model_key, R, flip) -> mapped raw tensor
        mapped = {}
        for ck in self.unique_branches:
            mk, R, flip = parse_branch(ck)
            m = self.mnames[self.mkeys.index(mk)]
            inp = F.interpolate(x, size=(R, R), mode='bilinear', align_corners=False) if R != 640 else x
            if flip in ('h', 'hv'):
                inp = torch.flip(inp, dims=[3])
            if flip in ('v', 'hv'):
                inp = torch.flip(inp, dims=[2])
            o = self._fwd(m, inp)  # (1, 11, N)
            scale = 640.0 / R
            cx, cy, w, h = o[:, 0:1] * scale, o[:, 1:2] * scale, o[:, 2:3] * scale, o[:, 3:4] * scale
            sc = o[:, 4:10]
            ang = o[:, 10:11]
            if flip in ('h', 'hv'):
                cx = (float(R) - o[:, 0:1]) * scale
                ang = math.pi - ang
                sc = torch.cat([sc[:, 0:2], sc[:, 3:4], sc[:, 2:3], sc[:, 4:6]], dim=1)
            if flip == 'v':
                cy = (float(R) - o[:, 1:2]) * scale
                ang = -ang
            if flip == 'hv':
                ang = o[:, 10:11]
            mapped[ck] = torch.cat([cx, cy, w, h, sc, ang], dim=1)  # (1, 11, N)

        parts = []
        for ck, c, weight, quota in self.terms:
            raw = mapped[ck]
            mx = raw[:, 4:10].amax(dim=1)  # (1, N)
            idx = torch.topk(mx, int(quota), dim=1, largest=True, sorted=True)[1]
            sel = torch.gather(raw, 2, idx.unsqueeze(1).expand(-1, 11, -1))
            vec = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            vec[4 + c] = float(weight)
            v = torch.tensor(vec, dtype=torch.float32).view(1, 11, 1)
            parts.append(sel * v)
        used = sum(t[3] for t in self.terms)
        assert used <= self.total_cols, f'{used} > {self.total_cols}'
        cat = torch.cat(parts, dim=2)
        if used < self.total_cols:
            pad = torch.zeros((1, 11, self.total_cols - used), dtype=torch.float32)
            cat = torch.cat([cat, pad], dim=2)
        return cat

def load_ul_model(wpath):
    ck = torch.load(wpath, map_location='cpu', weights_only=False)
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
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec-json', required=True, help='JSON dict {"0": [["ck", w, q],...], ...}')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ref-meta', default=str(ROOT / 'submission_final/u6_520712/model.onnx'))
    ap.add_argument('--extra-models', default='', help='JSON file or inline JSON dict mapping model_key -> pt path')
    a = ap.parse_args()

    if a.extra_models:
        em_path = Path(a.extra_models)
        extra = json.loads(em_path.read_text()) if em_path.exists() else json.loads(a.extra_models)
        MODEL_PATHS.update(extra)

    raw_spec = json.loads(Path(a.spec_json).read_text())
    terms = []
    for c_str, lst in raw_spec.items():
        c = int(c_str)
        for ck, w, q in lst:
            terms.append((ck, c, float(w), int(q)))
    used = sum(t[3] for t in terms)
    print(f'Total terms={len(terms)}, used columns={used}/8400, unique branches={len({t[0] for t in terms})}')

    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / 'model.onnx'

    t0 = time.time()
    mkeys = sorted({t[0].split(':')[0] for t in terms})
    models = {mk: load_ul_model(MODEL_PATHS[mk]) for mk in mkeys}
    wrapper = MoEEnsembleONNX(models, terms).eval()
    dummy = torch.zeros(1, 3, 640, 640, dtype=torch.float32)
    tmp_onnx = out_dir / '_raw_moe.onnx'
    torch.onnx.export(wrapper, dummy, str(tmp_onnx), input_names=['images'], output_names=['output0'],
                      opset_version=17, do_constant_folding=True, dynamic_axes=None)
    model_onnx = onnx.load(str(tmp_onnx))
    ref_onnx = onnx.load(a.ref_meta)
    del model_onnx.metadata_props[:]
    for p in ref_onnx.metadata_props:
        mp = model_onnx.metadata_props.add()
        mp.key, mp.value = p.key, p.value
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, str(onnx_path))
    tmp_onnx.unlink(missing_ok=True)
    ops_used = sorted({n.op_type for n in model_onnx.graph.node})
    print(f'Exported {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s. Ops: {ops_used}', flush=True)

    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/verify_onnx.py'), '--model', str(onnx_path)],
                       capture_output=True, text=True, env=dict(os.environ, YOLO_CONFIG_DIR='/tmp/yolo_cfg_moe'))
    (out_dir / 'format_check.log').write_text(r.stdout + '\n' + r.stderr)
    print(r.stdout[-1400:], flush=True)
    if '[结论] 全部 16 项通过' not in r.stdout:
        raise RuntimeError('verify_onnx failed!')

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
    print(f'ONNX 100-img inference finished in {time.time()-t1:.1f}s ({(time.time()-t1)/100*1000:.1f} ms/img)', flush=True)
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
    prev_tta = np.load(ROOT / 'submission_tta/u6_s2_092/onnx_val.npz')
    sc_prev = ev.Scorer(prev_tta)
    stability, vs_prev = [], []
    for k in range(5):
        mult = np.where(np.arange(100) % 5 == k, 1.0, 0.15)
        ca = ev.Scorer(a_npz).ap(mult)
        stability.append({'fold': k, 'cand': float(ca.mean()), 'base': float(sc_base.ap(mult).mean()), 'diff': float(ca.mean() - sc_base.ap(mult).mean())})
        vs_prev.append(round(float((ca.mean() - sc_prev.ap(mult).mean()) * 100), 3))

    zip_path = out_dir / 'submission.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(onnx_path, arcname='model.onnx')
    with zipfile.ZipFile(zip_path) as z:
        assert z.namelist() == ['model.onnx'] and z.testzip() is None

    summary = dict(spec=raw_spec, terms=terms, used_columns=used,
                   onnx_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                   zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                   zip_bytes=zip_path.stat().st_size, validation=val_report,
                   block_stability_vs_lowlr_soup05=stability, block_diffs_vs_52_65_pct=vs_prev, ops_used=ops_used)
    (out_dir / 'verification.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(
        map50_95=round(val_report['polygon_mAP50_95'] * 100, 4),
        map50=round(val_report['polygon_mAP50'] * 100, 4),
        classes={k: round(v['AP50_95'] * 100, 2) for k, v in val_report['classes'].items()},
        block_diffs_vs_C0=[round(x['diff'] * 100, 2) for x in stability],
        block_diffs_vs_52_65=vs_prev,
        zip=str(zip_path), zip_mb=round(zip_path.stat().st_size / 1e6, 2),
        zip_sha256=summary['zip_sha256'],
    ), ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
