"""Specialist-driven head-wise and per-class output-row merging experiments."""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/yolo_cfg_soup')
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

NIGHT = ROOT / 'runs/obb_v10_night'
CHAMP = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
S3A = str((NIGHT / 'refine_mirror_n_17/weights/epoch8.pt').resolve())
S3B = str((NIGHT / 'refine_mirror_n_29/weights/last.pt').resolve())
S3C = str((NIGHT / 'refine_mirror_n_11/weights/epoch8.pt').resolve())
S4 = str((NIGHT / 'rare_rotate/refine4/weights/epoch1.pt').resolve())
S5 = str((NIGHT / 'refine_n_transfer_01/weights/epoch4.pt').resolve())

_C = {}
def get_sd(p):
    if p not in _C:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = ck.get('model') or ck.get('ema')
        _C[p] = {k: (v.detach().float().clone() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
    return _C[p]

_MODEL = None
def build_linear(combo):
    sds = [get_sd(p) for p, _ in combo]
    tot = sum(w for _, w in combo)
    combo = [(p, w / tot) for p, w in combo]
    out = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            acc = torch.zeros_like(sds[0][k])
            for sd, (_, w) in zip(sds, combo):
                acc.add_(sd[k], alpha=w)
            out[k] = acc
        else:
            out[k] = sds[0][k]
    return out

def build_cv3_only(other, alpha):
    base = build_linear([(CHAMP, 1 - alpha), (other, alpha)])
    champ_sd = get_sd(CHAMP)
    # revert non-cv3 keys to champ
    for k in base:
        if '.cv3.' not in k and 'cv3.' not in k.split('.', 2)[-1] and '.23.cv3' not in k and 'cv3.' not in k:
            pass
        # precise: cv3 keys contain 'cv3.'
        if 'cv3.' not in k:
            base[k] = champ_sd[k].clone() if champ_sd[k].is_floating_point() else champ_sd[k]
    return base

def build_cv2cv4_only(other, alpha):
    base = build_linear([(CHAMP, 1 - alpha), (other, alpha)])
    champ_sd = get_sd(CHAMP)
    for k in base:
        if 'cv2.' not in k and 'cv4.' not in k:
            base[k] = champ_sd[k].clone() if champ_sd[k].is_floating_point() else champ_sd[k]
    return base

def build_row_transplant(replacements):
    """replacements: list of (cls_id, source_path, alpha). Linear blend on last-layer cv3 weight/bias rows."""
    base = get_sd(CHAMP).copy()
    for k in base:
        if base[k].is_floating_point():
            base[k] = base[k].clone()
    for cls_id, src, alpha in replacements:
        ssd = get_sd(src)
        for s in range(3):
            wk = f'model.23.cv3.{s}.2.weight'
            bk = f'model.23.cv3.{s}.2.bias'
            base[wk][cls_id] = (1 - alpha) * base[wk][cls_id] + alpha * ssd[wk][cls_id]
            base[bk][cls_id] = (1 - alpha) * base[bk][cls_id] + alpha * ssd[bk][cls_id]
    return base

def _init(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

def work(item):
    tag, kind, payload = item
    global _MODEL
    t0 = time.time()
    if kind == 'sd':
        sd = payload
    elif kind == 'lin':
        sd = build_linear(payload)
    elif kind == 'cv3':
        sd = build_cv3_only(*payload)
    elif kind == 'cv2cv4':
        sd = build_cv2cv4_only(*payload)
    elif kind == 'rows':
        sd = build_row_transplant(payload)
    if _MODEL is None:
        _MODEL = torch.load(CHAMP, map_location='cpu', weights_only=False)['model']
    _MODEL.load_state_dict(sd, strict=True)
    wdir = Path(f'/tmp/soup_search_work/sp_{os.getpid()}')
    wdir.mkdir(parents=True, exist_ok=True)
    pt, npz = wdir / 'm.pt', wdir / 'v.npz'
    torch.save({'model': _MODEL, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, pt)
    a = ev.predict(pt, npz, str(ROOT / 'runs/obb_v8_probes/data/labels/val'))
    ap = ev.Scorer(a).ap(np.ones(100, int))
    out_dir = HERE / 'specialist_runs'
    out_dir.mkdir(exist_ok=True)
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in tag)[:80]
    out_pt = out_dir / f'{safe}.pt'
    torch.save({'model': _MODEL, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, out_pt)
    os.replace(npz, out_dir / f'{safe}.npz')
    return dict(tag=tag, kind=kind, map=float(ap.mean()), classes=[float(x) for x in ap.mean(1)],
                weight=str(out_pt), sec=round(time.time() - t0, 1))

if __name__ == '__main__':
    tasks = []
    for nm, src in [('s3a', S3A), ('s3b', S3B), ('s3c', S3C)]:
        for al in (0.12, 0.22, 0.35):
            tasks.append((f'lin_{nm}_{al}', 'lin', [(CHAMP, 1 - al), (src, al)]))
        for al in (0.3, 0.6, 1.0):
            tasks.append((f'cv3_{nm}_{al}', 'cv3', (src, al)))
    for al in (0.5,):
        tasks.append((f'cv2cv4_s3a_{al}', 'cv2cv4', (S3A, al)))
        tasks.append((f'cv2cv4_s3b_{al}', 'cv2cv4', (S3B, al)))
    for al in (0.5, 1.0):
        tasks.append((f'row3_s3a_{al}', 'rows', [(3, S3A, al)]))
        tasks.append((f'row4_s4_{al}', 'rows', [(4, S4, al)]))
    tasks.append(('rows_combo_3_4_5_full', 'rows', [(3, S3A, 1.0), (4, S4, 1.0), (5, S5, 1.0)]))
    tasks.append(('rows_combo_3_4_half', 'rows', [(3, S3A, 0.6), (4, S4, 0.6)]))
    for al in (0.08, 0.15):
        tasks.append((f'lin_s4_{al}', 'lin', [(CHAMP, 1 - al), (S4, al)]))

    t0 = time.time()
    results = []
    with Pool(3, initializer=_init, initargs=(4,)) as pool:
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            results.append(r)
            print(f"[{len(results)}/{len(tasks)} {time.time()-t0:.0f}s] {r['map']*100:.4f}% "
                  f"cls={[round(c*100,2) for c in r['classes']]} {r['tag']}", flush=True)
            (HERE / 'specialist_results.json').write_text(json.dumps(results, indent=1))
    best = sorted(results, key=lambda x: -x['map'])
    print("BEST SPECIALIST:", [(round(b['map']*100, 4), b['tag']) for b in best[:5]], flush=True)
