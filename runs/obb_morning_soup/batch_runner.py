"""Spawn-based, single-batch soup evaluator. Runs a fixed batch of tasks in one clean Pool and exits (no repeated fork deadlock)."""
import os
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_soup'

import sys, json, time, hashlib, traceback
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

CHAMP = str((ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt').resolve())

def _init(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

_CACHE = {}
_MODEL = None

def _sd(p):
    if p not in _CACHE:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = ck.get('model') or ck.get('ema')
        _CACHE[p] = {k: (v.detach().float().clone() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
        if len(_CACHE) > 40:
            _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[p]

def get_linear_sd(combo):
    tot = sum(w for _, w in combo)
    combo = [(p, w / tot) for p, w in combo]
    sds = [_sd(p) for p, _ in combo]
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

def _work(item):
    tag, combo, key = item
    global _MODEL
    try:
        t0 = time.time()
        merged = get_linear_sd(combo)
        if _MODEL is None:
            _MODEL = torch.load(CHAMP, map_location='cpu', weights_only=False)['model']
        _MODEL.load_state_dict(merged, strict=True)
        wdir = Path(f'/tmp/soup_search_work/b_{os.getpid()}')
        wdir.mkdir(parents=True, exist_ok=True)
        pt, npz = wdir / 'm.pt', wdir / 'v.npz'
        torch.save({'model': _MODEL, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, pt)
        a = ev.predict(pt, npz, str(ROOT / 'runs/obb_v8_probes/data/labels/val'))
        ap = ev.Scorer(a).ap(np.ones(100, int))
        m4 = (a['cls'] == 4) & (a['score'] >= .05)
        keep = Path(f'/tmp/soup_search_work/ug_{key}.npz')
        os.replace(npz, keep)
        return key, dict(key=key, tag=tag, map=float(ap.mean()), map50=float(ap[:, 0].mean()),
                         classes=[float(x) for x in ap.mean(1)], tp4=int(a['hit'][m4, 0].sum()),
                         fp4=int(m4.sum()) - int(a['hit'][m4, 0].sum()), combo=combo, npz=str(keep),
                         sec=round(time.time() - t0, 2))
    except Exception as e:
        return key, {'key': key, 'tag': tag, 'error': str(e), 'trace': traceback.format_exc()[-300:], 'combo': combo}

def key_of(combo):
    tot = sum(w for _, w in combo)
    nc = sorted([(str(Path(p).resolve()), round(w / tot, 5)) for p, w in combo if abs(w) > 1e-6])
    return hashlib.md5(json.dumps(nc).encode()).hexdigest()[:16], nc

def run_batch_tasks(items, hist_file):
    hist_file = Path(hist_file)
    hist = {}
    if hist_file.exists():
        for r in json.loads(hist_file.read_text()):
            if 'key' in r and 'map' in r:
                hist[r['key']] = r
    todo, seen = [], set()
    for tag, combo in items:
        k, nc = key_of(combo)
        if k not in hist and k not in seen:
            seen.add(k)
            todo.append((tag, nc, k))
    print(f"Running {len(todo)} new tasks (cached {len(items)-len(todo)})", flush=True)
    t0 = time.time()
    ctx = get_context('spawn')
    done = 0
    with ctx.Pool(4, initializer=_init, initargs=(8,)) as pool:
        for k, res in pool.imap_unordered(_work, todo, chunksize=1):
            if 'map' in res:
                hist[k] = res
            else:
                print("ERR:", res['tag'], res['error'], flush=True)
            done += 1
            if done % 6 == 0 or done == len(todo):
                valid = [r for r in hist.values() if 'map' in r]
                top = sorted(valid, key=lambda r: -r['map'])[:3]
                print(f"[{done}/{len(todo)} {(time.time()-t0)/max(done,1):.2f}s/t] now={res.get('map',0)*100:.3f}% ({res['tag'][:28]}) | "
                      f"top3: " + ', '.join(f"{r['map']*100:.3f}({r['tag'][:22]})" for r in top), flush=True)
                hist_file.write_text(json.dumps(list(hist.values()), indent=1))
    hist_file.write_text(json.dumps(list(hist.values()), indent=1))
    print(f"BATCH FINISHED in {time.time()-t0:.1f}s", flush=True)
    return hist

def materialize(combo, out_path):
    sd = get_linear_sd(combo)
    full = torch.load(CHAMP, map_location='cpu', weights_only=False)
    m = full['model']
    m.load_state_dict(sd, strict=True)
    torch.save({'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, out_path)
