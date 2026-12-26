"""Parallel model-soup / weight interpolation evaluator on CPU using the fixed polygon evaluator."""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/yolo_cfg_soup')
from pathlib import Path
import collections, hashlib, json, math, time
import numpy as np
import torch
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[2]
sys_path_added = str(ROOT / 'runs/obb_v4/polygon_eval')
import sys
if sys_path_added not in sys.path:
    sys.path.insert(0, sys_path_added)
import evaluate as ev

TEMPLATE_CKPT = str(ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt')
LABELS_DIR = str(ROOT / 'runs/obb_v8_probes/data/labels/val')
WORK_BASE = Path('/tmp/soup_search_work')
WORK_BASE.mkdir(exist_ok=True)

_CACHE = collections.OrderedDict()
_CACHE_MAX = 32
_TEMPLATE = None
_MODEL = None

def _get_sd(path):
    global _TEMPLATE, _MODEL
    if path in _CACHE:
        _CACHE.move_to_end(path)
        return _CACHE[path]
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ck.get('model') or ck.get('ema')
    sd = {k: (v.detach().float().clone() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
    if _TEMPLATE is None:
        _TEMPLATE = ck
    _CACHE[path] = sd
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return sd

def _init_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

def _eval_task(args):
    tag, combo = args
    # combo: list of (path, weight)
    total_w = sum(w for _, w in combo)
    combo = [(p, w / total_w) for p, w in combo]
    t0 = time.time()
    sds = [_get_sd(p) for p, _ in combo]
    keys = sds[0].keys()
    merged = {}
    for k in keys:
        if sds[0][k].is_floating_point():
            acc = torch.zeros_like(sds[0][k])
            for sd, (_, w) in zip(sds, combo):
                acc.add_(sd[k], alpha=w)
            merged[k] = acc
        else:
            merged[k] = sds[0][k]
    global _TEMPLATE, _MODEL
    if _TEMPLATE is None:
        _TEMPLATE = torch.load(TEMPLATE_CKPT, map_location='cpu', weights_only=False)
    wdir = WORK_BASE / f'w_{os.getpid()}'
    wdir.mkdir(exist_ok=True)
    pt = wdir / 'model.pt'
    npz = wdir / 'val.npz'
    # build minimal checkpoint dict (avoid pickling heavy optimizer)
    out_ck = {'model': None}
    # ultralytics torch_load expects ckpt['model'] to be nn.Module OR dict with 'model'? ev.predict uses YOLO(str(weights), task='obb')
    # safest: load full template ckpt once and reuse its model skeleton
    if _MODEL is None:
        full = torch.load(TEMPLATE_CKPT, map_location='cpu', weights_only=False)
        _MODEL = full['model']
    _MODEL.load_state_dict(merged, strict=True)
    ck = {'model': _MODEL, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0,
          'names': _TEMPLATE.get('names') or {i: n for i, n in enumerate(ev.NAMES)}}
    torch.save(ck, pt)
    t1 = time.time()
    a = ev.predict(pt, npz, LABELS_DIR)
    ap = ev.Scorer(a).ap(np.ones(100, int))
    classes = ap.mean(1).tolist()
    m = (a['cls'] == 4) & (a['score'] >= .05)
    tp4 = int(a['hit'][m, 0].sum())
    fp4 = int(m.sum()) - tp4
    # also compute 5-fold mod-stability vs anchor inside caller; here save compact archive for top reuse
    res = dict(tag=tag, map=float(ap.mean()), map50=float(ap[:, 0].mean()), classes=classes,
               tp4=tp4, fp4=fp4, combo=combo, seconds=round(time.time() - t0, 2),
               merge_seconds=round(t1 - t0, 2), npz=str(npz))
    # keep npz copy keyed by content hash of combo
    key = hashlib.md5(json.dumps([(p, round(w, 5)) for p, w in combo]).encode()).hexdigest()[:16]
    keep_npz = WORK_BASE / f'archive_{key}.npz'
    os.replace(npz, keep_npz)
    res['npz'] = str(keep_npz)
    return key, res

def task_key(combo):
    s = [(str(Path(p).resolve()), round(float(w) / sum(x[1] for x in combo), 5)) for p, w in combo if abs(w) > 1e-6]
    s.sort()
    return hashlib.md5(json.dumps(s).encode()).hexdigest()[:16]

class SoupRunner:
    def __init__(self, workers=4, threads=8):
        self.workers = workers
        self.threads = threads
        self.out_dir = ROOT / 'runs/obb_morning_soup'
        self.hist_path = self.out_dir / 'history.json'
        self.hist = {}
        if self.hist_path.exists():
            data = json.loads(self.hist_path.read_text())
            if isinstance(data, list):
                self.hist = {r['key']: r for r in data if 'key' in r and 'map' in r}
            else:
                self.hist = data

    def save(self):
        tmp = self.hist_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(list(self.hist.values()), indent=1))
        tmp.replace(self.hist_path)

    def run(self, tasks, label='batch'):
        # tasks: list of (tag, combo)
        unique = []
        for tag, combo in tasks:
            k = task_key(combo)
            if k not in self.hist:
                self.hist[k] = dict(pending=True, key=k)
                unique.append((tag, k, combo))
        if not unique:
            print(f'[{label}] all {len(tasks)} tasks cached', flush=True)
            return
        t0 = time.time()
        done = 0
        with Pool(self.workers, initializer=_init_worker, initargs=(self.threads,)) as pool:
            for k, res in pool.imap_unordered(_eval_task, [(tag, combo) for tag, k, combo in unique], chunksize=1):
                self.hist[k] = res
                self.hist[k]['key'] = k
                done += 1
                best = max((r['map'] for r in self.hist.values() if 'map' in r), default=0)
                if done % 5 == 0 or done == len(unique) or res['map'] >= 0.519:
                    top = sorted((r for r in self.hist.values() if 'map' in r), key=lambda r: -r['map'])[:3]
                    print(f'[{label}] {done}/{len(unique)} ({(time.time()-t0)/max(done,1):.1f}s/eval avg) '
                          f'now={res["map"]*100:.4f}% best={best*100:.4f}% | top3: ' +
                          ', '.join(f"{r['map']*100:.3f}({r['tag'][:28]})" for r in top), flush=True)
                    self.save()
        self.save()
        print(f'[{label}] finished {len(unique)} in {time.time()-t0:.1f}s', flush=True)
