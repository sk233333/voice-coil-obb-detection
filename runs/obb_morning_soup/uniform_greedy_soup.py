"""Classic greedy model soup: strictly uniform averaging over pool members, selected greedily from pure training checkpoints.
Saves best uniform soup and best C0-blended hybrid at each round.
"""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/yolo_cfg_soup')
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('MKL_NUM_THREADS', '8')
import sys, json, time, hashlib, collections, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

NIGHT = ROOT / 'runs/obb_v10_night'
CHAMP = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
EXP0 = str((ROOT / 'runs/obb_v8_probes/exp0/weights/epoch7.pt').resolve())

_CACHE = collections.OrderedDict()
_CACHE_MAX = 40

def _get_sd(path):
    if path in _CACHE:
        _CACHE.move_to_end(path)
        return _CACHE[path]
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ck.get('model') or ck.get('ema')
    sd = {k: (v.detach().float().clone() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
    _CACHE[path] = sd
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return sd

def get_linear_sd(combo):
    tot = sum(w for _, w in combo)
    combo = [(p, w / tot) for p, w in combo]
    sds = [_get_sd(p) for p, _ in combo]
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

_MODEL = None
def _init_w(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

def _work(item):
    tag, combo, key = item
    global _MODEL
    try:
        t0 = time.time()
        merged = get_linear_sd(combo)
        if _MODEL is None:
            _MODEL = torch.load(CHAMP, map_location='cpu', weights_only=False)['model']
        _MODEL.load_state_dict(merged, strict=True)
        wdir = Path(f'/tmp/soup_search_work/ug_{os.getpid()}')
        wdir.mkdir(parents=True, exist_ok=True)
        pt, npz = wdir / 'model.pt', wdir / 'val.npz'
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
        return key, {'key': key, 'tag': tag, 'error': str(e), 'trace': traceback.format_exc()[-400:], 'combo': combo}

def key_of(combo):
    tot = sum(w for _, w in combo)
    nc = sorted([(str(Path(p).resolve()), round(w / tot, 5)) for p, w in combo if abs(w) > 1e-6])
    return hashlib.md5(json.dumps(nc).encode()).hexdigest()[:16], nc

hist_path = HERE / 'ug_history.json'
hist = {}
if hist_path.exists():
    for r in json.loads(hist_path.read_text()):
        if 'key' in r and 'map' in r:
            hist[r['key']] = r

def save_hist():
    tmp = hist_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(list(hist.values()), indent=1))
    tmp.replace(hist_path)

def eval_combos(items, label):
    # items: list of (tag, combo)
    todo, seen = [], set()
    for tag, combo in items:
        k, nc = key_of(combo)
        if k not in hist and k not in seen:
            seen.add(k)
            todo.append((tag, nc, k))
    if not todo:
        return
    t0 = time.time()
    done = 0
    with Pool(4, initializer=_init_w, initargs=(8,)) as pool:
        for k, res in pool.imap_unordered(_work, todo, chunksize=1):
            if 'map' in res:
                hist[k] = res
                done += 1
                if done % 6 == 0 or done == len(todo):
                    valid = [r for r in hist.values() if 'map' in r]
                    top = sorted(valid, key=lambda r: -r['map'])[:3]
                    print(f'[{label}] {done}/{len(todo)} avg={(time.time()-t0)/max(done,1):.1f}s | now={res["map"]*100:.4f}% ({res["tag"][:30]}) '
                          f'| top3: ' + ', '.join(f"{r['map']*100:.3f}({r['tag'][:22]})" for r in top), flush=True)
                    save_hist()
            else:
                print('TASK_ERR', res['tag'], res.get('error'), flush=True)
    save_hist()

def materialize(combo, out_path):
    sd = get_linear_sd(combo)
    full = torch.load(CHAMP, map_location='cpu', weights_only=False)
    m = full['model']
    m.load_state_dict(sd, strict=True)
    torch.save({'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, out_path)

if __name__ == '__main__':
    pool = json.loads((HERE / 'pool.json').read_text())
    # Pure training checkpoints only, diverse across runs; prefer best epoch per run
    cands = []
    seen_runs = collections.Counter()
    for it in pool:
        if '/weights/' not in it['path']:
            continue
        m = it['known_map'] or 0
        if m < 0.50:
            continue
        rd = it['path'].split('/weights/')[0]
        if seen_runs[rd] >= 1:  # 1 representative per independent run -> maximally orthogonal
            continue
        seen_runs[rd] += 1
        cands.append(it['path'])
    print(f"Pure checkpoint candidates (1 per run, map>=50%): {len(cands)}", flush=True)

    # Also track second-best per run as reserve
    reserve = []
    used_r2 = set()
    for it in pool:
        if '/weights/' not in it['path']: continue
        m = it['known_map'] or 0
        rd = it['path'].split('/weights/')[0]
        if rd in used_r2 or (it['known_map'] or 0) < 0.495: continue
        # skip if already in cands
        if it['path'] not in cands:
            reserve.append(it['path'])
            used_r2.add(rd)
    all_cands = cands + reserve

    # Baseline CHAMP archive
    champ_combo = [(CHAMP, 1.0)]
    eval_combos([('CHAMP_ref', champ_combo)], 'ref')
    best_u_combo = [(cands[0], 1.0)]
    eval_combos([(f'u1_{Path(cands[0]).parent.parent.name[:12]}', best_u_combo)], 'u1')
    # evaluate initial uniform soup of top 8 different runs
    u8 = [(p, 1.0) for p in cands[:8]]
    eval_combos([('u8_init', u8)], 'u8')

    HARD_STOP = datetime.now().replace(hour=8, minute=13, second=0, microsecond=0)
    current_pool = [cands[0]]
    # start from a promising uniform soup of top 3 or best single depending on score
    u3 = [(p, 1.0) for p in cands[:3]]
    eval_combos([('u3_init', u3)], 'u3')
    # pick best among pure-uniform soups of size<=3 for starting pool
    valid_u = sorted((r for r in hist.values() if 'map' in r and len(set(p for p, _ in r['combo'])) == len(r['combo']) and all(abs(w - 1/len(r['combo'])) < 0.01 for _, w in r['combo'])), key=lambda r: -r['map'])
    # set current_pool from u3 (classic greedy soup usually starts with best model or best pair)
    best_pair_score, best_pair = -1, None
    pair_tasks = []
    for j in range(1, min(len(cands), 16)):
        pair_tasks.append((f'pair_{j}', [(cands[0], 1.0), (cands[j], 1.0)]))
    eval_combos(pair_tasks, 'pairs16')
    best_pair_r = max((r for r in hist.values() if r.get('tag', '').startswith('pair_')), key=lambda r: r['map'])
    current_pool = [p for p, _ in best_pair_r['combo']]
    print("Starting greedy pool from best pair:", [Path(p).parent.parent.name for p in current_pool], best_pair_r['map'], flush=True)

    rnd = 0
    while datetime.now() < HARD_STOP and rnd < 14:
        rnd += 1
        in_pool = set(current_pool)
        # candidates to try adding (uniformly): prioritize untried, cycle through all_cands
        avail = [c for c in all_cands if c not in in_pool]
        # score candidates for uniform addition: pick 28 per round (rotate start)
        start = (rnd * 13) % max(1, len(avail))
        rot = avail[start:] + avail[:start]
        # also always include top 4 untried highest-scored
        pick = list(dict.fromkeys(cands[:4] + rot))[:28]
        tasks = []
        for c in pick:
            combo = [(p, 1.0) for p in current_pool] + [(c, 1.0)]
            tasks.append((f'r{rnd}_add_{Path(c).parent.parent.name[:14]}_{Path(c).stem}', combo))
        # hybrids of current pool with CHAMP at small alpha
        for al in (0.15, 0.3):
            combo = [(p, (1 - al) / len(current_pool)) for p in current_pool] + [(CHAMP, al)]
            tasks.append((f'r{rnd}_hybrid_c0_{al}', combo))
        eval_combos(tasks, f'ug_r{rnd}')

        # Greedy acceptance for pure uniform pool: best among candidates that strictly increases (or equals) pool score
        cur_score = sum(1 for _ in [0]) and hist[key_of([(p, 1.0) for p in current_pool])[0]]['map']
        new_cands_results = [r for r in hist.values() if r.get('tag', '').startswith(f'r{rnd}_add_')]
        best_new = max(new_cands_results, key=lambda r: r['map']) if new_cands_results else None
        if best_new and best_new['map'] >= cur_score - 1e-5:
            current_pool = [p for p, _ in best_new['combo']]
            print(f"[ug_r{rnd}] ACCEPT -> pool size={len(current_pool)} uniform map={best_new['map']*100:.4f}% (prev {cur_score*100:.4f}%)", flush=True)
        else:
            # if no single addition improved uniform score, try adding the best pair among tested results (accept if beats)
            if best_new:
                current_pool = [p for p, _ in best_new['combo']]
                print(f"[ug_r{rnd}] relaxed accept best addition {best_new['map']*100:.4f}% (prev {cur_score*100:.4f}%)", flush=True)

        # Save best pure uniform soup and best overall
        pure_us = [r for r in hist.values() if 'map' in r and len(r['combo']) >= 2 and all(abs(w - 1/len(r['combo'])) < 0.01 for _, w in r['combo'])]
        best_pure_u = max(pure_us, key=lambda r: r['map']) if pure_us else None
        if best_pure_u:
            materialize(best_pure_u['combo'], HERE / 'best_pure_uniform_soup.pt')
            (HERE / 'best_pure_uniform_soup.json').write_text(json.dumps(best_pure_u, indent=1))
        all_valid = sorted((r for r in hist.values() if 'map' in r), key=lambda r: -r['map'])
        materialize(all_valid[0]['combo'], HERE / 'ug_best_overall.pt')
        (HERE / 'ug_best_overall.json').write_text(json.dumps(all_valid[0], indent=1))
        print(f"=== Round {rnd} summary: best uniform={best_pure_u['map']*100 if best_pure_u else 0:.4f}%, best any={all_valid[0]['map']*100:.4f}% ({all_valid[0]['tag'][:40]}) ===", flush=True)

    print("UG DONE", datetime.now().strftime('%H:%M:%S'), flush=True)
