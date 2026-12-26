"""Fine-step model soup, WiSE-FT pullback, task-arithmetic and TIES-Merging search with block-stability tracking."""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/yolo_cfg_soup')
import sys, json, time, hashlib, collections, math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
from ties_helper import task_arithmetic, ties_merge
import evaluate as ev

NIGHT = ROOT / 'runs/obb_v10_night'
CHAMP = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
ALPHA08 = str((NIGHT / 'rare_soup_fine2/alpha0.08.pt').resolve())
EXP0 = str((ROOT / 'runs/obb_v8_probes/exp0/weights/epoch7.pt').resolve())
V9U = str((ROOT / 'runs/obb_v9_literature/unfreeze/weights/epoch1.pt').resolve())

_CACHE = collections.OrderedDict()
_CACHE_MAX = 36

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

_TMPL = None
_MODEL = None


def norm_combo_safe(combo):
    tot = sum(w for _, w in combo)
    return sorted([(str(Path(p).resolve()), round(w / tot, 5)) for p, w in combo if abs(w) > 1e-6])

def _init_w(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

def _merge(task_spec):
    mode = task_spec['mode']
    if mode == 'linear':
        combo = task_spec['combo']
        tot = sum(w for _, w in combo)
        combo = [(p, w / tot) for p, w in combo]
        sds = [_get_sd(p) for p, _ in combo]
        merged = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                acc = torch.zeros_like(sds[0][k])
                for sd, (_, w) in zip(sds, combo):
                    acc.add_(sd[k], alpha=w)
                merged[k] = acc
            else:
                merged[k] = sds[0][k]
        return merged, combo
    elif mode == 'ties':
        base_sd = _get_sd(task_spec['base'])
        sds = [_get_sd(p) for p in task_spec['models']]
        merged = ties_merge(sds, base_sd, density=task_spec['density'], scale=task_spec['scale'])
        return merged, [('ties', len(task_spec['models']), task_spec['density'], task_spec['scale'], hashlib.md5(''.join(task_spec['models']).encode()).hexdigest()[:8])]
    elif mode == 'slerp':
        (p1, _), (p2, _) = task_spec['combo']
        t = task_spec['t']
        s1, s2 = _get_sd(p1), _get_sd(p2)
        dot = sum(torch.dot(s1[k].reshape(-1), s2[k].reshape(-1)) for k in s1 if s1[k].is_floating_point())
        n1 = sum(torch.dot(s1[k].reshape(-1), s1[k].reshape(-1)) for k in s1 if s1[k].is_floating_point())
        n2 = sum(torch.dot(s2[k].reshape(-1), s2[k].reshape(-1)) for k in s2 if s2[k].is_floating_point())
        cosom = float((dot / (n1.sqrt() * n2.sqrt())).clamp(-0.9999, 0.9999))
        om = math.acos(cosom)
        import math as _m
        c1 = _m.sin((1 - t) * om) / _m.sin(om) if om > 1e-6 else (1 - t)
        c2 = _m.sin(t * om) / _m.sin(om) if om > 1e-6 else t
        merged = {k: (s1[k] * c1 + s2[k] * c2 if s1[k].is_floating_point() else s1[k]) for k in s1}
        return merged, norm_combo_safe(task_spec['combo'])
    elif mode == 'cv3_head':
        base = _get_sd(task_spec['base'])
        other = _get_sd(task_spec['other'])
        al = task_spec['alpha']
        merged = {}
        for k in base:
            if base[k].is_floating_point():
                merged[k] = base[k] * (1 - al) + other[k] * al if 'cv3.' in k else base[k].clone()
            else:
                merged[k] = base[k]
        return merged, norm_combo_safe([(task_spec['base'], 1 - al), (task_spec['other'], al)])
    elif mode == 'rows':
        base_path = task_spec['base']
        bsd = _get_sd(base_path)
        merged = {k: (v.clone() if v.is_floating_point() else v) for k, v in bsd.items()}
        if task_spec.get('cv3_other') and task_spec.get('cv3_alpha', 0) > 0:
            osd = _get_sd(task_spec['cv3_other'])
            al = task_spec['cv3_alpha']
            for k in merged:
                if 'cv3.' in k and merged[k].is_floating_point():
                    merged[k] = merged[k] * (1 - al) + osd[k] * al
        for cls_id, src, alpha in task_spec['replacements']:
            ssd = _get_sd(src)
            for si in range(3):
                wk = f'model.23.cv3.{si}.2.weight'
                bk = f'model.23.cv3.{si}.2.bias'
                merged[wk][cls_id] = (1 - alpha) * merged[wk][cls_id] + alpha * ssd[wk][cls_id]
                merged[bk][cls_id] = (1 - alpha) * merged[bk][cls_id] + alpha * ssd[bk][cls_id]
        return merged, [('rows', task_spec['tag'])]
    elif mode == 'ta':
        base_sd = _get_sd(task_spec['base'])
        sds = [_get_sd(p) for p, _ in task_spec['combo']]
        merged = task_arithmetic(sds, base_sd, [w for _, w in task_spec['combo']])
        return merged, [('ta', task_spec['base'], str(task_spec['combo']))]
    raise ValueError(mode)

def _work(args):
    spec, key = args
    global _TMPL, _MODEL
    t0 = time.time()
    merged, norm_c = _merge(spec)
    if _MODEL is None:
        full = torch.load(CHAMP, map_location='cpu', weights_only=False)
        _MODEL = full['model']
    _MODEL.load_state_dict(merged, strict=True)
    ck = {'model': _MODEL, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}
    wdir = Path(f'/tmp/soup_search_work/f_{os.getpid()}')
    wdir.mkdir(parents=True, exist_ok=True)
    pt = wdir / 'model.pt'
    npz = wdir / 'val.npz'
    torch.save(ck, pt)
    a = ev.predict(pt, npz, str(ROOT / 'runs/obb_v8_probes/data/labels/val'))
    ap = ev.Scorer(a).ap(np.ones(100, int))
    m4 = (a['cls'] == 4) & (a['score'] >= .05)
    tp4 = int(a['hit'][m4, 0].sum())
    fp4 = int(m4.sum()) - tp4
    keep = Path(f'/tmp/soup_search_work/f_{key}.npz')
    os.replace(npz, keep)
    return key, dict(key=key, tag=spec['tag'], map=float(ap.mean()), map50=float(ap[:, 0].mean()),
                     classes=[float(x) for x in ap.mean(1)], tp4=tp4, fp4=fp4,
                     spec_clean={k: v for k, v in spec.items()}, npz=str(keep), sec=round(time.time() - t0, 2))

def spec_key(spec):
    s = json.dumps(spec['spec_for_key'], sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:16]

def canonical_linear(combo):
    tot = sum(w for _, w in combo)
    c = [(str(Path(p).resolve()), round(w / tot, 6)) for p, w in combo if abs(w / tot) > 1e-6]
    c.sort()
    return c

def spec_for_linear(combo):
    return {'mode': 'linear', 'spec_for_key': ['L', canonical_linear(combo)]}

def linear_spec(tag, combo):
    nc = canonical_linear(combo)
    return {'tag': tag, 'mode': 'linear', 'combo': nc, 'spec_for_key': ['L', nc]}

# Load existing history into unified format
hist_path = HERE / 'fine_history.json'
hist = {}
if hist_path.exists():
    for r in json.loads(hist_path.read_text()):
        if isinstance(r, dict) and 'key' in r and 'map' in r:
            hist[r['key']] = r
# import old linear history to avoid re-evaluating
old_hist_path = HERE / 'history.json'
if old_hist_path.exists():
    for r in json.loads(old_hist_path.read_text()):
        if 'map' in r and 'combo' in r:
            nc = canonical_linear([(p, w) for p, w in r['combo'] if isinstance(p, str) and os.path.exists(p)])
            if nc:
                k = hashlib.md5(json.dumps(['L', nc], sort_keys=True).encode()).hexdigest()[:16]
                if k not in hist:
                    hist[k] = dict(key=k, tag='old:' + r.get('tag', '')[:20], map=r['map'], map50=r.get('map50', 0),
                                   classes=r['classes'], tp4=r['tp4'], fp4=r['fp4'],
                                   spec_clean={'mode': 'linear', 'combo': nc}, npz=r.get('npz', ''), sec=0)

def save_hist():
    tmp = hist_path.with_suffix('.tmp')
    tmp.write_text(json.dumps([r for r in hist.values() if 'map' in r], indent=1))
    tmp.replace(hist_path)
save_hist()

def run_batch(tasks, label):
    todo, seen_k = [], set()
    for spec in tasks:
        k = spec_key(spec)
        if k not in hist and k not in seen_k:
            seen_k.add(k)
            todo.append((spec, k))
    if not todo:
        print(f'[{label}] all cached ({len(tasks)})', flush=True)
        return
    t0 = time.time()
    done = 0
    with Pool(4, initializer=_init_w, initargs=(8,)) as pool:
        for k, res in pool.imap_unordered(_work, todo, chunksize=1):
            hist[k] = res
            done += 1
            if done % 6 == 0 or done == len(todo) or res['map'] >= 0.5189:
                valid = [r for r in hist.values() if 'map' in r]
                top = sorted(valid, key=lambda r: -r['map'])[:3]
                print(f'[{label}] {done}/{len(todo)} avg={(time.time()-t0)/done:.1f}s | now={res["map"]*100:.4f}% '
                      f'({res["tag"][:36]}) | top3: ' + ', '.join(f"{r['map']*100:.3f}({r['tag'][:24]})" for r in top), flush=True)
                save_hist()
    save_hist()

# Build candidate list of pure checkpoints (diverse runs)
pool = json.loads((HERE / 'pool.json').read_text())
cands = []
seen_runs = collections.Counter()
for it in pool:
    if '/weights/' not in it['path']:
        continue
    m = it['known_map'] or 0
    if m < 0.48:
        continue
    run_dir = it['path'].split('/weights/')[0]
    if seen_runs[run_dir] >= 2:
        continue
    if seen_runs[run_dir] == 1 and m < 0.505:
        continue
    seen_runs[run_dir] += 1
    cands.append(it['path'])
print(f"Fine-soup candidates: {len(cands)}", flush=True)

def score_of_spec(spec):
    k = spec_key(spec)
    r = hist.get(k)
    return r.get('map', 0) if r and 'map' in r else 0

# Seed anchors: CHAMP and uniform soups of diverse top models
top_runs_paths = []
seen_r = set()
for it in pool:
    if '/weights/' not in it['path']: continue
    rk = it['path'].split('/weights/')[0]
    if rk in seen_r: continue
    seen_r.add(rk)
    top_runs_paths.append(it['path'])
    if len(top_runs_paths) >= 16: break

u3 = canonical_linear([(p, 1/3) for p in top_runs_paths[:3]])
u5 = canonical_linear([(p, 1/5) for p in top_runs_paths[:5]])
seed_specs = [
    linear_spec('cand:top_runs[:3]_uniform', [(p, w) for p, w in u3]),
    linear_spec('cand:top_runs[:5]_uniform', [(p, w) for p, w in u5]),
]
run_batch(seed_specs, 'fine_seeds')

HARD_STOP = datetime.now().replace(hour=8, minute=12, second=0, microsecond=0)
wave = 0
while datetime.now() < HARD_STOP:
    wave += 1
    # Dynamic anchors: top scoring linear combinations in hist (prefer diverse)
    valid = sorted((r for r in hist.values() if 'map' in r and r['spec_clean']['mode'] == 'linear'),
                   key=lambda r: -r['map'])
    # take top 1 (champ), plus best non-pure-C0 anchor found so far
    anchors = [linear_spec('anchor0', [(p, w) for p, w in valid[0]['spec_clean']['combo']])]
    # simpler: pick top distinct anchors
    anchors = [linear_spec('A0', valid[0]['spec_clean']['combo'])]
    for r in valid[1:]:
        nc = r['spec_clean']['combo']
        ok = True
        for an in anchors:
            d1, d2 = dict(an['combo']), dict(nc)
            l1 = sum(abs(d1.get(p, 0) - d2.get(p, 0)) for p in set(d1) | set(d2))
            if l1 < 0.22:
                ok = False; break
        if ok:
            anchors.append(linear_spec(f'A{len(anchors)}', nc))
        if len(anchors) >= 3:
            break

    tasks = []
    inj_path = HERE / 'injected_tasks.json'
    if inj_path.exists():
        try:
            ext = json.loads(inj_path.read_text())
            if isinstance(ext, list) and ext:
                inj_path.rename(HERE / f'injected_consumed_w{wave}_{len(ext)}.json')
                tasks.extend(ext)
                print(f'[inject] loaded {len(ext)} external tasks', flush=True)
        except Exception as e:
            print('inject read error', e, flush=True)
    # 1) Small-step single ingredient additions to anchors (alpha = 0.03, 0.06, 0.12)
    shift = (wave * 17) % len(cands)
    rot_cands = cands[shift:] + cands[:shift]
    for ai, an in enumerate(anchors):
        a_combo = an['combo']
        in_a = {p for p, _ in a_combo}
        avail = [c for c in rot_cands if c not in in_a]
        # prioritize untried combinations with this anchor
        alpha_sets = [[0.03, 0.06], [0.06, 0.12], [0.05, 0.1]][ai]
        for idx, c in enumerate(avail[:7]):
            al = alpha_sets[idx % len(alpha_sets)]
            nc = [(p, w * (1 - al)) for p, w in a_combo] + [(c, al)]
            tasks.append(linear_spec(f'w{wave}_s{ai}_a{al}_{Path(c).parent.parent.name[:10]}', nc))
        # 2) Pair small-step additions: mix two ingredients each 3-5%
        for j in range(4):
            c1, c2 = avail[7 + 2*j], avail[8 + 2*j]
            al = 0.045
            nc = [(p, w * (1 - 2*al)) for p, w in a_combo] + [(c1, al), (c2, al)]
            tasks.append(linear_spec(f'w{wave}_pair{ai}_{j}', nc))

    # 3) WiSE-FT pullback / extrapolation relative to base
    for base, bname in [(EXP0, 'exp0'), (V9U, 'v9u')]:
        for al in [0.05, 0.12, -0.08]:
            combo = [(CHAMP, 1 - al), (base, al)]
            tasks.append(linear_spec(f'w{wave}_wise_{bname}_{al}', combo))

    # 4) Task arithmetic / extrapolation along champ - A08 direction
    for lam in [1.25, 1.6, 0.75]:
        s = spec_for_linear([(CHAMP, lam), (ALPHA08, 1 - lam)])
        s.update(tag=f'w{wave}_ta_C0_A08_{lam}', mode='ta', base=ALPHA08, combo=[(CHAMP, lam)])
        tasks.append(s)
    # Task vector extrapolation from EXP0 to CHAMP: EXP0 + lam*(CHAMP-EXP0) with shrink
    for lam in [0.9, 1.1, 1.25]:
        s = {'tag': f'w{wave}_taE_champ_{lam}', 'mode': 'ta', 'base': EXP0,
             'combo': [(CHAMP, lam)], 'spec_for_key': ['TA', EXP0, CHAMP, lam]}
        tasks.append(s)

    # 5) TIES-Merging on top-4 diverse models
    top_models_diverse = []
    used_r = set()
    for r in sorted((r for r in hist.values() if 'map' in r and r['spec_clean']['mode'] == 'linear' and len(r['spec_clean']['combo']) == 1), key=lambda x: -x['map']):
        p = r['spec_clean']['combo'][0][0]
        rn = p.split('/weights/')[0] if '/weights/' in p else p
        if rn in used_r: continue
        used_r.add(rn)
        top_models_diverse.append(p)
        if len(top_models_diverse) >= 8: break
    for ti, dens in enumerate([0.4, 0.65]):
        for sc in [0.9, 1.1]:
            sel = top_models_diverse[ti*2:ti*2+4] if len(top_models_diverse) >= ti*2+4 else top_models_diverse[:4]
            tasks.append({'tag': f'w{wave}_ties_d{dens}_s{sc}_{ti}', 'mode': 'ties', 'base': EXP0,
                          'models': sel, 'density': dens, 'scale': sc,
                          'spec_for_key': ['TIES', EXP0, sorted(sel), dens, sc]})

    print(f"\n=== Fine Wave {wave}: {len(tasks)} tasks @ {datetime.now().strftime('%H:%M:%S')} ===", flush=True)
    run_batch(tasks, f'fw{wave}')

    # Save best overall and best non-pure-C0 to disk
    valid_all = sorted((r for r in hist.values() if 'map' in r), key=lambda r: -r['map'])
    best_overall = valid_all[0]

    # Block stability for top 15 models relative to CHAMP
    base_a = np.load('/tmp/soup_search_work/f_' + spec_key(linear_spec('', [(CHAMP, 1.0)])) + '.npz') if Path('/tmp/soup_search_work/f_' + spec_key(linear_spec('', [(CHAMP, 1.0)])) + '.npz').exists() else None
    # use known champ npz from night
    champ_npz = np.load(str(NIGHT / 'lowlr_soup/alpha0.05.npz'))
    sc_base = ev.Scorer(champ_npz)
    mults = [np.where(np.arange(100) % 5 == k, 1.0, 0.2) for k in range(5)]
    base_folds = [float(sc_base.ap(m).mean()) for m in mults]

    def stability_of(npz_file):
        if not npz_file or not Path(npz_file).exists(): return None
        a = np.load(npz_file)
        sc = ev.Scorer(a)
        diffs = [(float(sc.ap(m).mean()) - bf) for m, bf in zip(mults, base_folds)]
        return sum(1 for d in diffs if d >= -0.0005), min(diffs), diffs

    top20 = valid_all[:20]
    robust_list = []
    for r in top20:
        st = stability_of(r.get('npz'))
        if st:
            r['win_folds'] = st[0]
            r['min_fold_diff'] = st[1]
            robust_list.append(r)
    robust_list.sort(key=lambda r: (-r['win_folds'], -r['map']))

    def materialize(spec, out_path):
        merged, _ = _merge(spec)
        full = torch.load(CHAMP, map_location='cpu', weights_only=False)
        m = full['model']
        m.load_state_dict(merged, strict=True)
        ck = {'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}
        torch.save(ck, out_path)

    materialize(best_overall['spec_clean'], HERE / 'best_overall.pt')
    (HERE / 'best_overall.json').write_text(json.dumps(best_overall, indent=2))
    if robust_list:
        # prefer win_folds>=4 and highest map
        good = [r for r in robust_list if r['win_folds'] >= 4]
        rb = max(good, key=lambda r: r['map']) if good else robust_list[0]
        materialize(rb['spec_clean'], HERE / 'best_robust.pt')
        (HERE / 'best_robust.json').write_text(json.dumps(rb, indent=2))

    print(f"=== Fine Wave {wave} top6 ===", flush=True)
    for r in top20[:6]:
        print(f"  {r['map']*100:.4f}% win_folds={r.get('win_folds')} classes={[round(c*100,1) for c in r['classes']]} tag={r['tag']} mode={r['spec_clean']['mode']} n_comp={len(r['spec_clean'].get('combo', r['spec_clean'].get('models', [])))}", flush=True)
    if robust_list:
        print(f"  Best robust: {rb['map']*100:.4f}% win_folds={rb['win_folds']} tag={rb['tag']}", flush=True)

print("FINE SOUP SEARCH DONE", datetime.now().strftime('%H:%M:%S'), flush=True)
