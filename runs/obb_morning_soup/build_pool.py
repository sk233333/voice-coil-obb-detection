import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

night = ROOT / 'runs/obb_v10_night'
npz_map = {}
for r in json.loads((night / 'leaderboard.json').read_text()):
    npz_map[r['weight']] = (r['map'], r.get('archive'))

paths = set(night.glob('**/weights/epoch*.pt')) | set(night.glob('**/weights/last.pt'))
for pat in ('*_soup*/alpha*.pt', 'soup*/alpha*.pt', 'distill*/model.pt', 'uniform_soup/model.pt', '*soup*/model.pt'):
    paths |= set(night.glob(pat))
# add v8/v9 runs
for sub in ('runs/obb_v9_literature', 'runs/obb_v8_probes'):
    for folder in (ROOT / sub).iterdir():
        if folder.is_dir() and (folder / 'weights').is_dir():
            for w in (folder / 'weights').glob('*.pt'):
                if w.name in ('epoch1.pt', 'epoch2.pt', 'epoch3.pt', 'epoch5.pt', 'epoch7.pt', 'epoch8.pt', 'epoch10.pt', 'last.pt', 'best.pt'):
                    paths.add(w)

# also explicitly include verified best intermediate models
for extra in [
    night / 'distill_midpoint/model.pt',
    night / 'rare_soup_fine2/alpha0.08.pt',
    night / 'rare_soup_fine/alpha0.15.pt',
    night / 'uniform_soup/model.pt',
    night / 'lowlr_soup/alpha0.05.pt',
    ROOT / 'runs/obb_v9_literature/unfreeze/weights/epoch1.pt',
    ROOT / 'runs/obb_v8_probes/exp0/weights/epoch7.pt',
]:
    if extra.exists(): paths.add(extra)

items, seen = [], set()
for p in sorted(paths, key=str):
    try:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = ck.get('model') or ck.get('ema')
        if m is None or not hasattr(m, 'state_dict'):
            continue
        sd = m.state_dict()
        nparam = sum(t.numel() for t in sd.values())
        if not (2_000_000 < nparam < 4_000_000):
            continue
        h = hashlib.md5(b''.join(t.float().numpy().tobytes() for k, t in sorted(sd.items()) if t.is_floating_point())).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rel = p.relative_to(ROOT)
        run_dir = p.parent.parent.name if p.parent.name == 'weights' else p.parent.name
        known = npz_map.get(str(p), (None, None))[0]
        arc = npz_map.get(str(p), (None, None))[1]
        items.append(dict(path=str(p.resolve()), hash=h, run=run_dir, stem=p.stem, known_map=known, archive=arc))
    except Exception:
        pass

filled = 0
for it in items:
    if it['known_map'] is None:
        cand = Path(it['path']).parent.parent / 'eval' / (it['stem'] + '.npz')
        if cand.exists():
            try:
                a = np.load(cand)
                it['known_map'] = float(ev.Scorer(a).ap(np.ones(100, int)).mean())
                it['archive'] = str(cand)
                filled += 1
            except Exception:
                pass

items.sort(key=lambda x: -(x['known_map'] or 0))
out = Path(__file__).resolve().parent / 'pool.json'
out.write_text(json.dumps(items, indent=1))
print(f"Pool size: {len(items)}, distinct runs: {len({x['run'] for x in items})}, scored: {sum(x['known_map'] is not None for x in items)}")
