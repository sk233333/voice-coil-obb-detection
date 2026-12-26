import sys, json, random
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize, _sd

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    CHAMP = str(NIGHT / 'lowlr_soup/alpha0.05.pt')
    b3b = json.loads((HERE / 'final_best_score.json').read_text())
    BASE = [(p, w) for p, w in b3b['combo']]
    P5 = [p for p, _ in BASE]

    # Materialize SWA of mirror14 run (same run trajectory average) before Pool starts
    m14_dir = NIGHT / 'refine_mirror_n_14/weights'
    eps = [str(m14_dir / f) for f in ('epoch0.pt', 'epoch4.pt', 'epoch8.pt', 'last.pt') if (m14_dir / f).exists()]
    swa_sd = get_avg_sd([(e, 1.0) for e in eps])
    swa_path = HERE / 'tmp_m14_swa.pt'
    full = torch.load(CHAMP, map_location='cpu', weights_only=False)
    m = full['model']; m.load_state_dict(swa_sd, strict=True)
    torch.save({'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, swa_path)
    swa_p = str(swa_path.resolve())

    pool = json.loads((HERE / 'pool.json').read_text())
    cands, seen_r = [], set()
    for it in pool:
        if '/weights/' not in it['path']: continue
        if (it['known_map'] or 0) < 0.485: continue
        rd = it['path'].split('/weights/')[0]
        if rd in seen_r: continue
        seen_r.add(rd)
        cands.append(it['path'])
    print("Random-restart pool size:", len(cands), flush=True)

    rng = random.Random(20261226)
    tasks = []
    # A) Random weighted soups mixing some BASE members + new diverse runs
    for i in range(45):
        n_core = rng.choice([2, 3])
        core = rng.sample(P5, n_core)
        avail = [c for c in cands if c not in core and c not in P5]
        n_new = rng.choice([2, 3, 4])
        news = rng.sample(avail, min(n_new, len(avail)))
        members = core + news
        # random weights concentrated toward core
        weights = [rng.uniform(0.6, 1.6) if p in core else rng.uniform(0.25, 0.8) for p in members]
        s = sum(weights)
        combo = [(p, w / s) for p, w in zip(members, weights)]
        tasks.append((f'rand_soup_{i}', combo))

    # B) Mix BASE with SWA14 and mirror14/last at small-to-mid alpha
    m14_last = str((m14_dir / 'last.pt').resolve())
    for src, nm in [(swa_p, 'swa14'), (m14_last, 'm14last')]:
        for al in (0.06, 0.12, 0.2, 0.3):
            tasks.append((f'BASE_{nm}_{al}', [(p, w*(1-al)) for p, w in BASE] + [(src, al)]))

    # C) Perturb around best pair: blend BASE with strong mid-soups (uniform of random 6 from cands) at alpha 0.3
    for i in range(16):
        sub = rng.sample(cands[:25], 6)
        u6 = [(p, 1.0/6) for p in sub]
        al = 0.35
        comb = {}
        for p, w in BASE: comb[p] = comb.get(p, 0) + w * (1 - al)
        for p, w in u6: comb[p] = comb.get(p, 0) + w * al
        tasks.append((f'BASE_randU6_{i}', list(comb.items())))

    hist_file = HERE / 'batch5_history.json'
    hist = run_batch_tasks(tasks, hist_file)
    valid = [r for r in hist.values() if 'map' in r]
    best_new = max(valid, key=lambda r: r['map'])
    print(f"\nB5 BEST: {best_new['map']*100:.4f}% tag={best_new['tag']} cls={[round(c*100,2) for c in best_new['classes']]}", flush=True)
    print("Top5 B5:", [(round(r['map']*100, 4), r['tag']) for r in sorted(valid, key=lambda r: -r['map'])[:5]], flush=True)
    if best_new['map'] > b3b['map']:
        materialize(best_new['combo'], HERE / 'b5_best.pt')
        (HERE / 'b5_best.json').write_text(json.dumps(best_new, indent=1))
        print("SAVED new champion b5_best.pt!", flush=True)
    else:
        print("Did not beat 52.0562% baseline, keeping previous champion.", flush=True)

def get_avg_sd(combo):
    tot = sum(w for _, w in combo)
    combo = [(p, w/tot) for p, w in combo]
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

if __name__ == '__main__':
    main()
