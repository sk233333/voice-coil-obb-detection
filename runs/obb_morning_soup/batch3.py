import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    CHAMP = str(NIGHT / 'lowlr_soup/alpha0.05.pt')
    b1_info = json.loads((HERE / 'b2_best_overall.json').read_text())
    B1 = [(p, w) for p, w in b1_info['combo']]  # 0.30 on slot0, 0.175 on others
    P5 = [p for p, _ in B1]
    print("B1 weights:", [(Path(p).parent.parent.name, round(w, 3)) for p, w in B1], flush=True)

    # A) Joint weight grid on slot 0 and slot 2
    tasks = []
    for w0 in (0.25, 0.30, 0.35):
        for w2 in (0.22, 0.26, 0.30):
            rem = 1.0 - w0 - w2
            ws = [w0, rem/3, w2, rem/3, rem/3]
            combo = [(p, w) for p, w in zip(P5, ws)]
            tasks.append((f'jw_w0-{w0}_w2-{w2}', combo))

    # B) Coordinate-wise perturbation on B1 weights
    for i in range(5):
        for delta in (-0.08, -0.04, 0.04, 0.08):
            wi = B1[i][1] + delta
            if wi <= 0.05 or wi >= 0.55: continue
            rest_scale = (1.0 - wi) / (1.0 - B1[i][1])
            nc = [(p, (w * rest_scale if j != i else wi)) for j, (p, w) in enumerate(B1)]
            tasks.append((f'coord_s{i}_{delta:+}', nc))

    # C) B1 + C0 fine interpolation (try to lift cls4 from C0)
    for al in (0.03, 0.06, 0.10, 0.15):
        tasks.append((f'B1_C0_{al}', [(p, w*(1-al)) for p, w in B1] + [(CHAMP, al)]))

    # D) B1 + small untried new sources
    pool = json.loads((HERE / 'pool.json').read_text())
    in_p5 = {p.split('/weights/')[0] for p in P5}
    untried, seen_r = [], set()
    for it in pool:
        if '/weights/' not in it['path']: continue
        rd = it['path'].split('/weights/')[0]
        if (it['known_map'] or 0) < 0.49 or rd in seen_r: continue
        seen_r.add(rd)
        if it['path'] not in P5:
            untried.append(it['path'])
    for c in untried[:14]:
        for al in (0.05, 0.10):
            tasks.append((f'B1_new_{Path(c).parent.parent.name[:10]}_{al}', [(p, w*(1-al)) for p, w in B1] + [(c, al)]))

    # E) B1 mixed with pure 6-model uniform soup (b2_best_pure) to bridge pure uniform stability
    bp = json.loads((HERE / 'b2_best_pure.json').read_text())
    for al in (0.2, 0.4, 0.6):
        # combine normalized
        nc = [(p, w*(1-al)) for p, w in B1] + [(p, w*al) for p, w in bp['combo']]
        # merge same paths
        merged = {}
        for p, w in nc: merged[p] = merged.get(p, 0.0) + w
        tasks.append((f'B1_pure6_{al}', list(merged.items())))

    hist_file = HERE / 'batch3_history.json'
    hist = run_batch_tasks(tasks, hist_file)
    valid = [r for r in hist.values() if 'map' in r]
    best_new = max(valid, key=lambda r: r['map'])
    materialize(best_new['combo'], HERE / 'b3_best.pt')
    (HERE / 'b3_best.json').write_text(json.dumps(best_new, indent=1))
    print(f"\nB3 BEST: {best_new['map']*100:.4f}% tag={best_new['tag']} cls={[round(c*100,2) for c in best_new['classes']]}", flush=True)
    print("B3 weights:", [(Path(p).parent.parent.name, round(w, 4)) for p, w in best_new['combo']], flush=True)
    print("\nTop 8 of B3:")
    for r in sorted(valid, key=lambda r: -r['map'])[:8]:
        print(f"  {r['map']*100:.4f}% {r['tag']} cls={[round(c*100,1) for c in r['classes']]}", flush=True)

if __name__ == '__main__':
    main()
