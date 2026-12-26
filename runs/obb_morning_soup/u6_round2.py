import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize, key_of

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    C0 = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
    U6 = json.loads((HERE / 'b2_best_pure.json').read_text())['combo']
    B3 = json.loads((HERE / 'final_best_score.json').read_text())['combo']
    prev_best = json.loads((HERE / 'u6_r1_best.json').read_text())
    NEW6 = prev_best['combo']

    def mix_ab(al):
        comb = {}
        for p, w in U6: comb[p] = comb.get(p, 0) + w * (1 - al)
        for p, w in B3: comb[p] = comb.get(p, 0) + w * al
        return list(comb.items())

    tasks = []
    # A) blend ratio sweep U6->B3
    for al in (0.58, 0.62, 0.68, 0.72, 0.75):
        tasks.append((f'UB_al_{al}', mix_ab(al)))
    # B) Coordinate perturbations on NEW6
    for i in range(len(NEW6)):
        for delta in (-0.02, -0.01, 0.01, 0.02):
            p0, w0 = NEW6[i]
            wi = w0 + delta
            if wi <= 0.02 or wi >= 0.5:
                continue
            rs = (1 - wi) / (1 - w0)
            nc = [(p, (w * rs if j != i else wi)) for j, (p, w) in enumerate(NEW6)]
            tasks.append((f'N6c_s{i}_{delta:+}', nc))
    # C) Mix C0 into U6-B3 mixes at tiny alpha to lift cls4 / map50
    for base_al in (0.0, 0.35, 0.65):
        base = NEW6 if base_al == 0 else (mix_ab(0.35) if base_al == 0.65 else mix_ab(0.5))
        for c_al in (0.03, 0.06, 0.10):
            tasks.append((f'B{base_al}_plusC0_{c_al}', [(p, w * (1 - c_al)) for p, w in base] + [(C0, c_al)]))

    hist_file = HERE / 'u6_r2_history.json'
    known = {}
    if hist_file.exists():
        for r in json.loads(hist_file.read_text()):
            if 'key' in r and 'map' in r and 'combo' in r:
                known[r['key']] = r
    hist_file.write_text(json.dumps(list(known.values())))
    hist = run_batch_tasks(tasks, hist_file)

    # Global comparison across r1 and r2 and previous best
    glob_best = max([r for r in hist.values() if 'map' in r] + [prev_best], key=lambda r: r['map'])
    r2_keys = {key_of(c)[0] for _, c in tasks}
    r2_valid = [r for r in hist.values() if r.get('key') in r2_keys and 'map' in r]
    print("\nTop 10 of U6-R2:", flush=True)
    for r in sorted(r2_valid, key=lambda r: -r['map'])[:10]:
        print(f"  {r['map']*100:.4f}% map50={r['map50']*100:.2f} {r['tag']} cls={[round(c*100,2) for c in r['classes']]}", flush=True)
    print(f"GLOBAL BEST NOW: {glob_best['map']*100:.4f}% ({glob_best['tag']}) cls={[round(c*100,2) for c in glob_best['classes']]}", flush=True)
    (HERE / 'u6_r2_best.json').write_text(json.dumps(glob_best, indent=1))
    materialize(glob_best['combo'], HERE / 'u6_r2_best.pt')

if __name__ == '__main__':
    main()
