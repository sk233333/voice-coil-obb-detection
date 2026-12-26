import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    CHAMP = str(NIGHT / 'lowlr_soup/alpha0.05.pt')
    b3 = json.loads((HERE / 'b3_best.json').read_text())
    B3 = b3['combo']
    # find the refine4 candidate path from b3 tag B1_new_refine4_0.05 in history
    h3 = json.loads((HERE / 'batch3_history.json').read_text())
    rf = [r for r in h3 if r['tag'] == 'B1_new_refine4_0.05'][0]
    # extract the added path (weight ~0.05, not in B3 paths)
    b3_paths = {p for p, _ in B3}
    add_src = [p for p, _ in rf['combo'] if p not in b3_paths][0]

    tasks = []
    # 1) Stack add_src onto B3 at small alpha
    for al in (0.02, 0.035, 0.05, 0.07):
        tasks.append((f'B3_plusRF_{al}', [(p, w*(1-al)) for p, w in B3] + [(add_src, al)]))
    # 2) Fine coordinate tuning on B3 (small steps 0.02, 0.03)
    for i in range(len(B3)):
        for delta in (-0.03, -0.015, 0.015, 0.03):
            p0, w0 = B3[i]
            wi = w0 + delta
            if wi <= 0.05 or wi >= 0.5: continue
            rs = (1 - wi) / (1 - w0)
            nc = [(p, (w*rs if j != i else wi)) for j, (p, w) in enumerate(B3)]
            tasks.append((f'B3c_s{i}_{delta:+}', nc))
    # 3) B3 + tiny C0 blend to boost cls4 (C0 has 4=5.0 vs B3 4=4.49)
    for al in (0.04, 0.08, 0.12):
        tasks.append((f'B3_C0_tiny_{al}', [(p, w*(1-al)) for p, w in B3] + [(CHAMP, al)]))

    hist_file = HERE / 'batch4_history.json'
    hist = run_batch_tasks(tasks, hist_file)
    valid = [r for r in hist.values() if 'map' in r]
    # include b3 in global comparison
    all_c = valid + [b3]
    best_all = max(all_c, key=lambda r: r['map'])
    # also keep pure uniform 6 best
    bp6 = json.loads((HERE / 'b2_best_pure.json').read_text())

    materialize(best_all['combo'], HERE / 'final_best_score.pt')
    (HERE / 'final_best_score.json').write_text(json.dumps(best_all, indent=1))
    materialize(bp6['combo'], HERE / 'final_pure_uniform6.pt')
    print(f"\nFINAL BEST: {best_all['map']*100:.4f}% tag={best_all['tag']} cls={[round(c*100,2) for c in best_all['classes']]}", flush=True)
    print("FINAL BEST weights:", [(Path(p).parent.parent.name, round(w, 4)) for p, w in best_all['combo']], flush=True)
    for r in sorted(all_c, key=lambda r: -r['map'])[:5]:
        print(f"  top5: {r['map']*100:.4f}% {r['tag']}", flush=True)

if __name__ == '__main__':
    main()
