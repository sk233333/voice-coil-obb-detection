import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    CHAMP = str(NIGHT / 'lowlr_soup/alpha0.05.pt')
    b1 = json.loads((HERE / 'batch_best_new.json').read_text())
    U5 = [p for p, _ in b1['combo']]
    print("Starting U5:", round(b1['map']*100, 4), U5, flush=True)

    pool = json.loads((HERE / 'pool.json').read_text())
    u5_runs = {p.split('/weights/')[0] for p in U5}
    cands, seen_runs = [], set()
    for it in pool:
        if '/weights/' not in it['path']: continue
        m = it['known_map'] or 0
        rd = it['path'].split('/weights/')[0]
        if m < 0.49 or rd in seen_runs: continue
        seen_runs.add(rd)
        cands.append(it['path'])
    untried = [c for c in cands if c not in U5]
    print("Untried cands:", len(untried), flush=True)

    tasks = []
    # A) U5 + C0 blends first (fast potential winner)
    for al in (0.1, 0.2, 0.35, 0.5):
        tasks.append((f'U5_C0_{al}', [(p, (1-al)/len(U5)) for p in U5] + [(CHAMP, al)]))
    # B) Uniform 6th member
    for c in untried:
        tasks.append((f'u6_{Path(c).parent.parent.name[:14]}', [(p, 1.0) for p in U5] + [(c, 1.0)]))
    # C) Swap 1 slot of U5 with top untried candidates
    for slot in range(len(U5)):
        for c in untried[:6]:
            nc = U5[:slot] + [c] + U5[slot+1:]
            if len(set(nc)) < len(nc): continue
            tasks.append((f'swap{slot}_{Path(c).parent.parent.name[:10]}', [(p, 1.0) for p in nc]))
    # D) Neighbor epoch swaps for the newly added member (U5[4]) and other slots from same run
    new_p = U5[-1]
    run_dir = Path(new_p).parent.parent
    eps = sorted((run_dir / 'weights').glob('epoch*.pt'))
    for ep in eps:
        if str(ep.resolve()) not in U5:
            nc = U5[:-1] + [str(ep.resolve())]
            tasks.append((f'ep_swap_last_{ep.stem}', [(p, 1.0) for p in nc]))
    # E) Non-uniform weight emphasis on U5 members
    for slot in range(len(U5)):
        nc = [(p, 0.30 if j == slot else 0.175) for j, p in enumerate(U5)]
        tasks.append((f'upw5_{slot}', nc))
    # F) Drop-one (leave-one-out) on U5 (pure 4-model soup)
    for i in range(len(U5)):
        sub = U5[:i] + U5[i+1:]
        tasks.append((f'drop5_{i}', [(p, 1.0) for p in sub]))

    hist_file = HERE / 'batch2_history.json'
    hist = run_batch_tasks(tasks, hist_file)
    new_valid = [r for r in hist.values() if 'map' in r]
    best_new = max(new_valid, key=lambda r: r['map'])
    pure_new = [r for r in new_valid if all(abs(w - 1/len(r['combo'])) < 0.01 for _, w in r['combo'])]
    best_pure = max(pure_new, key=lambda r: r['map']) if pure_new else best_new

    # compare with U5 and C0 to pick global best
    all_c = [best_new, best_pure, b1, {'map': 0.518772179925664, 'combo': [(CHAMP, 1.0)], 'classes': b1['classes'], 'tag': 'C0'}]
    global_best = max(all_c, key=lambda r: r['map'])
    materialize(global_best['combo'], HERE / 'b2_best_overall.pt')
    (HERE / 'b2_best_overall.json').write_text(json.dumps(global_best, indent=1))
    materialize(best_pure['combo'], HERE / 'b2_best_pure.pt')
    (HERE / 'b2_best_pure.json').write_text(json.dumps(best_pure, indent=1))
    print(f"\nB2 GLOBAL BEST: {global_best['map']*100:.4f}% tag={global_best['tag']} cls={[round(c*100,2) for c in global_best['classes']]}", flush=True)
    print(f"B2 PURE BEST: {best_pure['map']*100:.4f}% n={len(best_pure['combo'])} cls={[round(c*100,2) for c in best_pure['classes']]}", flush=True)

if __name__ == '__main__':
    main()
