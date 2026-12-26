import torch
import sys, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    CHAMP = str(NIGHT / 'lowlr_soup/alpha0.05.pt')
    ug_hist = json.loads((HERE / 'ug_history.json').read_text())
    r2 = [r for r in ug_hist if r.get('tag', '').startswith('r2_add_')]
    best_r2 = max(r2, key=lambda r: r['map'])
    P4 = [p for p, _ in best_r2['combo']]
    print("P4 base uniform soup:", round(best_r2['map']*100, 4), [Path(p).parent.parent.name for p in P4], flush=True)

    pool = json.loads((HERE / 'pool.json').read_text())
    cands = []
    seen_runs = {p.split('/weights/')[0] for p in P4}
    for it in pool:
        if '/weights/' not in it['path']: continue
        m = it['known_map'] or 0
        rd = it['path'].split('/weights/')[0]
        if m < 0.495 or rd in seen_runs: continue
        seen_runs.add(rd)
        cands.append(it['path'])
    print("Untried run-rep candidates:", len(cands), flush=True)

    tasks = []
    # A) P4 + C0 blends (fast high-probability wins first)
    for al in (0.08, 0.15, 0.25, 0.4, 0.55):
        tasks.append((f'P4_C0_a{al}', [(p, (1-al)/len(P4)) for p in P4] + [(CHAMP, al)]))
    # B) Uniform 5th member additions (all untried run reps)
    for c in cands:
        tasks.append((f'u5_{Path(c).parent.parent.name[:14]}_{Path(c).stem}', [(p, 1.0) for p in P4] + [(c, 1.0)]))
    # C) Weighted 5th member additions (top untried)
    for c in cands[:10]:
        for al in (0.08, 0.14):
            tasks.append((f'w5_{Path(c).parent.parent.name[:10]}_{al}', [(p, (1-al)/len(P4)) for p in P4] + [(c, al)]))
    # D) Leave-one-out pruning + member weight perturbation on P4
    for i in range(len(P4)):
        sub = P4[:i] + P4[i+1:]
        tasks.append((f'prune4_d{i}', [(p, 1.0) for p in sub]))
        nc = [(p, 0.65/(len(P4)-1)) for j, p in enumerate(P4) if j != i] + [(P4[i], 0.35)]
        tasks.append((f'upw4_{i}', nc))
    # E) C0 plus two-ingredient micro additions from top untried candidates
    top8 = cands[:8]
    for i in range(min(len(top8)-1, 10)):
        c1, c2 = top8[i], top8[(i+2) % len(top8)]
        tasks.append((f'c0_pair_{i}', [(CHAMP, 0.92), (c1, 0.04), (c2, 0.04)]))
    # F) SLERP between P4 and C0
    p4_avg = [(p, 1.0/len(P4)) for p in P4]
    for t in (0.12, 0.25, 0.4):
        tasks.append((f'slerp_P4_C0_{t}', ('SLERP', p4_avg, [(CHAMP, 1.0)], t)))

    # Expand SLERP into a special marker handled below via linear approx? No - run SLERP properly in batch_runner via pre-materialized ckpt is complex;
    # instead compute SLERP here in parent BEFORE Pool starts (saves 3 temp .pt files, zero OpenMP in pool after creation issue since Pool uses spawn!)
    expanded = []
    from batch_runner import get_linear_sd, _sd
    for tag, item in [(t[0], t[1]) for t in tasks]:
        if isinstance(item, tuple) and item and item[0] == 'SLERP':
            _, c1, c2, tt = item
            sd1, sd2 = get_linear_sd(c1), get_linear_sd(c2)
            keys_f = [k for k in sd1 if sd1[k].is_floating_point()]
            n1 = math.sqrt(sum(float(torch.dot(sd1[k].reshape(-1), sd1[k].reshape(-1))) for k in keys_f))
            n2 = math.sqrt(sum(float(torch.dot(sd2[k].reshape(-1), sd2[k].reshape(-1))) for k in keys_f))
            dot = sum(float(torch.dot(sd1[k].reshape(-1), sd2[k].reshape(-1))) for k in keys_f)
            om = math.acos(max(-0.9999, min(0.9999, dot/(n1*n2))))
            c1f = math.sin((1-tt)*om)/math.sin(om)
            c2f = math.sin(tt*om)/math.sin(om)
            sd_m = {k: (sd1[k]*c1f + sd2[k]*c2f if k in keys_f else sd1[k]) for k in sd1}
            tmp_pt = HERE / f'tmp_{tag}.pt'
            full = torch.load(CHAMP, map_location='cpu', weights_only=False)
            m = full['model']; m.load_state_dict(sd_m, strict=True)
            torch.save({'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}, tmp_pt)
            expanded.append((tag, [(str(tmp_pt), 1.0)]))
        else:
            expanded.append((tag, item))

    hist_file = HERE / 'batch_history.json'
    hist = run_batch_tasks(expanded, hist_file)

    # Also include ug_history combos for overall best comparison
    ug_combos = [r for r in ug_hist if 'map' in r]
    # materialize best pure uniform and best new
    new_valid = [r for r in hist.values() if 'map' in r and not r['combo'][0][0].startswith(str(HERE / 'tmp_slerp'))]
    best_new = max(new_valid, key=lambda r: r['map'])
    pure_new = [r for r in new_valid if len(r['combo']) >= 3 and all(abs(w - 1/len(r['combo'])) < 0.01 for _, w in r['combo'])]
    best_pure = max(pure_new, key=lambda r: r['map']) if pure_new else best_new

    materialize(best_new['combo'], HERE / 'batch_best_new.pt')
    (HERE / 'batch_best_new.json').write_text(json.dumps(best_new, indent=1))
    materialize(best_pure['combo'], HERE / 'batch_best_pure.pt')
    (HERE / 'batch_best_pure.json').write_text(json.dumps(best_pure, indent=1))
    print(f"\nRESULT BEST NEW: {best_new['map']*100:.4f}% cls={[round(c*100,2) for c in best_new['classes']]} tag={best_new['tag']}", flush=True)
    print(f"RESULT BEST PURE: {best_pure['map']*100:.4f}% n={len(best_pure['combo'])} cls={[round(c*100,2) for c in best_pure['classes']]}", flush=True)

if __name__ == '__main__':
    main()
