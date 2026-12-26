import sys, json, glob
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from batch_runner import run_batch_tasks, materialize, key_of

def main():
    NIGHT = (HERE.parent / 'obb_v10_night').resolve()
    C0 = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
    U6 = json.loads((HERE / 'b2_best_pure.json').read_text())['combo']
    B3 = json.loads((HERE / 'final_best_score.json').read_text())['combo']

    tasks = []
    # 1) Leave-one-out (6)
    for i in range(len(U6)):
        sub = [(p, w) for j, (p, w) in enumerate(U6) if j != i]
        tasks.append((f'U6_drop{i}', sub))
    # also pure 5-member without distill_loader117 (index 0)
    # 2) Replace member with sibling epoch (same run dir)
    for i, (p, w) in enumerate(U6):
        pp = Path(p)
        wd = pp.parent
        for sib in ('epoch0.pt', 'epoch1.pt', 'epoch2.pt', 'last.pt'):
            sp = wd / sib
            if sp.name != pp.name and sp.exists():
                nc = [(q, (w if j == i else wj)) for j, (q, wj) in enumerate(U6)]
                nc[i] = (str(sp), w)
                tasks.append((f'U6_swap{i}_{sp.stem}', nc))
    # 3) Coordinate perturbations on U6
    for i in range(len(U6)):
        for delta in (-0.05, -0.025, 0.025, 0.05):
            p0, w0 = U6[i]
            wi = w0 + delta
            if wi <= 0.03 or wi >= 0.5:
                continue
            rs = (1 - wi) / (1 - w0)
            nc = [(p, (w * rs if j != i else wi)) for j, (p, w) in enumerate(U6)]
            tasks.append((f'U6c_s{i}_{delta:+}', nc))
    # 4) Add external candidates to U6 at alpha (0.04, 0.08)
    ext = [
        'rare_rotate/refine4/weights/epoch0.pt',
        'rare_rotate/refine_from51/weights/epoch0.pt',
        'color_rotate/train_color/weights/epoch0.pt',
        'lowlr_soup/alpha0.05.pt',
        'rare_rotate/lowlr1/weights/epoch0.pt',
        'joint_rare/rare/weights/epoch0.pt',
        'rare_rotate/lowlr08/train/weights/epoch0.pt',
        'fullunfreeze51/train/weights/epoch0.pt',
        'distill13/train/weights/epoch1.pt',
        'refine_mirror_n_14/weights/last.pt',
        'refine_mirror_n_26/weights/epoch8.pt',
        'multi_current/train/weights/epoch0.pt',
    ]
    for ep in ext:
        ep_full = str((NIGHT / ep).resolve())
        for al in (0.04, 0.08):
            parts = ep.replace('/weights/', '/').split('/')
            tasks.append((f'U6_add_{parts[0]}_{parts[-1][:-3]}_{al}',
                          [(p, w * (1 - al)) for p, w in U6] + [(ep_full, al)]))
    # 5) Blends U6 with B3 and C0
    for al in (0.2, 0.35, 0.5, 0.65, 0.8):
        comb = {}
        for p, w in U6: comb[p] = comb.get(p, 0) + w * (1 - al)
        for p, w in B3: comb[p] = comb.get(p, 0) + w * al
        tasks.append((f'U6_B3_{al}', list(comb.items())))
    for al in (0.08, 0.15, 0.25, 0.4):
        tasks.append((f'U6_C0_{al}', [(p, w * (1 - al)) for p, w in U6] + [(C0, al)]))

    # Pre-populate unified cache of all known evaluated combos
    known = {}
    for f in glob.glob(str(HERE / '*history*.json')):
        for r in json.loads(Path(f).read_text()):
            if 'key' in r and 'map' in r and 'combo' in r:
                known[r['key']] = r
    hist_file = HERE / 'u6_r1_history.json'
    # keep known + existing r1
    if hist_file.exists():
        for r in json.loads(hist_file.read_text()):
            if 'key' in r and 'map' in r and 'combo' in r:
                known[r['key']] = r
    hist_file.write_text(json.dumps(list(known.values())))
    print(f"Preloaded {len(known)} known results", flush=True)

    hist = run_batch_tasks(tasks, hist_file)
    all_valid = [r for r in hist.values() if 'map' in r and 'combo' in r]
    best_all = max(all_valid, key=lambda r: r['map'])
    print(f"\nOVERALL BEST: {best_all['map']*100:.4f}% ({best_all['tag']}) map50={best_all['map50']*100:.3f} cls={[round(c*100,2) for c in best_all['classes']]}", flush=True)
    r1_keys = {key_of(c)[0] for _, c in tasks}
    r1_valid = [r for r in all_valid if r['key'] in r1_keys]
    print("Top 12 of U6-R1:", flush=True)
    for r in sorted(r1_valid, key=lambda r: -r['map'])[:12]:
        print(f"  {r['map']*100:.4f}% map50={r['map50']*100:.2f} {r['tag']} cls={[round(c*100,2) for c in r['classes']]}", flush=True)
    (HERE / 'u6_r1_best.json').write_text(json.dumps(best_all, indent=1))
    if best_all['map'] > 0.5205624492015574:
        materialize(best_all['combo'], HERE / 'u6_r1_best.pt')
        print("SAVED new champion u6_r1_best.pt!", flush=True)

if __name__ == '__main__':
    main()
