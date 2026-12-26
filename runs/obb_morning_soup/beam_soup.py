import sys, json, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from soup_engine import SoupRunner

ROOT = HERE.parents[1]
NIGHT = ROOT / 'runs/obb_v10_night'
CHAMP = str((NIGHT / 'lowlr_soup/alpha0.05.pt').resolve())
ALPHA08 = str((NIGHT / 'rare_soup_fine2/alpha0.08.pt').resolve())
EXP0 = str((ROOT / 'runs/obb_v8_probes/exp0/weights/epoch7.pt').resolve())

pool = json.loads((HERE / 'pool.json').read_text())
# Candidate ingredients: pure training checkpoints from diverse runs, plus selected soups as seeds
cand_list = []
seen_runs = {}
for it in pool:
    if '/weights/' not in it['path']:
        continue  # skip intermediate soup alphas from ingredients, they are seeds
    m = it['known_map'] or 0
    if m < 0.495 and len(cand_list) >= 40:
        continue
    run_key = it['path'].split('/weights/')[0]
    cnt = seen_runs.get(run_key, 0)
    if cnt >= 2:
        continue
    if cnt == 1 and m < 0.508:
        continue
    seen_runs[run_key] = cnt + 1
    cand_list.append(it['path'])

# deduplicate preserve order
cand_list = list(dict.fromkeys(cand_list))
print(f"Candidate ingredients count: {len(cand_list)}", flush=True)

def norm_combo(combo):
    tot = sum(w for _, w in combo)
    return sorted([(str(Path(p).resolve()), round(w / tot, 5)) for p, w in combo if abs(w / tot) > 1e-4])

def mix_uniform(paths):
    return [(p, 1.0 / len(paths)) for p in paths]

# Diverse top runs for uniform seeds
top_diff_runs = []
seen_r = set()
for it in pool:
    if '/weights/' not in it['path']: continue
    rk = it['path'].split('/weights/')[0]
    if rk in seen_r: continue
    seen_r.add(rk)
    top_diff_runs.append(it['path'])
    if len(top_diff_runs) >= 12: break

seeds = [
    ('seed_C0', mix_uniform([CHAMP])),
    ('seed_A08', mix_uniform([ALPHA08])),
    ('seed_Uniform4', mix_uniform(top_diff_runs[:4])),
    ('seed_Uniform8', mix_uniform(top_diff_runs[:8])),
]

runner = SoupRunner(workers=4, threads=8)
runner.run([(tag, combo) for tag, combo in seeds], 'seeds_init')

def score_of(combo):
    from soup_engine import task_key
    k = task_key(combo)
    r = runner.hist.get(k)
    return r.get('map', 0) if r and 'map' in r else 0

beam = [(score_of(c), tag, norm_combo(c)) for tag, c in seeds]
beam.sort(key=lambda x: -x[0])
print("Initial beam:", [(round(m*100, 4), t, len(c)) for m, t, c in beam], flush=True)

HARD_STOP = datetime.now().replace(hour=8, minute=12, second=0, microsecond=0)
wave = 0
while datetime.now() < HARD_STOP:
    wave += 1
    # refresh candidates sorted by known_map plus exploration of underused ones
    tried_per_beam = {b[1]: set() for b in beam}
    tasks = []
    # For each beam state, propose additions from diverse candidate pool
    for rank, (m, btag, bcombo) in enumerate(beam):
        in_beam = {p for p, _ in bcombo}
        # prioritize candidates NOT yet in beam
        avail = [c for c in cand_list if c not in in_beam]
        # rotate start per beam so beams explore different candidates
        shift = (wave * 7 + rank * 5) % max(1, len(avail))
        avail_rot = avail[shift:] + avail[:shift]
        # take top-scoring few plus rotated diverse few
        pick = []
        for c in cand_list[:6]:
            if c not in in_beam and c not in pick: pick.append(c)
        for c in avail_rot:
            if len(pick) >= (10 if rank < 2 else 8): break
            if c not in pick: pick.append(c)
        alphas = [0.10, 0.22] if rank < 2 else [0.15, 0.33]
        for i, c in enumerate(pick):
            a = alphas[i % 2]
            combo = [(p, w * (1 - a)) for p, w in bcombo] + [(c, a)]
            tasks.append((f'w{wave}_b{rank}_a{a}_c{Path(c).parent.parent.name[:14]}_{Path(c).stem}', norm_combo(combo)))
        # also add pure uniform soup of beam's best ingredients + candidate (equal weights)
        if rank >= 2:
            core_paths = [p for p, _ in bcombo]
            for c in pick[:4]:
                combo = mix_uniform(core_paths + [c])
                tasks.append((f'w{wave}_unif_b{rank}_{Path(c).parent.parent.name[:10]}', norm_combo(combo)))

    print(f"\n=== Wave {wave}: {len(tasks)} candidate soups, time={datetime.now().strftime('%H:%M:%S')} ===", flush=True)
    runner.run(tasks, f'wave{wave}')

    # Collect elite beam states: top historical unique combinations
    all_states = []
    for k, r in runner.hist.items():
        if 'map' not in r: continue
        nc = norm_combo(r['combo'])
        # skip trivial single original checkpoints
        all_states.append((r['map'], r['tag'], nc, len(nc), r.get('classes')))
    all_states.sort(key=lambda x: -x[0])
    # diversify beam: avoid near-identical weight vectors
    new_beam = []
    for st in all_states:
        m, tag, nc, ncomp, cls = st
        dup = False
        for bm, btag, bnc in new_beam:
            # compare shared weights L1 diff
            d1 = dict(bnc); d2 = dict(nc)
            l1 = sum(abs(d1.get(p, 0) - d2.get(p, 0)) for p in set(d1) | set(d2))
            if l1 < 0.25:
                dup = True
                break
        if dup: continue
        new_beam.append(st[:3])
        if len(new_beam) >= 4: break
    # ensure 4th slot can hold a non-C0 pure-checkpoint soup if decent
    non_c0 = [st for st in all_states if all(p != CHAMP for p, _ in st[2]) and st[0] >= all_states[0][0] - 0.004]
    if non_c0 and all(any(p == CHAMP for p, _ in b[2]) for b in new_beam[:3]):
        best_nc = non_c0[0]
        if all(best_nc[0] > b[0] or True for b in new_beam):
            # replace last if its score is not higher
            if new_beam and new_beam[-1][0] <= best_nc[0] + 0.002:
                new_beam[-1] = best_nc[:3]
    beam = new_beam
    print(f"=== Wave {wave} top states ===", flush=True)
    for m, tag, nc in all_states[:8]:
        nc_comp = [(Path(p).parent.parent.name + '/' + Path(p).stem, w) for p, w in nc]
        print(f"  {m*100:.4f}% (n={len(nc)}): {[(c, round(w,3)) for c, w in nc_comp]}", flush=True)
    # save best checkpoint so far immediately (both best overall and best non-pure-C0)
    import torch
    from soup_engine import _get_sd
    overall_best = max((r for r in runner.hist.values() if 'map' in r), key=lambda r: r['map'])
    def write_combo_ckpt(combo, out_path):
        tot = sum(w for _, w in combo)
        combo_n = [(p, w/tot) for p, w in combo]
        sds = [_get_sd(p) for p, _ in combo_n]
        merged = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                acc = torch.zeros_like(sds[0][k])
                for sd, (_, w) in zip(sds, combo_n):
                    acc.add_(sd[k], alpha=w)
                merged[k] = acc
            else:
                merged[k] = sds[0][k]
        full = torch.load(CHAMP, map_location='cpu', weights_only=False)
        m = full['model']
        m.load_state_dict(merged, strict=True)
        ck = {'model': m, 'ema': None, 'optimizer': None, 'epoch': -1, 'updates': 0}
        torch.save(ck, out_path)

    write_combo_ckpt(overall_best['combo'], HERE / 'best_current.pt')
    (HERE / 'best_current.json').write_text(json.dumps(overall_best, indent=1))
    non_c0_list = [r for r in runner.hist.values() if 'map' in r and all(p != CHAMP for p, _ in r['combo'])]
    if non_c0_list:
        nb = max(non_c0_list, key=lambda r: r['map'])
        write_combo_ckpt(nb['combo'], HERE / 'best_non_c0.pt')
        (HERE / 'best_non_c0.json').write_text(json.dumps(nb, indent=1))
print("BEAM SEARCH DONE", datetime.now().strftime('%H:%M:%S'), flush=True)
