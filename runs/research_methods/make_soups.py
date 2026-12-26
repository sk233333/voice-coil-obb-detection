"""Build uniform weight soups from top-k polygon-verified checkpoints of each group."""
import json
from pathlib import Path
import torch

ROOT = Path('/home/wxx/my_project/bs1')
RUNS = ROOT / 'runs/research_methods/runs'
OUT = ROOT / 'runs/research_methods/soups'
OUT.mkdir(parents=True, exist_ok=True)

def soup_of(ckpt_paths, out_path, extra=None):
    cks = [torch.load(str(p), map_location='cpu', weights_only=False) for p in ckpt_paths]
    models = [c['model'] if 'model' in c and c['model'] is not None else c['ema'] for c in cks]
    sd_list = [m.float().state_dict() for m in models]
    avg_sd = {}
    for k in sd_list[0]:
        v = sd_list[0][k]
        if v.is_floating_point():
            avg_sd[k] = sum(sd[k].float() for sd in sd_list) / len(sd_list)
        else:
            avg_sd[k] = v.clone()
    models[0].load_state_dict(avg_sd, strict=False)
    ck0 = cks[0]
    ck0['model'] = models[0]
    if 'ema' in ck0:
        ck0['ema'] = None
    torch.save(ck0, str(out_path))
    print('Saved', out_path)

summary = {}
for idx, name in enumerate(['fusion_kld_orig', 'fusion_pcopy', 'fusion_pcopy_lr5'], start=1):
    lb_path = RUNS / name / 'polygon_leaderboard.json'
    if not lb_path.exists():
        print('Missing leaderboard:', lb_path)
        continue
    rows = json.loads(lb_path.read_text())
    top = rows[:4]
    ck_paths = [Path(r['weight']) for r in top]
    print(f'Group {idx} {name}: top4 scores = {[round(r["map50_95"]*100,3) for r in top]}')
    sp4 = OUT / f'g{idx}_top4_soup.pt'
    soup_of(ck_paths, sp4)
    entry = {'top4_paths': [str(p) for p in ck_paths], 'top4_scores': [r['map50_95'] for r in top], 'soup4': str(sp4)}
    # also soup of best single + u6 (50/50) for stability diversity
    sp_u6 = OUT / f'g{idx}_best_u6_5050.pt'
    soup_of([ck_paths[0], ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'], sp_u6)
    entry['best_u6_5050'] = str(sp_u6)
    summary[f'g{idx}'] = entry
(OUT / 'soups.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
