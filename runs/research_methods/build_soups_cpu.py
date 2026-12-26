"""CPU soup builder (run as host user wxx so outputs stay wxx-owned)."""
import json, sys
from pathlib import Path
import torch

ROOT = Path('/home/wxx/my_project/bs1')
RUNS = ROOT / 'runs/research_methods/runs'
OUT = ROOT / 'runs/research_methods/soups'
OUT.mkdir(parents=True, exist_ok=True)

def soup_of(ckpt_paths, out_path, weights=None):
    cks = [torch.load(str(p), map_location='cpu', weights_only=False) for p in ckpt_paths]
    models = [c['model'] if c.get('model') is not None else c['ema'] for c in cks]
    weights = weights or [1.0 / len(models)] * len(models)
    s = sum(weights)
    weights = [w / s for w in weights]
    sd_list = [m.float().state_dict() for m in models]
    avg_sd = {}
    for k in sd_list[0]:
        v = sd_list[0][k]
        if v.is_floating_point():
            avg_sd[k] = sum(w * sd[k].float() for w, sd in zip(weights, sd_list))
        else:
            avg_sd[k] = v.clone()
    models[0].load_state_dict(avg_sd, strict=False)
    ck0 = cks[0]
    ck0['model'] = models[0]
    if 'ema' in ck0:
        ck0['ema'] = None
    torch.save(ck0, str(out_path))
    return str(out_path)

only = sys.argv[1].split(',') if len(sys.argv) > 1 else ['1', '2', '3']
names = {'1': 'fusion_kld_orig', '2': 'fusion_pcopy', '3': 'fusion_pcopy_lr5'}
manifest = {}
u6 = ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'
for idx in only:
    lb_path = RUNS / names[idx] / 'polygon_leaderboard.json'
    if not lb_path.exists():
        print('Skip missing', lb_path)
        continue
    rows = json.loads(lb_path.read_text())
    top4 = [Path(r['weight']) for r in rows[:4]]
    top2 = [Path(r['weight']) for r in rows[:2]]
    entry = {'lb_top': [r['map50_95'] for r in rows[:4]]}
    entry[f'g{idx}s4'] = soup_of(top4, OUT / f'g{idx}_top4_soup.pt')
    entry[f'g{idx}s2'] = soup_of(top2, OUT / f'g{idx}_top2_soup.pt')
    # 50/50 of top1 with u6
    entry[f'g{idx}bu6'] = soup_of([top4[0], u6], OUT / f'g{idx}_best_u6_5050.pt')
    manifest.update(entry)
# merge with existing manifest if present
mp = OUT / 'manifest.json'
old = json.loads(mp.read_text()) if mp.exists() else {}
old.update(manifest)
mp.write_text(json.dumps(old, indent=2))
print(json.dumps(old, indent=2))
