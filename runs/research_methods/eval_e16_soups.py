"""Build e16 soups and evaluate on GPU via container (invoked by wrapper after chown)."""
import sys, json
from pathlib import Path
import torch
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf

def soup_state(paths, weights):
    cks = [torch.load(str(p), map_location='cpu', weights_only=False) for p in paths]
    sds = [(c['model'] if c.get('model') is not None else c['ema']).float().state_dict() for c in cks]
    tot = sum(weights)
    out = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            out[k] = sum((w / tot) * sd[k] for w, sd in zip(weights, sds))
        else:
            out[k] = sds[0][k].clone()
    return out, cks[0]['model'] if cks[0].get('model') is not None else cks[0]['ema']

W = ROOT / 'runs/research_methods/runs/kd_n2_s18_e16/weights'
lb = json.loads((ROOT / 'runs/research_methods/runs/kd_n2_s18_e16/polygon_leaderboard.json').read_text())
top = [Path(r['weight']) for r in lb[:4]]
top2 = [Path(r['weight']) for r in lb[:2]]
u6 = ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'
out_dir = ROOT / 'runs/research_methods/soups/e16'
out_dir.mkdir(parents=True, exist_ok=True)

recipes = {
    'e16_top4': (top, [1, 1, 1, 1]),
    'e16_top2': (top2, [1, 1]),
    'e16s4_u6_50': (top + [u6], [1, 1, 1, 1, 4]),     # top4 sum weight 4, u6 weight 4 -> 50/50
    'e16s4_u6_25': (top + [u6], [1, 1, 1, 1, 12]),    # 25% soup, 75% u6
    'e16top2_u6_50': (top2 + [u6], [1, 1, 2]),
    'e16best_u6_50': ([top[0], u6], [1, 1]),
}
eval_root = Path('/tmp/e16_soup_evals')
eval_root.mkdir(parents=True, exist_ok=True)
results = []
for name, (paths, wts) in recipes.items():
    sd, tmpl = soup_state(paths, wts)
    m = tmpl.eval().float()
    m.load_state_dict(sd, strict=False)
    ck_save = torch.load(str(W / 'epoch7.pt'), map_location='cpu', weights_only=False)
    ck_save['model'] = m
    ck_save['ema'] = None
    ck_save['optimizer'] = None
    sp = out_dir / f'{name}.pt'
    torch.save(ck_save, str(sp))
    r = tf.polygon_eval_weight(sp, eval_root, ROOT / 'runs/obb_v8_probes/data/labels/val', eval_device='0')
    row = {'name': name, 'pt': str(sp), 'map50_95': r['map50_95'], 'class_ap': r['class_ap']}
    results.append(row)
    print(f"E16SOUP {name}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)

results.sort(key=lambda x: -x['map50_95'])
(out_dir / 'soup_results.json').write_text(json.dumps(results, indent=2))
import os
for p in out_dir.glob('*.pt'):
    os.chown(str(p), 1000, 1000)
os.chown(str(out_dir / 'soup_results.json'), 1000, 1000)
