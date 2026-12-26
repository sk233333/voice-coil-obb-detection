import sys, json
from pathlib import Path
import torch
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf
W = ROOT / 'runs/research_methods/runs/kd_n2_s18_e16/weights'
u6 = ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'
out_dir = ROOT / 'runs/research_methods/soups/e16'
eval_root = Path('/tmp/e16_soup_refine')
eval_root.mkdir(parents=True, exist_ok=True)
ck_tmpl = torch.load(str(W/'epoch10.pt'), map_location='cpu', weights_only=False)

def blend(items):
    tot = sum(w for _, w in items)
    loaded = [(torch.load(str(p), map_location='cpu', weights_only=False), w) for p, w in items]
    sds = [(ck.get('model') if ck.get('model') is not None else ck.get('ema')).float().state_dict() for ck, _ in loaded]
    out = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            out[k] = sum((w/tot)*sd[k] for sd, (_, w) in zip(sds, loaded))
        else:
            out[k] = sds[0][k].clone()
    return out

top4 = [(W/'epoch10.pt',1),(W/'epoch14.pt',1),(W/'epoch11.pt',1),(W/'epoch15.pt',1)]
top2 = [(W/'epoch10.pt',1),(W/'epoch14.pt',1)]
top3 = [(W/'epoch10.pt',1),(W/'epoch14.pt',1),(W/'epoch11.pt',1)]
recipes = {
    'r_top4_u6_60': top4 + [(u6, 6)],
    'r_top4_u6_70': top4 + [(u6, 7*4/3)],
    'r_top2_u6_65': top2 + [(u6, 2*35/65)],
    'r_top3_u6_65': top3 + [(u6, 3*35/65)],
    'r_top4_u6_65_exact': [(W/'epoch10.pt',2),(W/'epoch14.pt',2),(W/'epoch11.pt',2),(W/'epoch15.pt',2),(u6, 4*35/65)],
    'r_top4_u6_65_g2e10': top4 + [(u6, 4*30/65), (W/'epoch10.pt', 0)],  # placeholder replaced below
}
recipes.pop('r_top4_u6_65_g2e10')
# extra: mix a little epoch12 (cls3 38.52) or epoch8 (cls3 37.4, cls1 26.8)
recipes['r_top4_ep8_u6'] = top4 + [(W/'epoch8.pt', 2), (u6, 5)]
recipes['r_top4_ep14x2_u6'] = [(W/'epoch10.pt',2),(W/'epoch14.pt',4),(W/'epoch11.pt',2),(W/'epoch15.pt',2),(u6, 10*35/65)]

rows = []
for name, items in recipes.items():
    sd = blend(items)
    m0 = ck_tmpl.get('model') or ck_tmpl.get('ema')
    m = m0.eval().float()
    m.load_state_dict(sd, strict=False)
    ck = dict(ck_tmpl); ck['model'] = m; ck['ema'] = None; ck['optimizer'] = None
    sp = out_dir / f'{name}.pt'
    torch.save(ck, str(sp))
    r = tf.polygon_eval_weight(sp, eval_root, ROOT/'runs/obb_v8_probes/data/labels/val', eval_device='0')
    rows.append({'name': name, 'pt': str(sp), 'map50_95': r['map50_95'], 'class_ap': r['class_ap']})
    print(f"REFINE {name}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)
rows.sort(key=lambda x: -x['map50_95'])
(out_dir/'refine_results.json').write_text(json.dumps(rows, indent=2))
print('BEST_REFINE', rows[0], flush=True)
