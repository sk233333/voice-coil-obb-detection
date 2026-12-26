"""Build e16 late-epoch soups and evaluate on GPU (run inside chroot)."""
import sys, json, os
from pathlib import Path
import torch
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf

W = ROOT / 'runs/research_methods/runs/kd_n2_s18_e16/weights'
u6 = ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'
c0 = ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'
out_dir = ROOT / 'runs/research_methods/soups/e16'
out_dir.mkdir(parents=True, exist_ok=True)
eval_root = Path('/tmp/e16_soup_evals')
eval_root.mkdir(parents=True, exist_ok=True)

ck_tmpl = torch.load(str(W / 'epoch7.pt'), map_location='cpu', weights_only=False)

def blend_sds(items):
    # items: list of (path, weight)
    tot = sum(w for _, w in items)
    loaded = [(torch.load(str(p), map_location='cpu', weights_only=False), w) for p, w in items]
    sd0 = (loaded[0][0].get('model') or loaded[0][0].get('ema')).float().state_dict()
    out = {}
    for k in sd0:
        v = sd0[k]
        if v.is_floating_point():
            acc = torch.zeros_like(v)
            for ck, w in loaded:
                m = ck.get('model') if ck.get('model') is not None else ck.get('ema')
                acc = acc + (w / tot) * m.float().state_dict()[k]
            out[k] = acc
        else:
            out[k] = v.clone()
    return out

recipes = {
    'top4': [(W/'epoch10.pt',1),(W/'epoch14.pt',1),(W/'epoch11.pt',1),(W/'epoch15.pt',1)],
    'top2': [(W/'epoch10.pt',1),(W/'epoch14.pt',1)],
    'late6': [(W/f'epoch{i}.pt',1) for i in range(10,16)],
    'top4_u6_50': [(W/'epoch10.pt',1),(W/'epoch14.pt',1),(W/'epoch11.pt',1),(W/'epoch15.pt',1),(u6,4)],
    'top4_u6_40': [(W/'epoch10.pt',2),(W/'epoch14.pt',2),(W/'epoch11.pt',2),(W/'epoch15.pt',2),(u6,12)],
    'top4_u6_65': [(W/'epoch10.pt',2),(W/'epoch14.pt',2),(W/'epoch11.pt',2),(W/'epoch15.pt',2),(u6,3.53)],
    'late6_u6_50': [(W/f'epoch{i}.pt',1) for i in range(10,16)] + [(u6,6)],
    'e10_u6_50': [(W/'epoch10.pt',1),(u6,1)],
    'top4_u6_c0_40_40_20': [(W/'epoch10.pt',2),(W/'epoch14.pt',2),(W/'epoch11.pt',2),(W/'epoch15.pt',2),(u6,8),(c0,4)],
}

results = []
for name, items in recipes.items():
    sd = blend_sds(items)
    m0 = ck_tmpl.get('model') if ck_tmpl.get('model') is not None else ck_tmpl.get('ema')
    m = m0.eval().float()
    m.load_state_dict(sd, strict=False)
    ck = dict(ck_tmpl)
    ck['model'] = m
    ck['ema'] = None
    ck['optimizer'] = None
    sp = out_dir / f'{name}.pt'
    torch.save(ck, str(sp))
    r = tf.polygon_eval_weight(sp, eval_root, ROOT / 'runs/obb_v8_probes/data/labels/val', eval_device='0')
    row = {'name': name, 'pt': str(sp), 'map50_95': r['map50_95'], 'class_ap': r['class_ap']}
    results.append(row)
    print(f"E16SOUP {name}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)

results.sort(key=lambda x: -x['map50_95'])
(out_dir / 'soup_results.json').write_text(json.dumps(results, indent=2))
print('BEST E16 SOUP:', results[0], flush=True)
