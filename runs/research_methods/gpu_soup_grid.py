"""Fast in-memory native weight-soup grid evaluation on GPU using official polygon protocol.
Run inside chroot container on GPU.
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

S = ROOT / 'runs/research_methods/soups'
lbA = json.loads((ROOT / 'runs/research_methods/runs/kd_n2_s18/polygon_leaderboard.json').read_text())
SOURCES = {
    'u6': str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'),
    'c0': str(ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'),
    's2': str(ROOT / 'runs/obb_v10_night/refine_n_transfer_01/weights/epoch4.pt'),
    'kdA1': lbA[0]['weight'],
    'kdAs4': str(S / 'kdA_top4_soup.pt'),
    'g2c23': str(S / 'g2_c23_soup.pt'),
    'g2bu6': str(S / 'g2_best_u6_5050.pt'),
    'plCs4': str(S / 'plC_top4_soup.pt'),
}

# Load template model (u6) and source state_dicts once
ck0 = torch.load(SOURCES['u6'], map_location='cpu', weights_only=False)
model = ck0['model'].eval().float()
sd_list = {k: torch.load(p, map_location='cpu', weights_only=False) for k, p in SOURCES.items()}
def get_sd(ck):
    m = ck.get('model') if ck.get('model') is not None else ck.get('ema')
    return m.float().state_dict()
sds = {k: get_sd(ck) for k, ck in sd_list.items()}

images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
labels_dir = ROOT / 'runs/obb_v8_probes/data/labels/val'
targets, gt, split_sha = ev.load_gt(images, labels_dir)
yolo = YOLO(str(SOURCES['u6']), task='obb')

import tempfile, copy
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf

def eval_sd(sd, tag):
    # Fresh deepcopy avoids in-place BN fusion pollution from prior predict calls
    m_inst = copy.deepcopy(ck0['model']).eval().float()
    m_inst.load_state_dict(sd, strict=False)
    tmp_dir = Path('/tmp/soup_grid_tmp')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = tmp_dir / f'{tag}.pt'
    ck_save = dict(ck0)
    ck_save['model'] = m_inst
    ck_save['ema'] = None
    ck_save['optimizer'] = None
    torch.save(ck_save, str(tmp_pt))
    r = tf.polygon_eval_weight(tmp_pt, tmp_dir / 'evals', labels_dir, eval_device='0')
    tmp_pt.unlink(missing_ok=True)
    return r['map50_95'], [round(x * 100, 2) for x in r['class_ap']]

def blend(weights):
    tot = sum(weights.values())
    out = {}
    for key in sds[next(iter(weights))]:
        v = sds[next(iter(weights))][key]
        if v.is_floating_point():
            acc = torch.zeros_like(v)
            for k, w in weights.items():
                acc = acc + (w / tot) * sds[k][key]
            out[key] = acc
        else:
            out[key] = v.clone()
    return out

recipes = {
    'u6_ref': {'u6': 1},
    'kdAs4_u6_50_50': {'kdAs4': 0.5, 'u6': 0.5},
    'kdAs4_u6_35_65': {'kdAs4': 0.35, 'u6': 0.65},
    'kdAs4_u6_65_35': {'kdAs4': 0.65, 'u6': 0.35},
    'kdAs4_u6_c0_50_25_25': {'kdAs4': 0.5, 'u6': 0.25, 'c0': 0.25},
    'kdAs4_u6_c0_40_40_20': {'kdAs4': 0.4, 'u6': 0.4, 'c0': 0.2},
    'kdAs4_u6_s2_50_25_25': {'kdAs4': 0.5, 'u6': 0.25, 's2': 0.25},
    'kdAs4_u6_s2_40_40_20': {'kdAs4': 0.4, 'u6': 0.4, 's2': 0.2},
    'kdAs4_u6_g2c23_40_40_20': {'kdAs4': 0.4, 'u6': 0.4, 'g2c23': 0.2},
    'kdAs4_u6_g2c23_50_25_25': {'kdAs4': 0.5, 'u6': 0.25, 'g2c23': 0.25},
    'kdAs4_u6_g2bu6_40_40_20': {'kdAs4': 0.4, 'u6': 0.4, 'g2bu6': 0.2},
    'kdA1_u6_s2_50_25_25': {'kdA1': 0.5, 'u6': 0.25, 's2': 0.25},
    'kdAs4_c0_50_50': {'kdAs4': 0.5, 'c0': 0.5},
    'kdAs4_u6_c0_s2_40_30_15_15': {'kdAs4': 0.4, 'u6': 0.3, 'c0': 0.15, 's2': 0.15},
    'kdAs4_u6_c0_s2_30_40_15_15': {'kdAs4': 0.3, 'u6': 0.4, 'c0': 0.15, 's2': 0.15},
}

results = []
t0 = time.time()
out_dir = ROOT / 'runs/research_methods/soups/grid'
out_dir.mkdir(parents=True, exist_ok=True)
for name, w in recipes.items():
    m, cls = eval_sd(blend(w), name)
    results.append({'name': name, 'weights': w, 'map50_95': m, 'class_ap': cls})
    print(f'{name}: mAP={m*100:.4f}% cls={cls} ({time.time()-t0:.0f}s)', flush=True)

results.sort(key=lambda r: -r['map50_95'])
# Save top 5 as clean .pt files
for rank, r in enumerate(results[:5]):
    sd = blend(r['weights'])
    ck = {'model': model, 'ema': None, 'train_args': ck0.get('train_args'), 'names': ck0.get('names')}
    model.load_state_dict(sd, strict=False)
    sp = out_dir / f'top{rank+1}_{r["name"]}_{r["map50_95"]*100:.4f}.pt'
    torch.save(ck, str(sp))
    r['saved_pt'] = str(sp)
    print('SAVED', sp, flush=True)

import os
os.chown(str(out_dir), 1000, 1000)
(ROOT / 'runs/research_methods/soups/grid_results.json').write_text(json.dumps(results, indent=2))
os.chown(str(ROOT / 'runs/research_methods/soups/grid_results.json'), 1000, 1000)
print('TOP5:', [(r['name'], round(r['map50_95']*100, 4)) for r in results[:5]], flush=True)
