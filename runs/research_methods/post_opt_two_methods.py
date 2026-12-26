"""Post-process the 5 two-method fine-tuning groups: top-K soups + fixed blends with best52 soup."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/research_methods'))
import train_fusion_finetune as tf  # noqa: E402

RUNS = ROOT / 'runs/research_methods/runs'
OUT = ROOT / 'runs/research_methods/soups/opt2m'
OUT.mkdir(parents=True, exist_ok=True)
BEST52 = ROOT / 'runs/research_methods/soups/e16/r_top2_u6_65.pt'
GROUPS = [
    'opt1_kld_on_best52',
    'opt2_report_s06_u6',
    'opt2_report_s06_on_best52',
    'opt_ld3_gentle_on_best52',
    'opt_ld2_pure_pc_on_best52',
]


def load_sd(p):
    ck = torch.load(str(p), map_location='cpu', weights_only=False)
    m = ck.get('model') if ck.get('model') is not None else ck.get('ema')
    return ck, m.float().state_dict()


def make_soup(items, out_path):
    loaded = [(load_sd(p), w) for p, w in items]
    sds = [sd for (_, sd), _ in loaded]
    tot = sum(w for _, w in items)
    out_sd = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            out_sd[k] = sum((w / tot) * sd[k] for sd, (_, w) in zip(sds, items))
        else:
            out_sd[k] = sds[0][k].clone()
    ck0 = loaded[0][0][0]
    m0 = ck0.get('model') if ck0.get('model') is not None else ck0.get('ema')
    m = m0.eval().float()
    m.load_state_dict(out_sd, strict=False)
    if hasattr(m, 'criterion'):
        m.criterion = None
    ck = {k: v for k, v in ck0.items() if k not in ('model', 'ema', 'optimizer', 'scaler')}
    ck['model'] = m
    ck['ema'] = None
    ck['optimizer'] = None
    ck['epoch'] = -1
    ck['best_fitness'] = None
    if not isinstance(ck.get('train_args'), dict):
        ck['train_args'] = {}
    torch.save(ck, str(out_path))
    return out_path


rows = []
eval_root = OUT / 'eval'
eval_root.mkdir(exist_ok=True)
for g in GROUPS:
    lb_path = RUNS / g / 'polygon_leaderboard.json'
    if not lb_path.exists():
        print('MISSING', lb_path, flush=True)
        continue
    lb = json.loads(lb_path.read_text())
    print(f'GROUP {g} TOP3:', [(round(r['map50_95']*100, 4), r['weight'].split('/')[-1],
          [round(x*100, 2) for x in r['class_ap']]) for r in lb[:3]], flush=True)
    eps = sorted(lb, key=lambda r: int(Path(r['weight']).stem.replace('epoch', '')))
    # top-k by polygon leaderboard score; also last-4 epoch window for smoothness
    top2_paths = [Path(r['weight']) for r in lb[:2]]
    top4_paths = [Path(r['weight']) for r in lb[:4]]
    last4_paths = [Path(r['weight']) for r in eps[-4:]]
    recipes = {
        f'{g}_top2': [(p, 1) for p in top2_paths],
        f'{g}_top4': [(p, 1) for p in top4_paths],
        f'{g}_last4': [(p, 1) for p in last4_paths],
        f'{g}_top4_best52_50': [(p, 1) for p in top4_paths] + [(BEST52, 4)],
        f'{g}_top4_best52_30': [(p, 1) for p in top4_paths] + [(BEST52, 9.3333)],
        f'{g}_last4_best52_50': [(p, 1) for p in last4_paths] + [(BEST52, 4)],
    }
    for name, items in recipes.items():
        sp = OUT / f'{name}.pt'
        make_soup(items, sp)
        r = tf.polygon_eval_weight(sp, eval_root, ROOT / 'runs/obb_v8_probes/data/labels/val', eval_device='0')
        r['name'] = name
        r['recipe'] = [(str(p), w) for p, w in items]
        rows.append(r)
        print(f"SOUP {name}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)

# Cross-family combination of the two gentle LD groups (diversity without KLD-heavy groups)
gentle_names = [g for g in ('opt_ld3_gentle_on_best52', 'opt_ld2_pure_pc_on_best52')
                if (RUNS / g / 'polygon_leaderboard.json').exists()]
if len(gentle_names) == 2:
    g1_lb = json.loads((RUNS / gentle_names[0] / 'polygon_leaderboard.json').read_text())
    g2_lb = json.loads((RUNS / gentle_names[1] / 'polygon_leaderboard.json').read_text())
    items = [(Path(r['weight']), 1) for r in g1_lb[:3]] + [(Path(r['weight']), 1) for r in g2_lb[:3]]
    for w_b52, tag in ((12, '60'), (6, '33')):
        # w_b52 relative to 6 group ckpts (e.g. 12 -> b52 weight 2/3? adjust below explicitly)
        pass
    for b52_weight, label in ((6.0, '50'), (9.0, '40')):
        it = items + [(BEST52, b52_weight)]
        sp = OUT / f'cross_gentle_ld_b52_{label}.pt'
        make_soup(it, sp)
        r = tf.polygon_eval_weight(sp, eval_root, ROOT / 'runs/obb_v8_probes/data/labels/val', eval_device='0')
        r['name'] = sp.stem
        r['recipe'] = [(str(p), w) for p, w in it]
        rows.append(r)
        print(f"SOUP {sp.stem}: mAP={r['map50_95']*100:.4f}% cls={[round(x*100,2) for x in r['class_ap']]}", flush=True)

rows.sort(key=lambda r: -r['map50_95'])
(OUT / 'summary.json').write_text(json.dumps(rows, indent=2))
print('TOP10 OVERALL:', [(round(r['map50_95']*100, 4), r['name']) for r in rows[:10]], flush=True)
print('POST_OPT_DONE', flush=True)
