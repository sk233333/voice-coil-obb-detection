"""Low-dimensional fixed-recipe blend test with 2-fold OOF selection."""
import sys, json, time
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
# Reuse eval_class machinery without running main of incremental script by importing its helpers via exec? Simpler: lightweight copy.
import os
os.environ['OMP_NUM_THREADS'] = '16'
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_blend'
import numpy as np, torch, cv2
torch.set_num_threads(16)
from pathlib import Path
from ultralytics.utils import nms
from ultralytics.models.yolo.obb.predict import OBBPredictor
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

IMAGES = sorted((ROOT / 'data/images/val').glob('*.bmp'))
targets, GT, split_sha = ev.load_gt(IMAGES, ROOT / 'runs/obb_v8_probes/data/labels/val')
Q = 240

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('--cache', default='/tmp/tta_cache_v3.pt')
_ap.add_argument('--new-models', default='')
_ap.add_argument('--out', default='/home/wxx/my_project/bs1/runs/obb_morning_soup/simple_blends_cv.json')
_args = _ap.parse_args()

cache = torch.load(_args.cache, weights_only=False)
sliced = {}
for ck, cols in cache.items():
    arr = []
    for col in cols:
        _, idx = torch.topk(col[4:10].max(0).values, Q)
        arr.append(col[:, idx].contiguous())
    sliced[ck] = arr
del cache

yolo0 = YOLO(str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'), task='obb')
ph = OBBPredictor(overrides=dict(model='u6', task='obb', conf=0.001, iou=0.7, max_det=300, imgsz=640, device='cpu', half=False, rect=False))
ph.setup_model(model=yolo0.model); ph.model = yolo0
ph.args = type('A', (), dict(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=300, task='obb'))()
del yolo0
im0s = [cv2.imread(str(p)) for p in IMAGES]
ts = [torch.zeros(1, 3, 640, 640) for _ in IMAGES]

def eval_c(c, terms, img_list):
    scores_l, matched_l = [], []
    for index in img_list:
        parts = []
        for ck, w in terms:
            sub = sliced[ck][index].clone()
            row = sub[4 + c] * w
            sub[4:10] = 0.0
            sub[4 + c] = row
            parts.append(sub)
        cat = torch.cat(parts, dim=1).unsqueeze(0)
        det = nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = ph.construct_result(det, ts[index], im0s[index], str(IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            confs = r.obb.conf.cpu().numpy()
            idx = np.flatnonzero(r.obb.cls.cpu().numpy().astype(int) == c)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched_l.extend(ev.match_boxes(GT[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores_l.extend(confs[idx].tolist())
    truth = float(targets[img_list, c].sum())
    if truth == 0 or not scores_l:
        return 0.0
    tp = np.asarray(matched_l, bool)[np.argsort(-np.array(scores_l), kind='stable')]
    hits = np.cumsum(tp, axis=0)
    prec = hits / np.arange(1, len(tp) + 1, dtype=float)[:, None]
    prec = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
    prec = np.vstack((prec, np.zeros((1, prec.shape[1]))))
    rec = hits / truth
    return float(np.mean([prec[np.searchsorted(rec[:, col], ev.RECALL_POINTS, side='left'), col].mean() for col in range(10)])) * 100

sweet = json.loads((ROOT / 'submission_moe/spec_sweet/verification.json').read_text())['spec']
r2f = json.loads((ROOT / 'submission_moe/spec_r2_full/verification.json').read_text())['spec']
sweet = {int(k): [(ck, w) for ck, w, q in v] for k, v in sweet.items()}
r2f = {int(k): [(ck, w) for ck, w, q in v] for k, v in r2f.items()}

model_keys = sorted({ck.split(':')[0] for ck in sliced if ':' in ck})
if _args.new_models:
    new_models = [m.strip() for m in _args.new_models.split(',') if m.strip()]
else:
    new_prefixes = ('g1', 'g2', 'g3')
    new_models = [k for k in model_keys if k.startswith(new_prefixes)]
print('Models in cache:', model_keys, flush=True)

t0 = time.time()
out = {}
for c in (2, 3, 4):
    # 1) Standalone TTA (orig + h) AP per model on full 100
    st = {}
    for mk in model_keys:
        st[mk] = eval_c(c, [(f'{mk}:orig', 1.0), (f'{mk}:h', 0.92)], list(range(100)))
    top_new = sorted(new_models, key=lambda m: -st[m])[:6]
    print(f"\n=== Class {c} standalone TTA (orig+h) top overall & new ===", flush=True)
    print('all top5:', sorted(st.items(), key=lambda x: -x[1])[:5], flush=True)
    print('new top6:', [(m, round(st[m], 2)) for m in top_new], flush=True)

    # 2) Fixed menu for each base spec (sweet & r2f): base + w-blend of top_new TTA, or pure swap
    for bname, bspec in (('sweet', sweet), ('r2full', r2f)):
        base_t = bspec[c]
        base_full = eval_c(c, base_t, list(range(100)))
        # menu: index 0 = base; 1..N = base + TTA(m) at fixed weights; last few = pure blend u6TTA+TTA(m)
        menu = [('BASE', base_t)]
        for m in top_new:
            tta = [(f'{m}:orig', 1.0), (f'{m}:h', 0.92)]
            for w in (0.5, 0.75):
                menu.append((f'+{m}@{w}', base_t + [(ck, ww * w) for ck, ww in tta]))
            menu.append((f'pure_{m}', tta))
        te_sets = [[i for i in range(100) if i % 2 == k] for k in range(2)]
        base_te = [eval_c(c, base_t, te) for te in te_sets]
        sel_te, chosen = [], []
        for k in range(2):
            tr = te_sets[1 - k]
            best_i, best_a = 0, eval_c(c, menu[0][1], tr)
            for mi in range(1, len(menu)):
                a = eval_c(c, menu[mi][1], tr)
                if a > best_a + 1e-3:
                    best_a, best_i = a, mi
            sel_te.append(eval_c(c, menu[best_i][1], te_sets[k]))
            chosen.append((menu[best_i][0], round(best_a, 2), round(sel_te[-1], 2)))
        oof_base = sum(base_te) / 2
        oof_sel = sum(sel_te) / 2
        print(f"[{bname}] cls{c}: base_full={base_full:.2f}, base OOF={oof_base:.2f} -> menu-select OOF={oof_sel:.2f} ({oof_sel-oof_base:+.2f}), chosen={chosen} ({time.time()-t0:.0f}s)", flush=True)
        out[f'{c}_{bname}'] = {'oof_base': oof_base, 'oof_sel': oof_sel, 'diff': oof_sel - oof_base, 'chosen': chosen, 'standalone_new': {m: st[m] for m in new_models}}
Path(_args.out).write_text(json.dumps(out, indent=2))
