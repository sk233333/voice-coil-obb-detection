"""Incremental per-class expert addition with 2-fold OOF selection check and 5-fold LOBO stability.

Uses official NMS and official polygon IoU matching on cached branches; only new prefixes are searched
as additions to an already verified baseline MoE spec.
"""
import os, sys, time, json, argparse, tempfile
os.environ['OMP_NUM_THREADS'] = '16'
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_inc_search'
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
TOPK = 240

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='/tmp/tta_cache_v2.pt')
    ap.add_argument('--prefixes', default='g1')
    ap.add_argument('--base-spec', default=str(ROOT / 'submission_moe/spec_r2_full/verification.json'))
    ap.add_argument('--classes', default='2,3')
    ap.add_argument('--out-spec', required=True)
    ap.add_argument('--out-report', required=True)
    a = ap.parse_args()

    raw = json.loads(Path(a.base_spec).read_text())
    base_spec = {int(k): [(ck, float(w), int(q)) for ck, w, q in v] for k, v in raw['spec'].items()}

    t0 = time.time()
    cache = torch.load(a.cache, weights_only=False)
    prefixes = tuple(p.strip() for p in a.prefixes.split(',') if p.strip())
    cand_keys = sorted([k for k in cache if k.split(':')[0].startswith(prefixes)])
    print(f'Loaded cache {len(cache)} branches, {len(cand_keys)} candidate branches in {time.time()-t0:.1f}s', flush=True)

    yolo0 = YOLO(str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'), task='obb')
    pred_helper = OBBPredictor(overrides=dict(model='u6', task='obb', conf=0.001, iou=0.7, max_det=300, imgsz=640, device='cpu', half=False, rect=False))
    pred_helper.setup_model(model=yolo0.model); pred_helper.model = yolo0
    pred_helper.args = type('A', (), dict(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=300, task='obb'))()
    del yolo0

    im0s, ts = [], []
    for p in IMAGES:
        im0 = cv2.imread(str(p))
        im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=im0)
        im0s.append(im0)
        ts.append(torch.zeros(1, 3, 640, 640))

    # Pre-slice and pre-zero non-target class scores per class for candidate keys to speed up NMS
    sliced_all = {}
    for ck in set([b[0] for spec in base_spec.values() for b in spec] + cand_keys):
        arr = []
        for col in cache[ck]:
            _, idx = torch.topk(col[4:10].max(0).values, TOPK)
            arr.append(col[:, idx].contiguous())
        sliced_all[ck] = arr
    del cache

    def eval_class(c, terms, img_list):
        scores_l, matched_l = [], []
        for index in img_list:
            parts = []
            for ck, w, q in terms:
                sub = sliced_all[ck][index][:, :q].clone()
                row = sub[4 + c].clone() * w
                sub[4:10] = 0.0
                sub[4 + c] = row
                parts.append(sub)
            if not parts:
                continue
            cat = torch.cat(parts, dim=1)
            if cat.shape[1] < 8400:
                cat = torch.cat([cat, torch.zeros(11, 8400 - cat.shape[1])], dim=1)
            cat = cat[:, :8400].unsqueeze(0)
            det = nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
            if len(det):
                r = pred_helper.construct_result(det, ts[index], im0s[index], str(IMAGES[index]))
                polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
                clss = r.obb.cls.cpu().numpy().astype(int)
                confs = r.obb.conf.cpu().numpy()
                idx = np.flatnonzero(clss == c)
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
        aps = []
        for col in range(10):
            ranks = np.searchsorted(rec[:, col], ev.RECALL_POINTS, side='left')
            aps.append(prec[ranks, col].mean())
        return float(np.mean(aps)) * 100

    classes = [int(x) for x in a.classes.split(',')]
    new_spec = {k: list(v) for k, v in base_spec.items()}
    report = {}
    WEIGHTS = [0.75, 0.85, 0.95, 1.05]
    ALL_IDX = list(range(100))
    folds_te = [[i for i in ALL_IDX if i % 2 == k] for k in range(2)]
    lobo_sub = [[i for i in ALL_IDX if i % 5 != k] for k in range(5)]

    def greedy_select(c, img_list, max_steps=2):
        cur = list(base_spec[c])
        cur_ap = eval_class(c, cur, img_list)
        hist = []
        for _ in range(max_steps):
            best, best_ap = None, cur_ap
            for ck in cand_keys:
                for w in WEIGHTS:
                    # keep quota 240 to match export NMS input topk
                    cand = cur + [(ck, w, 240)]
                    ap_c = eval_class(c, cand, img_list)
                    if ap_c > best_ap + 1e-3:
                        best_ap, best = ap_c, cand
            if best is None:
                break
            cur, cur_ap = best, best_ap
            hist.append((list(cur), cur_ap))
        return cur, cur_ap

    for c in classes:
        base_full = eval_class(c, base_spec[c], ALL_IDX)
        base_te = [eval_class(c, base_spec[c], te) for te in folds_te]
        base_lobo = [eval_class(c, base_spec[c], sub) for sub in lobo_sub]
        # 2-fold OOF of greedy selection procedure
        oof_sel = []
        oof_sels = []
        for k in range(2):
            sel_terms, _ = greedy_select(c, [i for i in ALL_IDX if i % 2 != k], max_steps=2)
            sel_te_ap = eval_class(c, sel_terms, folds_te[k])
            oof_sel.append(sel_te_ap)
            oof_sels.append(sel_terms)
        oof_diff = sum(oof_sel[k] - base_te[k] for k in range(2)) / 2.0

        full_sel, full_sel_ap = greedy_select(c, ALL_IDX, max_steps=2)
        # Also evaluate cross-of the two fold-selected term sets on full 100
        lobo_d = [eval_class(c, full_sel, lobo_sub[k]) - base_lobo[k] for k in range(5)] if full_sel != base_spec[c] else [0.0]*5

        info = {
            'base_full': round(base_full, 4), 'full_sel_ap': round(full_sel_ap, 4),
            'full_gain': round(full_sel_ap - base_full, 4),
            'oof_gain_of_greedy': round(oof_diff, 4),
            'lobo_deltas': [round(x, 3) for x in lobo_d],
            'lobo_pos_count': sum(1 for x in lobo_d if x > 0),
            'full_sel_terms': full_sel,
            'fold_sel_terms': oof_sels,
        }
        accept = (full_sel_ap > base_full + 0.5) and (oof_diff > 0.3) and (sum(1 for x in lobo_d if x > 0) >= 4) and (min(lobo_d) > -0.8)
        info['accepted'] = bool(accept)
        if accept:
            new_spec[c] = full_sel
        report[str(c)] = info
        print(f"cls{c}: base={base_full:.2f} fullSel={full_sel_ap:.2f} (gain {full_sel_ap-base_full:+.2f}), "
              f"2fold-OOF greedy gain={oof_diff:+.2f}, LOBO diffs={[round(x,2) for x in lobo_d]}, ACCEPT={accept}", flush=True)
        if accept:
            print(f"   -> added terms: {[t for t in full_sel if t not in base_spec[c]]}", flush=True)

    out_spec = {str(k): v for k, v in new_spec.items()}
    Path(a.out_spec).write_text(json.dumps(out_spec, indent=2))
    Path(a.out_report).write_text(json.dumps({'base_spec': raw['spec'], 'per_class': report}, indent=2))
    print(f'Done in {time.time()-t0:.1f}s -> {a.out_spec}', flush=True)

if __name__ == '__main__':
    main()
