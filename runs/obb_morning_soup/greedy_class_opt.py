"""Greedy per-class branch ensemble optimization + stability checks."""
import sys, time, json
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
import numpy as np, torch, cv2, tempfile
from pathlib import Path
import search_class_ensemble as S
import evaluate as ev

Q = 240  # per-term quota; max #cand >0.001 in any cached branch is 139, so 240 is 100% lossless
ALL_BK = sorted(S.CACHE.keys())
WEIGHTS = [0.55, 0.65, 0.75, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]
rng = np.random.default_rng(42)
SUBSETS = [rng.choice(100, size=80, replace=False) for _ in range(30)]
# convert to image weights (1 on subset, 0 elsewhere? Scorer weights TP/FP; use 1/0 mask -> excluded images get weight 0)
# Check Scorer.ap handles zero weights without div-by-zero: test quickly via subset eval on base spec.

def eval_class_terms(c, terms, full_stats=False):
    """Return (AP_c, AP50_c, npz_dict) evaluated with ONLY class c terms (fast & isolated)."""
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index in range(100):
        parts = []
        for ck, w in terms:
            sub = S.SLICED[ck][index][:, :Q].clone()
            row = sub[4 + c].clone() * w
            sub[4:10] = 0.0
            sub[4 + c] = row
            parts.append(sub)
        cols = torch.cat(parts, dim=1)
        pad = torch.zeros(11, max(0, 8400 - cols.shape[1]))
        cat = torch.cat([cols, pad], dim=1).unsqueeze(0)
        det = S.nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = S.pred_helper.construct_result(det, S.TS[index], S.IM0S[index], str(S.IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int)
            confs = r.obb.conf.cpu().numpy()
            idx = np.flatnonzero(clss == c)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched.extend(ev.match_boxes(S.GT[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist())
                cls_ids.extend([c] * len(idx))
                image_ids.extend([index] * len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    g_img, g_cls, g_poly = S.G_PACK
    d = dict(targets=S.targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
             image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in S.IMAGES]),
             split_sha256=S.split_sha, weight_sha256='g', g_img=g_img, g_cls=g_cls, g_poly=g_poly)
    with tempfile.NamedTemporaryFile(suffix='.npz') as tf:
        np.savez(tf.name, **d)
        a = np.load(tf.name)
        scorer = ev.Scorer(a)
        ap_row = scorer.ap(np.ones(100, int))[c]
        ap_val = float(ap_row.mean()) * 100
        ap50 = float(ap_row[0]) * 100
        if not full_stats:
            return ap_val, ap50, None, None
        block_aps = []
        for k in range(5):
            m = np.where(np.arange(100) % 5 == k, 1.0, 0.0)
            try:
                b_ap = float(scorer.ap(m)[c].mean()) * 100
            except Exception:
                b_ap = 0.0
            block_aps.append(b_ap)
        sub_aps = []
        for mask in SUBSETS:
            try:
                sub_aps.append(float(scorer.ap(mask.astype(float))[c].mean()) * 100)
            except Exception:
                sub_aps.append(0.0)
        return ap_val, ap50, np.array(block_aps), np.array(sub_aps)

BASE = [('u6:orig', 1.0), ('u6:h', 0.92)]
base_stats = {}
for c in range(6):
    b = eval_class_terms(c, BASE, full_stats=True)
    base_stats[c] = b
    print(f'Base cls{c}: AP={b[0]:.2f} AP50={b[1]:.1f} blocks={[round(x,1) for x in b[2]]}', flush=True)

opt_specs = {}
for c in [4, 3, 2, 1, 5, 0]:
    t0 = time.time()
    cur = list(BASE)
    cur_res = base_stats[c]
    # skip greedy additions for cls 0 if near 100, still try briefly
    for step in range(4 if c not in (0, 5) else 2):
        best_cand, best_ap = None, cur_res[0]
        for bk in ALL_BK:
            for w in WEIGHTS:
                cand = cur + [(bk, w)]
                r = eval_class_terms(c, cand)
                # small preference for fewer blocks? primary: AP gain
                if r[0] > best_ap + 1e-4:
                    best_ap, best_cand, best_r = r[0], cand, r
        if best_cand is None:
            break
        cur = best_cand
        cur_res = eval_class_terms(c, cur, full_stats=True)
        print(f'  cls{c} step{step+1}: AP={cur_res[0]:.2f} (+{cur_res[0]-base_stats[c][0]:.2f}) add {cur[-1]} -> terms={cur}', flush=True)
    # coordinate refine weights of existing terms (2 passes)
    for _ in range(2):
        improved = False
        for i in range(len(cur)):
            bk_i, w_i = cur[i]
            best_w, best_r = w_i, cur_res
            for w in WEIGHTS + [0.98, 0.96, 0.94, 0.88, 0.8, 0.7]:
                if abs(w - w_i) < 1e-6:
                    continue
                cand = list(cur); cand[i] = (bk_i, w)
                r = eval_class_terms(c, cand)
                if r[0] > best_r[0] + 1e-4:
                    best_w, best_r = w, r
            if best_w != w_i:
                cur[i] = (bk_i, best_w)
                cur_res = eval_class_terms(c, cur, full_stats=True)
                improved = True
                print(f'  cls{c} weight tune idx{i}: {bk_i} {w_i}->{best_w} AP={cur_res[0]:.2f}', flush=True)
        # backward elimination (drop term if AP does not drop >0.02 and reduces complexity)
        for i in reversed(range(len(cur))):
            if len(cur) <= 1: break
            cand = cur[:i] + cur[i+1:]
            r = eval_class_terms(c, cand)
            if r[0] >= cur_res[0] - 0.03:
                print(f'  cls{c} drop idx{i} ({cur[i]}) -> AP={r[0]:.2f}', flush=True)
                cur = cand
                cur_res = eval_class_terms(c, cur, full_stats=True)
        if not improved:
            break
    # bootstrap P(improvement) vs base on the 30 subsets
    diffs = cur_res[3] - base_stats[c][3]
    win_rate = float((diffs > 0.05).mean())
    opt_specs[str(c)] = [[bk, w, Q] for bk, w in cur]
    print(f'=> FINAL cls{c}: AP={cur_res[0]:.2f} (base {base_stats[c][0]:.2f}, diff {cur_res[0]-base_stats[c][0]:+.2f}), '
          f'blocks_new={[round(x,1) for x in cur_res[2]]}, subset win_rate={win_rate:.2f}, mean_sub_diff={diffs.mean():+.2f}, '
          f'terms={cur} ({time.time()-t0:.0f}s)', flush=True)

total_cols = sum(len(v) * Q for v in opt_specs.values())
print(f'\nTotal used columns across all classes = {total_cols} / 8400')
Path('/home/wxx/my_project/bs1/runs/obb_morning_soup/moe_spec_r2.json').write_text(json.dumps(opt_specs, indent=2))
