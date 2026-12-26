import sys, time
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
import numpy as np, torch, cv2
import search_class_ensemble as S
import evaluate as ev

torch.set_num_threads(12)
Q = 240
WEIGHTS = [0.65, 0.8, 0.9, 1.0, 1.05]
ALL_BK = sorted(S.CACHE.keys())
BASE = [('u6:orig', 1.0), ('u6:h', 0.92)]

def eval_terms_subset(c, terms, img_list):
    scores_l, matched_l = [], []
    for index in img_list:
        parts = []
        for ck, w in terms:
            sub = S.SLICED[ck][index][:, :Q].clone()
            row = sub[4 + c].clone() * w
            sub[4:10] = 0.0
            sub[4 + c] = row
            parts.append(sub)
        cat = torch.cat(parts, dim=1).unsqueeze(0)
        det = S.nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = S.pred_helper.construct_result(det, S.TS[index], S.IM0S[index], str(S.IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int)
            confs = r.obb.conf.cpu().numpy()
            idx = np.flatnonzero(clss == c)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched_l.extend(ev.match_boxes(S.GT[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores_l.extend(confs[idx].tolist())
    truth = float(S.targets[img_list, c].sum())
    if truth == 0: return None
    if not scores_l: return 0.0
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

t0 = time.time()
fb, fs, fg = {c: [] for c in (1,2,3,4)}, {c: [] for c in (1,2,3,4)}, {c: [] for c in (1,2,3,4)}
for k in range(2):
    tr = [i for i in range(100) if i % 2 != k]
    te = [i for i in range(100) if i % 2 == k]
    for c in (1,2,3,4):
        cur, cur_ap = list(BASE), eval_terms_subset(c, BASE, tr)
        for step in range(3):
            best, best_ap = None, cur_ap
            for bk in ALL_BK:
                for w in WEIGHTS:
                    cand = cur + [(bk, w)]
                    a = eval_terms_subset(c, cand, tr)
                    if a is not None and a > best_ap + 1e-4:
                        best_ap, best = a, cand
            if best is None: break
            cur, cur_ap = best, eval_terms_subset(c, best, tr)
        b_te, s_te = eval_terms_subset(c, BASE, te), eval_terms_subset(c, cur, te)
        gt_c = int(S.targets[te, c].sum())
        fb[c].append(b_te); fs[c].append(s_te); fg[c].append(gt_c)
        print(f'Fold{k} cls{c}: trainAP={cur_ap:.2f} | TEST50 base={b_te:.2f} -> sel={s_te:.2f} (diff {s_te-b_te:+.2f}) terms={cur} ({time.time()-t0:.0f}s)', flush=True)
print('\n=== 2-Fold OOF Summary (weighted by GT) ===')
d_sum = 0
for c in (1,2,3,4):
    b = np.average(fb[c], weights=fg[c]); s = np.average(fs[c], weights=fg[c])
    d_sum += (s-b)
    print(f'cls{c}: OOF base={b:.2f} -> OOF sel={s:.2f} ({s-b:+.2f})')
print(f'Expected mAP delta contribution from classes 1-4 on UNSEEN half: {d_sum/6:+.3f} mAP points')
