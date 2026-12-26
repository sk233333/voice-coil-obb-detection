import sys, time
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
import numpy as np, torch, cv2
import search_class_ensemble as S
import evaluate as ev

Q = 240
WEIGHTS = [0.55, 0.65, 0.75, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]
ALL_BK = sorted(S.CACHE.keys())
BASE = [('u6:orig', 1.0), ('u6:h', 0.92)]

def eval_terms_subset(c, terms, img_list):
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index in img_list:
        parts = []
        for ck, w in terms:
            sub = S.SLICED[ck][index][:, :Q].clone()
            row = sub[4 + c].clone() * w
            sub[4:10] = 0.0
            sub[4 + c] = row
            parts.append(sub)
        cols = torch.cat(parts, dim=1)
        cat = cols.unsqueeze(0)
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
    # compute AP_c via Scorer with 1/0 multiplicity on the full 100 set (only class c needed; check other classes don't zero out truth)
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    # pad with dummy 0-score rows for other classes? Scorer truth checks all 6 classes > 0; use multiplicity 1 on img_list for all GT (truth of other classes from full targets is fine as long as >0, but if a class has 0 GT in fold it returns None -> compute manually below)
    mult = np.zeros(100, dtype=np.int64)
    for i in img_list: mult[i] = 1
    truth = int(mult @ S.targets[:, c]) if S.targets.ndim == 2 else 0
    # S.targets shape? check: S.targets used in npz targets=S.targets -> Scorer computes multiplicity @ self.targets; targets is per-class counts (100,6)
    truth = float((mult[:, None] * S.targets)[:, c].sum())
    if truth == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.array(scores), kind='stable')
    tp = hit[order]
    hits = np.cumsum(tp, axis=0)
    precision = hits / np.cumsum(np.ones(len(order)), axis=0)[:, None]
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    precision = np.vstack((precision, np.zeros((1, precision.shape[1]))))
    recall = hits / truth
    ap_cols = []
    for col in range(10):
        ranks = np.searchsorted(recall[:, col], ev.RECALL_POINTS, side='left')
        ap_cols.append(precision[ranks, col].mean())
    return float(np.mean(ap_cols)) * 100

BASE_TERMS = {'u6:orig': 1.0, 'u6:h': 0.92}
# per-class base weights lookup from SLICED
def eval_branch_pair_on_subset(c, img_list):
    # base u6:orig@1.0 + u6:h@0.92
    terms = [('u6:orig', 1.0), ('u6:h', 0.92)]
    return eval_terms_subset(c, terms, img_list)

oof_base, oof_sel = {c: [0.0]*100 for c in (1,2,3,4)}, {c: [0.0]*100 for c in (1,2,3,4)}
# store AP per fold per class and aggregate micro-weighted (mean of fold APs weighted by fold GT counts)
fold_base, fold_sel, fold_gt = {c: [] for c in (1,2,3,4)}, {c: [] for c in (1,2,3,4)}, {c: [] for c in (1,2,3,4)}
t0 = time.time()
for k in range(5):
    train_imgs = [i for i in range(100) if i % 5 != k]
    test_imgs = [i for i in range(100) if i % 5 == k]
    for c in (1, 2, 3, 4):
        cur = list(BASE)
        cur_ap = eval_terms_subset(c, cur, train_imgs)
        for step in range(4):
            best_cand, best_ap = None, cur_ap
            for bk in ALL_BK:
                for w in WEIGHTS:
                    cand = cur + [(bk, w)]
                    a = eval_terms_subset(c, cand, train_imgs)
                    if a is not None and a > best_ap + 1e-4:
                        best_ap, best_cand = a, cand
            if best_cand is None:
                break
            cur = best_cand
            cur_ap = eval_terms_subset(c, cur, train_imgs)
        # 1 pass weight tune
        for i in range(len(cur)):
            bk_i, w_i = cur[i]
            for w in WEIGHTS + [0.98, 0.96, 0.94, 0.88, 0.8, 0.7]:
                if abs(w - w_i) < 1e-6: continue
                cand = list(cur); cand[i] = (bk_i, w)
                a = eval_terms_subset(c, cand, train_imgs)
                if a is not None and a > cur_ap + 1e-4:
                    cur_ap, cur[i] = a, (bk_i, w)
        # backward elim
        for i in reversed(range(len(cur))):
            if len(cur) <= 1: break
            cand = cur[:i] + cur[i+1:]
            a = eval_terms_subset(c, cand, train_imgs)
            if a is not None and a >= cur_ap - 0.03:
                cur, cur_ap = cand, a
        b_te = eval_branch_pair_on_subset(c, test_imgs)
        s_te = eval_terms_subset(c, cur, test_imgs)
        gt_c = int(S.targets[test_imgs, c].sum())
        fold_base[c].append(b_te if b_te is not None else 0.0)
        fold_sel[c].append(s_te if s_te is not None else 0.0)
        fold_gt[c].append(gt_c)
        print(f'[Fold {k} cls{c}] trainAP={cur_ap:.2f} | TEST20 base={b_te} -> sel={s_te} (GT={gt_c}) terms={cur} ({time.time()-t0:.0f}s)', flush=True)

print("\n=== OOF weighted summary (weighted by GT count across 5 folds) ===")
deltas = {}
for c in (1,2,3,4):
    b = np.average(fold_base[c], weights=fold_gt[c])
    s = np.average(fold_sel[c], weights=fold_gt[c])
    deltas[c] = s - b
    print(f"cls{c}: OOF base={b:.2f}% -> OOF selected={s:.2f}% (delta={s-b:+.2f})")
# baseline overall mAP from full 100 known: u6 TTA base = 52.65; cls0=100, cls5=98.83
est_oof_map = (100 + sum([]) )
print("Sum delta over 4 classes / 6 =", round(sum(deltas.values())/6, 3), "mAP points")
