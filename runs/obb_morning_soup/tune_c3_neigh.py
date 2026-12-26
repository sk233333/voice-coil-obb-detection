import sys, tempfile, numpy as np, torch, cv2
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
import search_class_ensemble as S
import evaluate as ev
torch.set_num_threads(16)
Q = 240

def eval_c3(terms):
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index in range(100):
        parts = []
        for ck, w in terms:
            sub = S.SLICED[ck][index][:, :Q].clone()
            row = sub[7].clone() * w
            sub[4:10] = 0.0; sub[7] = row
            parts.append(sub)
        det = S.nms.non_max_suppression(torch.cat(parts, dim=1).unsqueeze(0), 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = S.pred_helper.construct_result(det, S.TS[index], S.IM0S[index], str(S.IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int); confs = r.obb.conf.cpu().numpy()
            idx = np.flatnonzero(clss == 3); idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched.extend(ev.match_boxes(S.GT[index][3], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist()); cls_ids.extend([3]*len(idx)); image_ids.extend([index]*len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    with tempfile.NamedTemporaryFile(suffix='.npz') as tf:
        g_img, g_cls, g_poly = S.G_PACK
        np.savez(tf.name, targets=S.targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
                 image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in S.IMAGES]),
                 split_sha256=S.split_sha, weight_sha256='c3', g_img=g_img, g_cls=g_cls, g_poly=g_poly)
        a = np.load(tf.name)
        scorer = ev.Scorer(a)
        full = float(scorer.ap(np.ones(100, int))[3].mean())*100
        return full

cur = [('u6:orig',0.98),('u6:h',1.05),('s2:h',1.05),('s4:s704',1.0),('s2:orig',1.0),('s3:orig',0.95)]
best = (eval_c3(cur), cur)
print("cur:", round(best[0],3))
for bk in ['c0:h', 's4:h', 'c0:orig', 'u6:s576_h', 'u6:s576']:
    for w in (0.8, 0.95, 1.05):
        cand = cur + [(bk, w)]
        ap = eval_c3(cand)
        if ap > best[0] + 0.02:
            best = (ap, cand)
            print(f"+ {bk}@{w} -> AP3={ap:.2f}")
print("best:", best)
