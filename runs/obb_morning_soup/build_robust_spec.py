import sys, json, tempfile
sys.path.insert(0, '/home/wxx/my_project/bs1/runs/obb_morning_soup')
import numpy as np, torch, cv2
import search_class_ensemble as S
import evaluate as ev

torch.set_num_threads(16)
Q = 240

def eval_full_spec(spec, classes=(0,1,2,3,4,5)):
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index in range(100):
        parts = []
        for c in classes:
            for ck, w in spec[c]:
                sub = S.SLICED[ck][index][:, :Q].clone()
                row = sub[4 + c].clone() * w
                sub[4:10] = 0.0; sub[4 + c] = row
                parts.append(sub)
        cat = torch.cat(parts, dim=1).unsqueeze(0)
        det = S.nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = S.pred_helper.construct_result(det, S.TS[index], S.IM0S[index], str(S.IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int); confs = r.obb.conf.cpu().numpy()
            for c in classes:
                idx = np.flatnonzero(clss == c); idx = idx[np.argsort(-confs[idx], kind='stable')]
                if not len(idx): continue
                matched.extend(ev.match_boxes(S.GT[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist()); cls_ids.extend([c]*len(idx)); image_ids.extend([index]*len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    g_img, g_cls, g_poly = S.G_PACK
    with tempfile.NamedTemporaryFile(suffix='.npz') as tf:
        np.savez(tf.name, targets=S.targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
                 image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in S.IMAGES]),
                 split_sha256=S.split_sha, weight_sha256='r', g_img=g_img, g_cls=g_cls, g_poly=g_poly)
        a = np.load(tf.name)
        apm = ev.Scorer(a).ap(np.ones(100, int))
        apc = apm.mean(1)*100
        # 5-block diffs vs base TTA and C0 on this exact subset
        sc_base65 = ev.Scorer(np.load('/home/wxx/my_project/bs1/submission_tta/u6_s2_092/onnx_val.npz'))
        sc_c0 = ev.Scorer(S.C0_NPZ)
        b65, bc0 = [], []
        for k in range(5):
            m = np.where(np.arange(100) % 5 == k, 1.0, 0.15)
            ca = ev.Scorer(a).ap(m).mean()
            b65.append(round((ca - sc_base65.ap(m).mean())*100, 2))
            bc0.append(round((ca - sc_c0.ap(m).mean())*100, 2))
        return apc, b65, bc0

BASE = [('u6:orig', 1.0), ('u6:h', 0.92)]
base_spec = {c: list(BASE) for c in range(6)}
b_apc, _, _ = eval_full_spec(base_spec)
print('Base TTA ref:', round(b_apc.mean(),4), np.round(b_apc,2))

# Candidate class-specific options
c1_opts = {
    'base': BASE,
    'u6+c0h_1.0': BASE + [('c0:h', 1.0)],
    'u6+c0h_0.92': BASE + [('c0:h', 0.92)],
}
c3_opts = {
    'base': BASE,
    'u6+s2h': BASE + [('s2:h', 1.0)],
    'u6+s2h+s2o': BASE + [('s2:h', 1.0), ('s2:orig', 0.95)],
    'u6+s2h+s2o+s3o': BASE + [('s2:h', 1.0), ('s2:orig', 0.95), ('s3:orig', 0.85)],
    'u6+s2h+s2o+s4s704': BASE + [('s2:h', 1.0), ('s2:orig', 0.95), ('s4:s704', 1.0)],
    'full_r2_c3': [('u6:orig',0.98),('u6:h',1.05),('s2:h',1.05),('s4:s704',1.0),('s2:orig',1.0),('s3:orig',0.95)],
}
c4_opts = {
    'base': BASE,
    'cv_core3': [('u6:orig', 1.0), ('u6:s704_h', 1.0), ('s4:orig', 0.96)],
    'cv_core3_c0': [('u6:orig', 1.0), ('u6:s704_h', 1.0), ('s4:orig', 0.96), ('c0:s576', 0.95)],
    'cv_core4_keeph': BASE + [('u6:s704_h', 1.0), ('s4:orig', 0.96)],
}
c5_opts = {'base': BASE, 's2orig_only': [('s2:orig', 1.0)], 'u6+s2o': BASE + [('s2:orig', 1.0)]}

for name, opts, c in [('cls1', c1_opts, 1), ('cls3', c3_opts, 3), ('cls4', c4_opts, 4), ('cls5', c5_opts, 5)]:
    print(f'-- {name}:')
    for k, terms in opts.items():
        sp = {cc: ([ (t[0], t[1]) for t in terms] if cc == c else []) for cc in range(6)}
        apc, _, _ = eval_full_spec(sp, classes=(c,))
        print(f'   {k}: AP{c}={apc[c]:.2f} (base {b_apc[c]:.2f})')
