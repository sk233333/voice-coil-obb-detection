import sys, copy
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

OUT = ROOT / 'runs/research_methods/soups/graft'
ck_base = torch.load(str(OUT / 'best_boost_final.pt'), map_location='cpu', weights_only=False)
m_base_raw = (ck_base.get('model') or ck_base.get('ema')).float().eval()
base_sd = {k: v.detach().clone() for k, v in m_base_raw.state_dict().items()}
cv3_keys = sorted([k for k in base_sd if k.startswith('model.23.cv3.') and k.endswith(('.2.weight', '.2.bias'))])
lock2 = {k: base_sd[k][2].detach().clone() for k in cv3_keys}

def load_raw_sd(path):
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    m = (ck.get('model') or ck.get('ema')).float().eval()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}

s4 = load_raw_sd(ROOT/'runs/obb_v10_night/rare_rotate/refine_from51/weights/epoch1.pt')
g2b = load_raw_sd(ROOT/'runs/research_methods/soups/g2_best_u6_5050.pt')
g3b = load_raw_sd(ROOT/'runs/research_methods/soups/g3_best_u6_5050.pt')

work_yolo = YOLO(str(OUT/'best_boost_final.pt'), task='obb')
images = sorted((ROOT/'data/images/val').glob('*.bmp'))
targets, gt, split_sha = ev.load_gt(images, ROOT/'runs/obb_v8_probes/data/labels/val')
rng = np.random.default_rng(2026); perm = rng.permutation(100)
maskA = np.zeros(100,int); maskA[perm[:50]]=1; maskB = 1-maskA
perm2 = np.random.default_rng(99).permutation(100)
maskC = np.zeros(100,int); maskC[perm2[:50]]=1; maskD = 1-maskC

def blend(parts):
    tot = sum(w for _, w in parts)
    out = {k: sum((w/tot)*sd[k].float() for sd, w in parts) if base_sd[k].is_floating_point() else base_sd[k].clone() for k in base_sd}
    for k in cv3_keys: out[k][2] = lock2[k].clone()
    return out

def eval_sd(sd):
    m = copy.deepcopy(m_base_raw); m.load_state_dict(sd, strict=True); m = m.cuda().eval().fuse()
    work_yolo.model = m; work_yolo.predictor = None
    ci, sc_l, ii, mt = [], [], [], []
    for index, image in enumerate(images):
        pred = work_yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300, device='0', half=False, rect=False, augment=False, verbose=False, save=False)[0].obb
        polys = pred.xyxyxyxy.cpu().numpy().astype(np.float32); confs = pred.conf.cpu().numpy(); clss = pred.cls.cpu().numpy().astype(int)
        for c in range(6):
            idx = np.flatnonzero(clss==c); idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                mt.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[j]) for j in idx])); sc_l.extend(confs[idx].tolist()); ci.extend([c]*len(idx)); ii.extend([index]*len(idx))
    del m
    hit = np.asarray(mt,bool).reshape(-1,10) if mt else np.zeros((0,10),bool)
    p = OUT/'_tmp_c4s.npz'
    np.savez(p, targets=targets, cls=np.array(ci,int), score=np.array(sc_l,np.float32), image=np.array(ii,int), hit=hit, files=np.array([x.name for x in images]), split_sha256=split_sha, weight_sha256='c4s')
    s = ev.Scorer(np.load(p))
    return {'full': s.ap(np.ones(100,int)).mean(1).tolist(), 'A': s.ap(maskA).mean(1).tolist(), 'B': s.ap(maskB).mean(1).tolist(), 'C': s.ap(maskC).mean(1).tolist(), 'D': s.ap(maskD).mean(1).tolist()}

recipes = [
    ('s4_a15', [(s4,15),(base_sd,85)]),
    ('s4_a30', [(s4,30),(base_sd,70)]),
    ('g2b_a25', [(g2b,25),(base_sd,75)]),
    ('g3b_a25', [(g3b,25),(base_sd,75)]),
    ('s4g2b_a25', [(s4,12.5),(g2b,12.5),(base_sd,75)]),
    ('s4g3b_a30', [(s4,15),(g3b,15),(base_sd,70)]),
    ('s4_a10', [(s4,10),(base_sd,90)]),
]
base_cls4 = 4.88
best = None
for name, parts in recipes:
    sd = blend(parts)
    r = eval_sd(sd)
    m = float(np.mean(r['full']))*100
    g4 = [(r[s][4]-r0)*100 for s, r0 in zip(('A','B','C','D'), [r['full'][4]]*4)]
    print(f'C4SOUP {name}: mAP={m:.4f} cls4={r["full"][4]*100:.2f}% cls={[round(x*100,2) for x in r["full"]]}', flush=True)
    # score: overall mAP plus extra reward for genuine cls4 gain (cls4 is tiny, its gain is visible signal)
    gain4 = (r['full'][4] - 0.0488)*100
    score = m + 0.25*gain4
    if gain4 >= 0.3 and m >= 53.15:
        if best is None or score > best[0]:
            best = (score, name, sd, m, r)

if best is None:
    print('NO_C4_WINNER_KEEP_53_33_BASE', flush=True)
    out_sd = base_sd; m_best = 53.2998
else:
    print('C4_WINNER', best[1], f'mAP={best[3]:.4f}%', f'cls4={best[4]["full"][4]*100:.2f}%', flush=True)
    out_sd = best[2]; m_best = best[3]
out_m = copy.deepcopy(m_base_raw); out_m.load_state_dict(out_sd, strict=True)
ck_out = dict(ck_base); ck_out['model'] = out_m; ck_out['ema'] = None; ck_out['optimizer'] = None
torch.save(ck_out, str(OUT/'best_c4_final.pt'))
