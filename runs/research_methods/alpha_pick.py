import sys, copy
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

OUT = ROOT / 'runs/research_methods/soups/graft'
ck_base = torch.load(str(OUT / 'best_graft_v2.pt'), map_location='cpu', weights_only=False)
m_base_raw = (ck_base.get('model') or ck_base.get('ema')).float().eval()
proto_sd = {k: v.detach().clone() for k, v in m_base_raw.state_dict().items()}
cv3_keys = sorted([k for k in proto_sd if k.startswith('model.23.cv3.') and k.endswith(('.2.weight', '.2.bias'))])
lock2 = {k: proto_sd[k][2].detach().clone() for k in cv3_keys}

work_yolo = YOLO(str(OUT/'best_graft_v2.pt'), task='obb')
images = sorted((ROOT/'data/images/val').glob('*.bmp'))
targets, gt, split_sha = ev.load_gt(images, ROOT/'runs/obb_v8_probes/data/labels/val')
rng = np.random.default_rng(2026); perm = rng.permutation(100)
maskA = np.zeros(100,int); maskA[perm[:50]]=1; maskB = 1-maskA
perm2 = np.random.default_rng(99).permutation(100)
maskC = np.zeros(100,int); maskC[perm2[:50]]=1; maskD = 1-maskC

def load_raw_sd(path):
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    m = (ck.get('model') or ck.get('ema')).float().eval()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}
W16 = ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights'
sd_e10 = load_raw_sd(W16/'epoch10.pt'); sd_e14 = load_raw_sd(W16/'epoch14.pt')
e2 = {k: (sd_e10[k].float()+sd_e14[k].float())/2 if proto_sd[k].is_floating_point() else proto_sd[k] for k in proto_sd}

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
    p = OUT/'_tmp_alpha.npz'
    np.savez(p, targets=targets, cls=np.array(ci,int), score=np.array(sc_l,np.float32), image=np.array(ii,int), hit=hit, files=np.array([x.name for x in images]), split_sha256=split_sha, weight_sha256='a')
    s = ev.Scorer(np.load(p))
    return {'full': s.ap(np.ones(100,int)).mean(1).tolist(), 'A': s.ap(maskA).mean(1).tolist(), 'B': s.ap(maskB).mean(1).tolist(), 'C': s.ap(maskC).mean(1).tolist(), 'D': s.ap(maskD).mean(1).tolist()}

best = None
for alpha in (0.15, 0.22, 0.27):
    sd = {k: ((1-alpha)*proto_sd[k].float() + alpha*e2[k]) if proto_sd[k].is_floating_point() else proto_sd[k].clone() for k in proto_sd}
    for k in cv3_keys: sd[k][2] = lock2[k].clone()
    r = eval_sd(sd)
    m = float(np.mean(r['full']))*100
    print(f'ALPHA {alpha}: mAP={m:.4f} cls={[round(x*100,2) for x in r["full"]]}', flush=True)
    # prefer high mAP while keeping cls4 reasonably protected
    score = m + 0.5 * min(r['full'][4]*100 - 5.36, 0)
    if best is None or score > best[0]:
        best = (score, alpha, sd, m, r)
out_m = copy.deepcopy(m_base_raw); out_m.load_state_dict(best[2], strict=True)
ck_out = dict(ck_base); ck_out['model'] = out_m; ck_out['ema'] = None; ck_out['optimizer'] = None
torch.save(ck_out, str(OUT/'best_boost_alpha.pt'))
print(f'CHOSEN alpha={best[1]} PT mAP={best[3]:.4f}%', flush=True)
