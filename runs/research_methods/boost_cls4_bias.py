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
proto_sd = {k: v.detach().clone() for k, v in m_base_raw.state_dict().items()}
bias_keys = sorted([k for k in proto_sd if k.startswith('model.23.cv3.') and k.endswith('.2.bias')])
w_keys = sorted([k for k in proto_sd if k.startswith('model.23.cv3.') and k.endswith('.2.weight')])
print('bias keys:', bias_keys, 'init b4:', [round(float(proto_sd[k][4]),3) for k in bias_keys], flush=True)

work_yolo = YOLO(str(OUT/'best_boost_final.pt'), task='obb')
images = sorted((ROOT/'data/images/val').glob('*.bmp'))
targets, gt, split_sha = ev.load_gt(images, ROOT/'runs/obb_v8_probes/data/labels/val')

def eval_sd(sd):
    m = copy.deepcopy(m_base_raw); m.load_state_dict(sd, strict=True); m = m.cuda().eval().fuse()
    work_yolo.model = m; work_yolo.predictor = None
    ci, sc_l, ii, mt = [], [], [], []
    max_det_seen = 0
    for index, image in enumerate(images):
        pred = work_yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300, device='0', half=False, rect=False, augment=False, verbose=False, save=False)[0].obb
        max_det_seen = max(max_det_seen, len(pred.conf))
        polys = pred.xyxyxyxy.cpu().numpy().astype(np.float32); confs = pred.conf.cpu().numpy(); clss = pred.cls.cpu().numpy().astype(int)
        for c in range(6):
            idx = np.flatnonzero(clss==c); idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                mt.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[j]) for j in idx])); sc_l.extend(confs[idx].tolist()); ci.extend([c]*len(idx)); ii.extend([index]*len(idx))
    del m
    hit = np.asarray(mt,bool).reshape(-1,10) if mt else np.zeros((0,10),bool)
    p = OUT/'_tmp_b4.npz'
    np.savez(p, targets=targets, cls=np.array(ci,int), score=np.array(sc_l,np.float32), image=np.array(ii,int), hit=hit, files=np.array([x.name for x in images]), split_sha256=split_sha, weight_sha256='b4')
    s = ev.Scorer(np.load(p))
    ap = s.ap(np.ones(100,int))
    return ap.mean(1).tolist(), max_det_seen, int(np.sum(np.array(ci)==4))

best = None
for delta in (0.0, 1.5, 3.0, 4.5, 6.0):
    sd = {k: v.clone() for k, v in proto_sd.items()}
    for k in bias_keys:
        sd[k][4] += delta
    cls_ap, mx, n4 = eval_sd(sd)
    m = float(np.mean(cls_ap))*100
    print(f'DELTA {delta}: mAP={m:.4f}% cls4={cls_ap[4]*100:.2f}% n_cls4_preds={n4} max_det_per_img={mx} all_cls={[round(x*100,2) for x in cls_ap]}', flush=True)
    if best is None or m > best[0]:
        best = (m, delta, sd, cls_ap)

print('BEST_DELTA', best[1], f'mAP={best[0]:.4f}%', f'cls4={best[3][4]*100:.2f}%', flush=True)
out_m = copy.deepcopy(m_base_raw); out_m.load_state_dict(best[2], strict=True)
ck_out = dict(ck_base); ck_out['model'] = out_m; ck_out['ema'] = None; ck_out['optimizer'] = None
torch.save(ck_out, str(OUT/'best_boost_b4.pt'))
