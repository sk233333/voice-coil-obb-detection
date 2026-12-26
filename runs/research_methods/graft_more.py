import json, sys
import cv2
from pathlib import Path
import numpy as np, torch
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

OUT = ROOT / 'runs/research_methods/soups/graft'
cur_pt = OUT / 'best_graft.pt'
cur_ck = torch.load(str(cur_pt), map_location='cpu', weights_only=False)
cur_m = (cur_ck.get('model') or cur_ck.get('ema')).float().eval()

# build fused working model
work_yolo = YOLO(str(cur_pt), task='obb')
work_model = work_yolo.model.cuda().eval().fuse()
work_model.fused = True
work_yolo.model = work_model
cur_sd = {k: v.detach().clone() for k, v in work_model.state_dict().items()}
cv3_keys = sorted([k for k in cur_sd if k.startswith('model.23.cv3.') and (k.endswith('.2.weight') or k.endswith('.2.bias'))])

images = sorted((ROOT/'data/images/val').glob('*.bmp'))
labels_dir = ROOT/'runs/obb_v8_probes/data/labels/val'
targets, gt, split_sha = ev.load_gt(images, labels_dir)
rng = np.random.default_rng(2026); perm = rng.permutation(100)
maskA = np.zeros(100,int); maskA[perm[:50]]=1; maskB = 1-maskA
perm2 = np.random.default_rng(99).permutation(100)
maskC = np.zeros(100,int); maskC[perm2[:50]]=1; maskD = 1-maskC

def eval_sd(sd):
    work_model.load_state_dict(sd, strict=True); work_model.eval()
    work_yolo.model = work_model
    ci, sc_l, ii, mt = [], [], [], []
    for index, image in enumerate(images):
        pred = work_yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300,
                                 device='0', half=False, rect=False, augment=False, verbose=False, save=False)[0].obb
        polys = pred.xyxyxyxy.cpu().numpy().astype(np.float32)
        confs = pred.conf.cpu().numpy(); clss = pred.cls.cpu().numpy().astype(int)
        for c in range(6):
            idx = np.flatnonzero(clss==c); idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                mt.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[j]) for j in idx]))
                sc_l.extend(confs[idx].tolist()); ci.extend([c]*len(idx)); ii.extend([index]*len(idx))
    hit = np.asarray(mt,bool).reshape(-1,10) if mt else np.zeros((0,10),bool)
    p = OUT/'_tmp_eval2.npz'
    np.savez(p, targets=targets, cls=np.array(ci,int), score=np.array(sc_l,np.float32), image=np.array(ii,int),
             hit=hit, files=np.array([x.name for x in images]), split_sha256=split_sha, weight_sha256='g')
    s = ev.Scorer(np.load(p))
    return {'full': s.ap(np.ones(100,int)).mean(1).tolist(), 'A': s.ap(maskA).mean(1).tolist(),
            'B': s.ap(maskB).mean(1).tolist(), 'C': s.ap(maskC).mean(1).tolist(), 'D': s.ap(maskD).mean(1).tolist()}

import cv2
cur = eval_sd(cur_sd)
print('START FROM', round(np.mean(cur['full'])*100,4), [round(x*100,2) for x in cur['full']], flush=True)
cands = [
    ROOT/'runs/research_methods/runs/fusion_pcopy/weights/epoch3.pt',
    ROOT/'runs/research_methods/runs/fusion_pcopy/weights/epoch5.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch8.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch11.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch12.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch13.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch14.pt',
    ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch15.pt',
]
for p in cands:
    if not p.exists(): continue
    y = YOLO(str(p), task='obb'); m = y.model.cuda().eval().fuse()
    dsd = m.state_dict()
    for c in (3, 4):
        cand = dict(cur_sd)
        for k in cv3_keys:
            cand[k] = cur_sd[k].clone()
            cand[k][c] = dsd[k][c]
        r = eval_sd(cand)
        gains = [(r[s][c]-cur[s][c])*100 for s in ('A','B','C','D')]
        full_g = (r['full'][c]-cur['full'][c])*100
        print(f'{p.parent.parent.name}/{p.name} cls{c}: full={r["full"][c]*100:.2f} (+{full_g:.2f}) halves={[round(g,2) for g in gains]} mAP={np.mean(r["full"])*100:.4f}', flush=True)
        # accept if full gain >=0.35 and no half loses >0.35 and mean half gain >0.3
        if full_g >= 0.35 and min(gains) >= -0.35 and np.mean(gains) > 0.30:
            cur_sd, cur = cand, r
            print('  -> ACCEPT', flush=True)
    del y, m
    torch.cuda.empty_cache()

out_m = cur_m
out_sd = out_m.state_dict()
for k in cv3_keys:
    out_sd[k].copy_(cur_sd[k].cpu())
out_m.load_state_dict(out_sd, strict=True)
ck_out = dict(cur_ck); ck_out['model'] = out_m; ck_out['ema'] = None; ck_out['optimizer'] = None
torch.save(ck_out, str(OUT/'best_graft_v2.pt'))
print(f'FINAL_V2 PT mAP={np.mean(cur["full"])*100:.4f}% cls={[round(x*100,2) for x in cur["full"]]}', flush=True)
