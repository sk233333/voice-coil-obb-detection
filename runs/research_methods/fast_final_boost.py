import sys, copy
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics import YOLO

OUT = ROOT / 'runs/research_methods/soups/graft'
base_pt = OUT / 'best_graft_v2.pt'
ck_base = torch.load(str(base_pt), map_location='cpu', weights_only=False)
m_base_raw = (ck_base.get('model') or ck_base.get('ema')).float().eval()
proto_sd = {k: v.detach().clone() for k, v in m_base_raw.state_dict().items()}

work_yolo = YOLO(str(base_pt), task='obb')
work_model = work_yolo.model.cuda().eval()
work_yolo.model = work_model
cv3_keys = sorted([k for k in proto_sd if k.startswith('model.23.cv3.') and k.endswith(('.2.weight', '.2.bias'))])
lock2 = {k: proto_sd[k][2].detach().clone() for k in cv3_keys}
def restore_lock2(sd):
    for k in cv3_keys:
        sd[k][2] = lock2[k].clone()

images = sorted((ROOT/'data/images/val').glob('*.bmp'))
targets, gt, split_sha = ev.load_gt(images, ROOT/'runs/obb_v8_probes/data/labels/val')
rng = np.random.default_rng(2026); perm = rng.permutation(100)
maskA = np.zeros(100,int); maskA[perm[:50]]=1; maskB = 1-maskA
perm2 = np.random.default_rng(99).permutation(100)
maskC = np.zeros(100,int); maskC[perm2[:50]]=1; maskD = 1-maskC

def eval_raw_sd(sd):
    m = copy.deepcopy(m_base_raw)
    m.load_state_dict(sd, strict=True)
    m = m.cuda().eval().fuse()
    work_yolo.model = m
    work_yolo.predictor = None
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
    del m
    hit = np.asarray(mt,bool).reshape(-1,10) if mt else np.zeros((0,10),bool)
    p = OUT/'_tmp_boost_eval.npz'
    np.savez(p, targets=targets, cls=np.array(ci,int), score=np.array(sc_l,np.float32), image=np.array(ii,int),
             hit=hit, files=np.array([x.name for x in images]), split_sha256=split_sha, weight_sha256='boost')
    s = ev.Scorer(np.load(p))
    return {'full': s.ap(np.ones(100,int)).mean(1).tolist(), 'A': s.ap(maskA).mean(1).tolist(),
            'B': s.ap(maskB).mean(1).tolist(), 'C': s.ap(maskC).mean(1).tolist(), 'D': s.ap(maskD).mean(1).tolist()}

def load_raw_sd(path):
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    m = (ck.get('model') or ck.get('ema')).float().eval()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}

cur_sd = {k: v.clone() for k, v in proto_sd.items()}
cur = eval_raw_sd(cur_sd)
cur_m = float(np.mean(cur['full']))*100
print(f'BASE PT mAP={cur_m:.4f}% cls={[round(x*100,2) for x in cur["full"]]}', flush=True)
assert 52.9 < cur_m < 53.5, f'unexpected base {cur_m}'

W16 = ROOT/'runs/research_methods/runs/kd_n2_s18_e16/weights'
Wpc = ROOT/'runs/research_methods/runs/fusion_pcopy/weights'
u6p = ROOT/'runs/obb_morning_soup/u6_r2_best.pt'
sd_e10 = load_raw_sd(W16/'epoch10.pt')
sd_e14 = load_raw_sd(W16/'epoch14.pt')
sd_e12 = load_raw_sd(W16/'epoch12.pt')
sd_pc7 = load_raw_sd(Wpc/'epoch7.pt')
sd_u6  = load_raw_sd(u6p)

def blend_sd(parts):
    tot = sum(w for _, w in parts)
    out = {}
    for k in cur_sd:
        if cur_sd[k].is_floating_point():
            out[k] = sum((w/tot)*sd[k].float() for sd, w in parts)
        else:
            out[k] = cur_sd[k].clone()
    return out

t4 = blend_sd([(sd_e10,1),(sd_e14,1),(sd_e12,1),(sd_pc7,1)])
cands = [
    ('T4_a20', [(t4,20),(cur_sd,80)]),
    ('T4_a35', [(t4,35),(cur_sd,65)]),
    ('E10_a25', [(sd_e10,25),(cur_sd,75)]),
    ('E10E14_a30', [(blend_sd([(sd_e10,1),(sd_e14,1)]),30),(cur_sd,70)]),
    ('PC7E10_a25', [(blend_sd([(sd_pc7,1),(sd_e10,1)]),25),(cur_sd,75)]),
]
best_soup = None
for name, parts in cands:
    sd = blend_sd(parts)
    restore_lock2(sd)
    r = eval_raw_sd(sd)
    g3 = [(r[s][3]-cur[s][3])*100 for s in ('A','B','C','D')]
    m = float(np.mean(r['full']))*100
    print(f'SOUP {name}: mAP={m:.4f} cls={[round(x*100,2) for x in r["full"]]} g3={[round(x,2) for x in g3]}', flush=True)
    if m > cur_m + 0.05 and np.mean(g3) > 0.2 and min(g3) > -0.8:
        if best_soup is None or m > best_soup[0]:
            best_soup = (m, name, sd, r)
if best_soup is not None:
    print('PHASE1_ACCEPT', best_soup[1], round(best_soup[0],4), flush=True)
    cur_m, cur_sd, cur = best_soup[0], best_soup[2], best_soup[3]

for c in (3, 1):
    for tag, dsd in [('e10', sd_e10), ('pc7', sd_pc7)]:
        cand = {k: v.clone() for k, v in cur_sd.items()}
        for k in cv3_keys:
            cand[k][c] = dsd[k][c]
        restore_lock2(cand)
        r = eval_raw_sd(cand)
        gc = [(r[s][c]-cur[s][c])*100 for s in ('A','B','C','D')]
        m = float(np.mean(r['full']))*100
        print(f'CH cls{c} <- {tag}: full_c={r["full"][c]*100:.2f} (+{(r["full"][c]-cur["full"][c])*100:.2f}) halves={[round(x,2) for x in gc]} mAP={m:.4f}', flush=True)
        cur_g = (r['full'][c]-cur['full'][c])*100
        if cur_g >= 0.25 and np.mean(gc) > 0.2 and min(gc) > -0.6:
            cur_sd, cur, cur_m = cand, r, m
            print('  CH_ACCEPT', flush=True)

out_m = copy.deepcopy(m_base_raw)
out_m.load_state_dict(cur_sd, strict=True)
ck_out = dict(ck_base); ck_out['model'] = out_m; ck_out['ema'] = None; ck_out['optimizer'] = None
dst = OUT / 'best_boost_final.pt'
torch.save(ck_out, str(dst))
print(f'FINAL PT mAP={cur_m:.4f}% cls={[round(x*100,2) for x in cur["full"]]} saved={dst}', flush=True)
