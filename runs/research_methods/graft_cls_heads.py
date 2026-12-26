"""Graft per-class cv3 output channels from specialist donors into best52 soup.

Graph topology unchanged (only cv3 last 1x1 conv weight/bias values change).
Uses pre-fused models with strict fused state_dict loading to avoid BN fuse corruption.
Accepts a graft only if class AP improves on BOTH random 50-image halves.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev  # noqa: E402
from ultralytics import YOLO  # noqa: E402

OUT = ROOT / 'runs/research_methods/soups/graft'
OUT.mkdir(parents=True, exist_ok=True)
BEST52 = ROOT / 'runs/research_methods/soups/e16/r_top2_u6_65.pt'

DONORS = {
    'base': BEST52,
    'u6': ROOT / 'runs/obb_morning_soup/u6_r2_best.pt',
    'c0': ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt',
    's2spec': ROOT / 'runs/obb_v10_night/refine_n_transfer_01/weights/epoch4.pt',
    's3spec': ROOT / 'runs/obb_v10_night/refine_mirror_n_17/weights/epoch8.pt',
    's4spec': ROOT / 'runs/obb_v10_night/rare_rotate/refine_from51/weights/epoch1.pt',
    'pc_e6': ROOT / 'runs/research_methods/runs/fusion_pcopy/weights/epoch6.pt',
    'pc_e7': ROOT / 'runs/research_methods/runs/fusion_pcopy/weights/epoch7.pt',
    'e16_e10': ROOT / 'runs/research_methods/runs/kd_n2_s18_e16/weights/epoch10.pt',
    'ld3_e8': ROOT / 'runs/research_methods/runs/opt_ld3_gentle_on_best52/weights/epoch8.pt',
    'kld_e1': ROOT / 'runs/research_methods/runs/opt1_kld_on_best52/weights/epoch1.pt',
    'g2s4': ROOT / 'runs/research_methods/soups/g2_c23_soup.pt',
}

# Load base fused model
base_yolo = YOLO(str(BEST52), task='obb')
base_model = base_yolo.model.cuda().eval().fuse()
base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

cv3_keys = [k for k in base_sd if k.startswith('model.23.cv3.') and (k.endswith('.2.weight') or k.endswith('.2.bias'))]
cv3_keys.sort()
print('CV3 last conv keys:', cv3_keys, flush=True)
# reference unfused cv3 tensors to verify exact equality after fuse
unfused_ck = torch.load(str(BEST52), map_location='cpu', weights_only=False)
unfused_m = unfused_ck.get('model') if unfused_ck.get('model') is not None else unfused_ck.get('ema')
unfused_sd = unfused_m.float().state_dict()
for k in cv3_keys:
    assert torch.equal(base_sd[k].cpu(), unfused_sd[k].cpu()), f'Fused mismatch at {k}'
print('Verified cv3 last conv identical between fused and unfused.', flush=True)

donor_sd = {}
for name, p in DONORS.items():
    if not p.exists():
        print('SKIP missing', name, p, flush=True)
        continue
    y = YOLO(str(p), task='obb')
    m = y.model.cuda().eval().fuse()
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if all(sd[k].shape == base_sd[k].shape for k in cv3_keys):
        donor_sd[name] = {k: sd[k] for k in cv3_keys}
        del y, m
        torch.cuda.empty_cache()
    else:
        print('SKIP arch mismatch', name, flush=True)
        del y, m
        torch.cuda.empty_cache()

print('Loaded fused donors:', list(donor_sd), flush=True)

# Image list and GT
images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
labels_dir = ROOT / 'runs/obb_v8_probes/data/labels/val'
targets, gt, split_sha = ev.load_gt(images, labels_dir)

# Pre-letterbox images once for fast batch inference (identical to YOLO predict preprocessing)
from ultralytics.data.augment import LetterBox  # noqa: E402
lb = LetterBox(640, auto=False, stride=32)
im_batch_np = []
for p in images:
    im = cv2.imread(str(p))
    im = lb(image=im)  # HWC BGR uint8
    im = im[:, :, ::-1].transpose(2, 0, 1)  # CHW RGB
    im_batch_np.append(np.ascontiguousarray(im))

from ultralytics import YOLO as _Y  # noqa: E402
# Reuse base_yolo predictor pipeline by assigning fused model
work_yolo = YOLO(str(BEST52), task='obb')
work_model = base_model  # already fused
work_model.fused = True
work_yolo.model = work_model

# Use torch direct forward through head decode via predictor to avoid BN refusion issues
from ultralytics.models.yolo.obb.predict import OBBPredictor  # noqa: E402
from ultralytics.utils import nms  # noqa: E402
ph = OBBPredictor(overrides=dict(model='graft', task='obb', conf=0.001, iou=0.7, max_det=300,
                                 imgsz=640, device='0', half=False, rect=False))
ph.setup_model(model=work_model)
ph.model = work_model
ph.args = type('A', (), dict(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=300, task='obb'))()
im0s = [cv2.imread(str(p)) for p in images]
ts = [torch.zeros(1, 3, 640, 640) for _ in images]  # construct_result only uses shapes for scale; verify below
# Better: compute letterbox shape params per image properly via predictor.preprocess on tensor
x_all = torch.stack([torch.from_numpy(a) for a in im_batch_np], 0).cuda().float() / 255.0

# Use predictor.preprocess/postprocess to get exact scaling
rng = np.random.default_rng(2026)
perm = rng.permutation(100)
maskA = np.zeros(100, int); maskA[perm[:50]] = 1
maskB = 1 - maskA
# also a second independent random split for robustness check
perm2 = np.random.default_rng(99).permutation(100)
maskC = np.zeros(100, int); maskC[perm2[:50]] = 1
maskD = 1 - maskC


def eval_sd(sd):
    work_model.load_state_dict(sd, strict=True)
    work_model.eval()
    work_yolo.model = work_model
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index, image in enumerate(images):
        pred = work_yolo.predict(str(image), imgsz=640, batch=1, conf=0.001, iou=0.7,
                                 max_det=300, device='0', half=False, rect=False,
                                 augment=False, verbose=False, save=False)[0]
        obb = pred.obb
        polys = obb.xyxyxyxy.cpu().numpy().astype(np.float32)
        confs = obb.conf.cpu().numpy()
        clss = obb.cls.cpu().numpy().astype(int)
        for c in range(6):
            idx = np.flatnonzero(clss == c)
            idx = idx[np.argsort(-confs[idx], kind='stable')]
            if len(idx):
                matched.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[j]) for j in idx]))
                scores.extend(confs[idx].tolist())
                cls_ids.extend([c] * len(idx))
                image_ids.extend([index] * len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    npz_p = OUT / '_tmp_eval.npz'
    np.savez(npz_p, targets=targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
             image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in images]),
             split_sha256=split_sha, weight_sha256='graft')
    sc = ev.Scorer(np.load(npz_p))
    return {'full': sc.ap(np.ones(100, int)).mean(1).tolist(),
            'A': sc.ap(maskA).mean(1).tolist(), 'B': sc.ap(maskB).mean(1).tolist(),
            'C': sc.ap(maskC).mean(1).tolist(), 'D': sc.ap(maskD).mean(1).tolist()}


# First verify base reproduces known ~52.82 PT
base_res = eval_sd(base_sd)
print(f"BASE CHECK full mAP={np.mean(base_res['full'])*100:.4f}% cls={[round(x*100,2) for x in base_res['full']]}", flush=True)

# Save donor standalone class AP summary for reference (only evaluate key donors? skip standalone, test grafts directly)
cur_sd = dict(base_sd)
cur = base_res
chosen = {}

for c in (2, 3, 4, 1):
    best_cand = None
    for name in donor_sd:
        if name == 'base' and c in chosen:
            # also allow reverting to base
            pass
        cand_sd = dict(cur_sd)
        for k in cv3_keys:
            cand_sd[k] = cur_sd[k].clone()
            cand_sd[k][c] = donor_sd[name][k][c]
        r = eval_sd(cand_sd)
        # improvement of class c AP in halves A/B and C/D relative to cur
        dA = r['A'][c] - cur['A'][c]
        dB = r['B'][c] - cur['B'][c]
        dC = r['C'][c] - cur['C'][c]
        dD = r['D'][c] - cur['D'][c]
        min_half_gain = min(dA, dB, dC, dD)
        mean_half_gain = (dA + dB + dC + dD) / 4
        print(f"cls{c} <- {name}: dFull={(r['full'][c]-cur['full'][c])*100:+.3f} dA={dA*100:+.2f} dB={dB*100:+.2f} dC={dC*100:+.2f} dD={dD*100:+.2f} minH={min_half_gain*100:+.2f}", flush=True)
        if min_half_gain > 0 and (best_cand is None or mean_half_gain > best_cand[0]):
            best_cand = (mean_half_gain, name, cand_sd, r)
    if best_cand is not None and best_cand[0] > 0.002:
        _, name, cur_sd, cur = best_cand
        chosen[c] = name
        print(f"ACCEPT cls{c} <- {name}, mean half gain {best_cand[0]*100:+.3f}", flush=True)
    else:
        print(f"KEEP current for cls{c} (no robust gain)", flush=True)

# Optional mild logit offset on cls4 (rare, high FP risk) and cls1 with strict cross-half check
for c in (1, 2, 3, 4):
    for off in (-0.4, 0.4, 0.8):
        # apply shift to last conv bias of class c on all 3 levels
        cand_sd = dict(cur_sd)
        for k in cv3_keys:
            cand_sd[k] = cur_sd[k].clone()
            if k.endswith('.bias'):
                cand_sd[k][c] = cand_sd[k][c] + off
        r = eval_sd(cand_sd)
        # check full mAP gain across all 4 half comparisons summed
        g = sum((np.mean(r[s]) - np.mean(cur[s])) for s in ('A', 'B', 'C', 'D')) / 4
        min_cls_gain = min(r['A'][c]-cur['A'][c], r['B'][c]-cur['B'][c])
        print(f"OFFSET cls{c} off={off:+.2f}: mAP={np.mean(r['full'])*100:.4f} dMeanHalfM={g*100:+.4f} cls4={r['full'][4]*100:.2f}", flush=True)
        if g > 0.0015 and min_cls_gain > -0.005:
            cur_sd, cur = cand_sd, r
            print(f"ACCEPT offset cls{c}={off:+.2f}", flush=True)

# Save unfused checkpoint with only cv3 last conv channels edited
out_m = unfused_m.eval().float()
out_sd = out_m.state_dict()
for k in cv3_keys:
    out_sd[k].copy_(cur_sd[k].cpu())
out_m.load_state_dict(out_sd, strict=True)
ck_out = dict(unfused_ck)
ck_out['model'] = out_m
ck_out['ema'] = None
ck_out['optimizer'] = None
ck_out['epoch'] = -1
ck_out['best_fitness'] = None
if not isinstance(ck_out.get('train_args'), dict):
    ck_out['train_args'] = {}
best_pt = OUT / 'best_graft.pt'
torch.save(ck_out, str(best_pt))
(OUT / 'chosen.json').write_text(json.dumps({'base': base_res, 'final': cur, 'chosen': chosen,
                                            'final_mAP': float(np.mean(cur['full']))}, indent=2))
print(f"FINAL_GRAFT full mAP={np.mean(cur['full'])*100:.4f}% cls={[round(x*100,2) for x in cur['full']]} chosen={chosen} path={best_pt}", flush=True)
