"""Per-class candidate ensemble search using cached raw branches.

Each class c can have its own list of (branch_key, score_scale, quota) terms.
Selected columns keep ONLY class-c score channel (others zeroed), so NMS per class is decoupled.
Output padded with zero columns to exactly 8400 for (1,11,8400) format.
"""
import os, sys, math, time, json
os.environ['OMP_NUM_THREADS'] = '16'
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_tta2'
import numpy as np, torch, cv2
from pathlib import Path
torch.set_num_threads(16)
from ultralytics.utils import nms

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev
from ultralytics.models.yolo.obb.predict import OBBPredictor
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

IMAGES = sorted((ROOT / 'data/images/val').glob('*.bmp'))
targets, GT, split_sha = ev.load_gt(IMAGES, ROOT / 'runs/obb_v8_probes/data/labels/val')
G_PACK = ev._pack_polys(GT)

# dummy predictor for official coordinate scaling
yolo0 = YOLO(str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'), task='obb')
pred_helper = OBBPredictor(overrides=dict(model='u6', task='obb', conf=0.001, iou=0.7, max_det=300, imgsz=640, device='cpu', half=False, rect=False))
pred_helper.setup_model(model=yolo0.model); pred_helper.model = yolo0
pred_helper.args = type('A', (), dict(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=300, task='obb'))()
del yolo0

IM0S, TS = [], []
for p in IMAGES:
    im0 = cv2.imread(str(p))
    im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=im0)
    t = torch.zeros(1, 3, 640, 640)
    IM0S.append(im0); TS.append(t)

CACHE = torch.load('/tmp/tta_cache.pt', weights_only=False)
# Pre-slice top 250 per branch per image by max score (only <=139 exceed 0.001, so lossless for conf=0.001)
TOPK = 250
SLICED = {}
for ck, cols in CACHE.items():
    arr = []
    for c in cols:
        v, idx = torch.topk(c[4:10].max(0).values, TOPK)
        arr.append(c[:, idx])  # (11, 250)
    SLICED[ck] = arr

C0_NPZ = np.load(ROOT / 'runs/obb_v10_night/verified_lowlr_soup05/candidate/onnx_val.npz')
SC0 = ev.Scorer(C0_NPZ)
C0_BLOCKS = [SC0.ap(np.where(np.arange(100) % 5 == k, 1.0, 0.15)).mean() for k in range(5)]

def build_cols(spec, image_idx, allowed_classes=(0,1,2,3,4,5)):
    """spec: {cls: [(ck, weight, quota), ...]}. Returns (11, M<=8400) tensor."""
    parts = []
    for c in allowed_classes:
        for ck, w, quota in spec.get(c, []):
            q = min(quota, TOPK)
            sub = SLICED[ck][image_idx][:, :q].clone()
            row = sub[4 + c].clone() * w
            sub[4:10] = 0.0
            sub[4 + c] = row
            parts.append(sub)
    if not parts:
        return torch.zeros(11, 1)
    return torch.cat(parts, dim=1)

def eval_spec(spec, allowed_classes=(0,1,2,3,4,5), compute_blocks=True):
    cls_ids, scores, image_ids, matched = [], [], [], []
    for index in range(len(IMAGES)):
        cols = build_cols(spec, index, allowed_classes)
        if cols.shape[1] > 8400:
            cols = cols[:, :8400]
        pad = torch.zeros(11, max(0, 8400 - cols.shape[1]))
        cat = torch.cat([cols, pad], dim=1).unsqueeze(0)
        det = nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0]
        if len(det):
            r = pred_helper.construct_result(det, TS[index], IM0S[index], str(IMAGES[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int)
            confs = r.obb.conf.cpu().numpy()
            for c in allowed_classes:
                idx = np.flatnonzero(clss == c)
                idx = idx[np.argsort(-confs[idx], kind='stable')]
                if not len(idx):
                    continue
                matched.extend(ev.match_boxes(GT[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist())
                cls_ids.extend([c] * len(idx))
                image_ids.extend([index] * len(idx))
    hit = np.asarray(matched, bool).reshape(-1, 10) if matched else np.zeros((0, 10), bool)
    g_img, g_cls, g_poly = G_PACK
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.npz') as tf:
        np.savez(tf.name, targets=targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
                 image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in images_dummy()]),
                 split_sha256=split_sha, weight_sha256='ens', g_img=g_img, g_cls=g_cls, g_poly=g_poly)
        a = np.load(tf.name)
        ap_mat = ev.Scorer(a).ap(np.ones(100, int))
        apc = ap_mat.mean(1) * 100
        blocks = []
        if compute_blocks:
            for k in range(5):
                m = np.where(np.arange(100) % 5 == k, 1.0, 0.15)
                blocks.append(round((ev.Scorer(a).ap(m).mean() - C0_BLOCKS[k]) * 100, 2))
        # per-class AP50 too
        ap50 = ap_mat[:, 0] * 100
        return apc, ap50, blocks

def images_dummy():
    return IMAGES

if __name__ == '__main__':
    t0 = time.time()
    base_u6 = {c: [('u6:orig', 1.0, 2100), ('u6:h', 0.92, 2100)] for c in range(6)}
    apc, ap50, bl = eval_spec(base_u6)
    print(f"BASE u6 TTA: mAP={apc.mean():.4f}% cls={[round(x,2) for x in apc]} AP50={[round(x,1) for x in ap50]} blocks={bl} ({time.time()-t0:.1f}s)", flush=True)

    # Test 1: add scale/other-view branches to all classes on top of u6 TTA
    trials = []
    for sk in ['u6:s512', 'u6:s576', 'u6:s704', 'u6:s768', 'u6:s576_h', 'u6:s704_h', 'u6:hv', 'u6:v']:
        for w in (0.7, 0.85, 1.0):
            spec = {c: [('u6:orig', 1.0, 1500), ('u6:h', 0.92, 1500), (sk, w, 1500)] for c in range(6)}
            apc, ap50, bl = eval_spec(spec, compute_blocks=False)
            trials.append((apc.mean(), sk, w, apc, ap50))
    trials.sort(key=lambda r: -r[0])
    print("\n=== Top scale/view additions to u6 TTA ===")
    for m, sk, w, apc, ap50 in trials[:12]:
        print(f"{m:.4f}% (+{(m-52.6543):.3f}) add {sk}@{w}: cls={[round(x,2) for x in apc]} AP50={[round(x,1) for x in ap50]}")

    # Test 2: per-class expert branch addition on top of u6 TTA (evaluate only that class -> much faster!)
    print("\n=== Per-class expert additions (base = u6 orig + 0.92*h) ===")
    cand_branches = {
        1: ['u6:s576', 'u6:s704', 'u6:hv', 'u6:v', 'c0:orig', 'c0:h', 'c0:s576', 'c0:s704', 's2:orig', 's3:orig', 's4:orig'],
        2: ['u6:s576', 'u6:s704', 'u6:s512', 'u6:s768', 'u6:s576_h', 'u6:s704_h', 'u6:hv', 'u6:v', 'c0:orig', 'c0:h', 'c0:s704', 's2:orig', 's2:h'],
        3: ['u6:s576', 'u6:s704', 'u6:s512', 'u6:s768', 'u6:s576_h', 'u6:s704_h', 'u6:hv', 'u6:v', 'c0:orig', 'c0:h', 's3:orig', 's3:h', 's2:orig'],
        4: ['u6:s576', 'u6:s704', 'u6:s512', 'u6:s768', 'u6:s576_h', 'u6:s704_h', 'u6:hv', 'u6:v', 'c0:orig', 'c0:h', 'c0:s576', 'c0:s704', 'c0:hv', 's4:orig', 's4:h', 's4:s576', 's4:s704', 's2:orig', 's3:orig'],
    }
    best_per_cls = {}
    for c in (2, 3, 4, 1):
        b0 = base_u6[c]
        r0, _, _ = eval_spec({c: b0}, allowed_classes=(c,), compute_blocks=False)
        base_ap = r0[c]
        print(f"-- cls {c} base AP={base_ap:.2f}%")
        res = []
        for bk in cand_branches[c]:
            for w in (0.7, 0.85, 1.0):
                spec_c = {c: b0 + [(bk, w, 1500)]}
                r, ap50, _ = eval_spec(spec_c, allowed_classes=(c,), compute_blocks=False)
                res.append((r[c], r[c] - base_ap, bk, w, ap50[c]))
        res.sort(key=lambda x: -x[0])
        for top_ap, diff, bk, w, a50 in res[:8]:
            print(f"   cls{c} AP={top_ap:.2f} ({diff:+.2f}) + {bk}@{w} (AP50={a50:.1f})")
        best_per_cls[c] = {'base_ap': float(base_ap), 'top': [(float(a), bk, w) for a, d, bk, w, _ in res[:10]]}
    Path('/home/wxx/my_project/bs1/runs/obb_morning_soup/class_expert_r1.json').write_text(json.dumps(best_per_cls, indent=2))
