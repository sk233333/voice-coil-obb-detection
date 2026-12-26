"""Cache raw OBB head outputs (mapped back to 640 letterbox coords) for multiple models & transforms."""
import os, sys, math, time
os.environ['OMP_NUM_THREADS'] = '24'
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_tta2'
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(24)
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path('/home/wxx/my_project/bs1')
IMAGES = sorted((ROOT / 'data/images/val').glob('*.bmp'))

MODELS = {
    'u6': str(ROOT / 'runs/obb_morning_soup/u6_r2_best.pt'),
    'c0': str(ROOT / 'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'),
    's2': str(ROOT / 'runs/obb_v10_night/refine_n_transfer_01/weights/epoch4.pt'),
    's3': str(ROOT / 'runs/obb_v10_night/refine_mirror_n_17/weights/epoch8.pt'),
    's4': str(ROOT / 'runs/obb_v10_night/rare_rotate/refine_from51/weights/epoch1.pt'),
}

def _fwd(model, x):
    o = model(x)
    if isinstance(o, tuple):
        o = o[0]
    return o

def make_branch(model, imgs_t, R=640, flip='none'):
    """Return list of (100 tensors of (11, 8400)) mapped to 640 space. Note N_anchors depends on R."""
    out = []
    with torch.no_grad():
        for t in imgs_t:
            x = F.interpolate(t, size=(R, R), mode='bilinear', align_corners=False) if R != 640 else t
            if flip in ('h', 'hv'):
                x = torch.flip(x, dims=[3])
            if flip in ('v', 'hv'):
                x = torch.flip(x, dims=[2])
            o = _fwd(model, x)[0]  # (11, N)
            scale = 640.0 / R
            cx, cy, w, h = o[0:1] * scale, o[1:2] * scale, o[2:3] * scale, o[3:4] * scale
            s0, s1, s2, s3, s4, s5 = o[4:5], o[5:6], o[6:7], o[7:8], o[8:9], o[9:10]
            ang = o[10:11]
            if flip in ('h', 'hv'):
                cx = (R - o[0:1]) * scale
                ang = math.pi - ang
                s2, s3 = s3, s2  # left <-> right
            if flip in ('v', 'hv'):
                cy = (R - o[1:2]) * scale
                ang = -ang  # reflection across horizontal axis
                # note: for hv (180 deg rotation), two reflections => angle returns to theta + pi == theta (mod pi)
            if flip == 'hv':
                ang = o[10:11]  # exact 180-rot: angle unchanged mod pi (avoid double negation confusion)
            out.append(torch.cat([cx, cy, w, h, s0, s1, s2, s3, s4, s5, ang], dim=0).contiguous())
    return out

def main():
    tensors = []
    for p in IMAGES:
        import cv2
        im0 = cv2.imread(str(p))
        im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=im0)
        t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)[::-1])).float().div(255.0).unsqueeze(0)
        tensors.append(t)

    cache = {}
    t0 = time.time()
    for key, wpath in MODELS.items():
        yolo = YOLO(wpath, task='obb')
        m = yolo.model.eval().float()
        branches = {'orig': (640, 'none'), 'h': (640, 'h')}
        if key == 'u6':
            branches.update({
                'v': (640, 'v'), 'hv': (640, 'hv'),
                's512': (512, 'none'), 's576': (576, 'none'),
                's704': (704, 'none'), 's768': (768, 'none'),
                's576_h': (576, 'h'), 's704_h': (704, 'h'),
            })
        elif key in ('c0', 's4'):
            branches.update({'s576': (576, 'none'), 's704': (704, 'none'), 'hv': (640, 'hv')})
        for bname, (R, fl) in branches.items():
            ck = f'{key}:{bname}'
            cache[ck] = make_branch(m, tensors, R=R, flip=fl)
            # sanity: max count of candidates with score>0.001
            mx = max(int((c[4:10].max(0).values > 0.001).sum()) for c in cache[ck])
            print(f'{ck}: cached ({time.time()-t0:.1f}s), max #cand>0.001 = {mx}, cols={cache[ck][0].shape[1]}', flush=True)
        del yolo, m
    torch.save(cache, '/tmp/tta_cache.pt')
    print(f'Saved /tmp/tta_cache.pt ({Path("/tmp/tta_cache.pt").stat().st_size/1e6:.1f} MB)')

if __name__ == '__main__':
    main()
