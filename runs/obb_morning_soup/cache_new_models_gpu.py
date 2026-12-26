"""GPU caching of additional TTA branches into a combined cache file (run inside chroot container)."""
import os, sys, math, time, json, argparse
os.environ['YOLO_CONFIG_DIR'] = '/tmp/yolo_cfg_tta_gpu'
import numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path('/home/wxx/my_project/bs1')
sys.path.insert(0, str(ROOT / 'runs/obb_morning_soup'))
from cache_tta_branches import make_branch

def parse_view(view):
    R, flip = 640, 'none'
    if view.startswith('s'):
        parts = view[1:].split('_')
        R = int(parts[0])
        if len(parts) > 1:
            flip = parts[1]
    elif view in ('orig', 'h', 'v', 'hv'):
        flip = 'none' if view == 'orig' else view
    return R, flip

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models-json', required=True)
    ap.add_argument('--views', default='orig,h,s576,s704,s704_h')
    ap.add_argument('--base-cache', default='/tmp/tta_cache.pt')
    ap.add_argument('--out-cache', default='/tmp/tta_cache_v2.pt')
    a = ap.parse_args()

    models = json.loads(Path(a.models_json).read_text())
    images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
    tensors = []
    for p in images:
        im0 = __import__('cv2').imread(str(p))
        im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=im0)
        t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)[::-1])).float().div(255.0).unsqueeze(0).cuda()
        tensors.append(t)

    cache = torch.load(a.base_cache, weights_only=False) if Path(a.base_cache).exists() else {}
    t0 = time.time()
    for key, wpath in models.items():
        yolo = YOLO(wpath, task='obb')
        m = yolo.model.eval().float().cuda()
        for view in a.views.split(','):
            R, fl = parse_view(view)
            ck = f'{key}:{view}'
            # make_branch slices F.interpolate; move result back to CPU
            # temporarily wrap model call by passing cuda tensors; make_branch returns gpu tensors -> to cpu
            br = make_branch(m, tensors, R=R, flip=fl)
            cache[ck] = [x.detach().cpu() for x in br]
            print(f'{ck}: cached ({time.time()-t0:.1f}s), shape={cache[ck][0].shape}', flush=True)
        del yolo, m
        torch.cuda.empty_cache()
    torch.save(cache, a.out_cache)
    os.chown(a.out_cache, 1000, 1000)
    print(f'Saved {a.out_cache} ({Path(a.out_cache).stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
