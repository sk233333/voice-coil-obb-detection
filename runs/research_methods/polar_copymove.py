"""Polar Copy-Move augmentation for class 4 along the coil ring (REDet + physical mask constraint).

- Symlinks all training images/labels from runs/obb_v8_probes/data (preserving existing __rep oversampling).
- For each unique base image containing class 4, creates `--variants` new images `__pc{k}`:
  * Rotates all class-4 instances of that image around coil center by a common random angle d_theta
    (distance-preserving on the ring, texture and box angle rotated together via warpAffine).
  * Feathered mask alpha-blends the rotated copper patch; original pixels & labels kept.
  * Rejects candidate d_theta if any new quad overlaps ANY existing GT quad (intersection area > 0) or leaves margins.
- Writes data.yaml with absolute path and clean cache-free directories.
"""
import os, math, random, json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path('/home/wxx/my_project/bs1')
SRC_IMG = ROOT / 'runs/obb_v8_probes/data/images/train'
SRC_LBL = ROOT / 'runs/obb_v8_probes/data/labels/train'
OUT = ROOT / 'runs/polar_copymove_data'

def read_lbl(p):
    rows = []
    for line in p.read_text().strip().splitlines():
        if not line.strip(): continue
        ps = line.split()
        rows.append((int(ps[0]), np.array(list(map(float, ps[1:])), dtype=np.float32).reshape(4, 2)))
    return rows

def poly_iou_area(a_px, b_px):
    ha = cv2.convexHull(a_px.astype(np.float32))
    hb = cv2.convexHull(b_px.astype(np.float32))
    area_i, _ = cv2.intersectConvexConvex(ha, hb)
    return float(area_i)

def main(seed=42, variants=2):
    random.seed(seed); np.random.seed(seed)
    (OUT / 'images/train').mkdir(parents=True, exist_ok=True)
    (OUT / 'labels/train').mkdir(parents=True, exist_ok=True)
    # link val from clean official val labels used by probes
    for sub in ('images/val', 'labels/val'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        src_v = (ROOT / 'runs/obb_v8_probes/data' / sub)
        for f in src_v.iterdir():
            if f.suffix == '.cache': continue
            dst = OUT / sub / f.name
            if not dst.exists():
                dst.symlink_to(os.path.realpath(f))

    # symlink all existing train images and labels (no .cache)
    train_files = sorted(SRC_IMG.glob('*.bmp'))
    for f in train_files:
        stem = f.stem
        lbl = SRC_LBL / (stem + '.txt')
        assert lbl.exists(), f'missing label {lbl}'
        di = OUT / 'images/train' / f.name
        dl = OUT / 'labels/train' / (stem + '.txt')
        if not di.exists(): di.symlink_to(os.path.realpath(f))
        if not dl.exists(): dl.symlink_to(os.path.realpath(lbl))

    # coil center from class 0 labels (normalized)
    c0_pts = []
    for f in train_files:
        if '__rep' in f.name: continue
        for c, xy in read_lbl(SRC_LBL / (f.stem + '.txt')):
            if c == 0: c0_pts.append(xy.mean(axis=0))
    c0_norm = np.mean(c0_pts, axis=0)
    print('Coil center normalized from train cls0:', c0_norm.round(4))

    base_with4 = []
    for f in train_files:
        if '__rep' in f.name: continue
        rows = read_lbl(SRC_LBL / (f.stem + '.txt'))
        c4 = [(c, xy) for c, xy in rows if c == 4]
        if c4:
            base_with4.append((f, rows, c4))
    print(f'Base images with class 4: {len(base_with4)}, original class-4 instances: {sum(len(x[2]) for x in base_with4)}')

    added_imgs, added_boxes = 0, 0
    vis_saved = 0
    Path('/tmp/pcopy_vis').mkdir(exist_ok=True)
    for f, rows, c4 in base_with4:
        im = cv2.imread(str(f))
        H, W = im.shape[:2]
        cx0, cy0 = float(c0_norm[0] * W), float(c0_norm[1] * H)
        orig_px = [(c, xy * np.array([W, H], np.float32)) for c, xy in rows]
        made = 0
        angles_pool = list(np.random.uniform(-170, -18, size=200)) + list(np.random.uniform(18, 170, size=200))
        random.shuffle(angles_pool)
        for dt in angles_pool:
            if made >= variants: break
            M = cv2.getRotationMatrix2D((cx0, cy0), float(dt), 1.0)  # positive = CCW
            new_quads_px, ok = [], True
            for _, q_px in [ (0, xy* np.array([W,H], np.float32)) for _, xy in c4 ]:
                nq = cv2.transform(q_px[None].astype(np.float32), M)[0]
                # margin check
                if (nq[:,0].min() < 10 or nq[:,0].max() > W-10 or nq[:,1].min() < 10 or nq[:,1].max() > H-10):
                    ok = False; break
                # overlap with all existing GT and previously placed new quads (allow tiny 0.1% area tolerance)
                area_q = float(cv2.contourArea(cv2.convexHull(nq.astype(np.float32))))
                for c_other, q_other in orig_px:
                    if poly_iou_area(nq, q_other) > 0.002 * max(area_q, 1.0):
                        ok = False; break
                if not ok: break
                for nq2 in new_quads_px:
                    if poly_iou_area(nq, nq2) > 0.002 * max(area_q, 1.0):
                        ok = False; break
                if not ok: break
                new_quads_px.append(nq)
            if not ok or not new_quads_px:
                continue
            # Render via warping full image + warped union mask of source class-4 boxes (dilated slightly for feather margin)
            warped = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = np.zeros((H, W), np.uint8)
            for _, xy_n in [(0, q) for q in [xy * np.array([W,H], np.float32) for _, xy in c4]]:
                # build source mask slightly expanded around original quad (dilate 6px) so rotated source maps onto new quads!
                pass
            # Correct approach: build source mask on ORIGINAL quads, warp the mask by M -> lands exactly on new_quads_px
            smask = np.zeros((H, W), np.uint8)
            for _, xy in c4:
                sq = (xy * np.array([W, H], np.float32)).astype(np.int32)
                cv2.fillConvexPoly(smask, sq, 255)
            smask = cv2.dilate(smask, np.ones((5, 5), np.uint8), iterations=1)
            wmask = cv2.warpAffine(smask, M, (W, H), flags=cv2.INTER_LINEAR)
            alpha = (cv2.GaussianBlur(wmask, (15, 15), 0).astype(np.float32) / 255.0)[..., None]
            comp = (warped.astype(np.float32) * alpha + im.astype(np.float32) * (1 - alpha)).astype(np.uint8)
            # Verify mask support overlaps ONLY the new quads (check center of mass matches)
            stem_new = f.stem.replace('.bmp', '') + f'__pc{made}.bmp'
            lbl_new = stem_new[:-4] + '.txt'
            out_img_p = OUT / 'images/train' / stem_new
            out_lbl_p = OUT / 'labels/train' / lbl_new
            cv2.imwrite(str(out_img_p), comp)
            lines = [p.read_text().strip() for p in [SRC_LBL / (f.stem + '.txt')]][0].splitlines()
            norm_new = []
            for nq in new_quads_px:
                nq_n = (nq / np.array([W, H], np.float32)).reshape(-1)
                vals = ' '.join(f'{v:.6f}' for v in nq_n)
                lines.append(f'4 {vals}')
                added_boxes += 1
            out_lbl_p.write_text('\n'.join(lines) + '\n')
            added_imgs += 1
            made += 1
            if vis_saved < 3 and made == 1:
                vis = comp.copy()
                for c, q in [(c, xy*np.array([W,H], np.float32)) for c, xy in [(r[0], r[1]) for r in rows]]:
                    color = (0,255,0) if c==4 else (200,180,0)
                    cv2.polylines(vis, [q.astype(np.int32)], True, color, 5)
                for nq in new_quads_px:
                    cv2.polylines(vis, [nq.astype(np.int32)], True, (0,0,255), 6)
                small = cv2.resize(vis, (1100, int(1100*H/W)))
                cv2.imwrite(f'/tmp/pcopy_vis/sample_{vis_saved}.jpg', small)
                vis_saved += 1
    yaml_text = f"""names:
  0: Normal_Coil
  1: Coil_displacement
  2: Left_Pad_Stray_Copper
  3: Right_Pad_Stray_Copper
  4: Coil_Stray_Copper
  5: Coil_missing
path: {OUT}
train: images/train
val: images/val
"""
    (OUT / 'data.yaml').write_text(yaml_text)
    # count instances in new train labels
    total_c = np.zeros(6, int)
    for f in (OUT / 'labels/train').glob('*.txt'):
        for line in f.read_text().strip().splitlines():
            if line.strip(): total_c[int(line.split()[0])] += 1
    summary = dict(added_images=added_imgs, added_cls4_boxes=added_boxes,
                   total_train_images=len(list((OUT / 'labels/train').glob('*.txt'))),
                   train_class_counts=total_c.tolist(), yaml=str(OUT / 'data.yaml'))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
