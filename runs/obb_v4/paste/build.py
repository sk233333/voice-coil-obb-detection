"""Transplant inspected copper-wire foreground only; all source images are original training images."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from reannotate_v2 import MARGIN_23, box_from_pts, build_maps, points_in_box

GAMMA = np.uint8((np.arange(256) / 255) ** 0.45 * 255)
ANCHORS = {
    '3780': ((755, 1955), (1753, 1935)),
    '3536': ((775, 1967), (1755, 1935)),
    '3576': ((753, 1967), (1750, 1935)),
    '3601': ((728, 1950), (1730, 1915)),
}
# Visible wire center from donor_roi.jpg near rows 2070 and 2450.
DONORS = {
    2: [('4393', 775, 907), ('4197', 775, 907), ('4987', 776, 908)],
    3: [('753', 1682, 1514), ('3871', 1685, 1530), ('865', 1688, 1531)],
}
TRANSFORMS = [(-33., 1.12), (-11., 0.83), (16., 1.03), (39., 1.16)]


def train_image(stem, classes):
    fname = f'C1_{stem}.bmp.bmp'
    rows = (ROOT / 'data/labels_v2/train' / f'C1_{stem}.bmp.txt').read_text().splitlines()
    assert [int(row.split()[0]) for row in rows] == classes
    im = cv2.imread(str(ROOT / 'data/images/train' / fname))
    assert im.shape == (2480, 2500, 3)
    return im


def extract(cls, spec):
    stem, x_top, x_bottom = spec
    src = train_image(stem, [cls])
    y0, y1 = 2070, 2451
    x0 = min(x_top, x_bottom) - 24
    chip = src[y0:y1, x0:max(x_top, x_bottom)+25]
    enhanced = cv2.LUT(chip, GAMMA).astype('float32')
    score = enhanced[:, :, 2] - (enhanced[:, :, 0] + enhanced[:, :, 1]) * .5
    alpha = np.zeros(chip.shape[:2], np.float32)
    centers = []
    counts = []
    for row, guess in enumerate(np.linspace(x_top-x0, x_bottom-x0, len(chip))):
        idx = np.arange(round(guess)-14, round(guess)+15)
        v = score[row,idx]
        # Estimate a local background level from both sides of the wire.
        background = np.median(np.r_[score[row,idx[0]-4:idx[0]],score[row,idx[-1]+1:idx[-1]+5]])
        signal = v-background
        peak = int(np.argmax(signal))
        threshold = max(4.5, float(signal[peak]) * .38)
        lo = hi = peak
        while lo > 0 and signal[lo-1] > threshold:
            lo -= 1
        while hi < len(v)-1 and signal[hi+1] > threshold:
            hi += 1
        pts = idx[lo:hi+1]
        counts.append(len(pts))
        alpha[row,pts] = np.clip((signal[lo:hi+1]-threshold) / max(3., signal[peak]*.25), 0,1)
        centers.append(np.average(pts, weights=np.maximum(alpha[row,pts],1e-3)))
    assert np.quantile(counts,.10) >= 4 and np.quantile(counts,.99) < 22, (stem,np.percentile(counts,[10,99]))
    mass = np.where(alpha > .2)
    assert np.unique(mass[0]).size == len(chip)
    assert np.quantile(np.abs(np.diff(centers)),.99) < 9
    return chip, alpha, (float(np.mean(centers[:3])), 0.), {
        'donor': stem, 'core_px': int((alpha>.2).sum()), 'row_width_median': float(np.median(counts)),
        'row_width_p99': float(np.quantile(counts,.99)), 'source_top': [x_top, y0], 'source_bottom': [x_bottom, y1-1],
    }


def paste(bg, pads, cls, wire, anchor, angle, scale):
    chip, matte, origin, details = wire
    group = 'L' if cls == 2 else 'R'
    hull = pads[group]
    other = pads['R' if cls == 2 else 'L']
    assert len(hull) > 4, 'missing or fallback pad boundary'
    assert cv2.pointPolygonTest(hull, tuple(map(float,anchor)), False) >= 0, (cls,anchor,hull.tolist())
    x0, y0 = anchor[0]-550, anchor[1]-65
    tile = bg[y0:min(y0+620,bg.shape[0]),x0:x0+1100].copy()
    matrix = cv2.getRotationMatrix2D(origin,angle,scale)
    matrix[:,2] += np.array(anchor) - origin - np.array([x0,y0])
    shape = (tile.shape[1],tile.shape[0])
    mask = cv2.warpAffine(matte,matrix,shape)
    yy,xx = np.where(mask>1e-4)
    assert xx.min()>0 and xx.max()<shape[0]-1 and yy.min()>0 and yy.max()<shape[1]-1
    rgb = cv2.warpAffine(chip * matte[:,:,None],matrix,shape)
    edited = np.uint8(np.clip(np.rint(tile*(1-mask[:,:,None])+rgb),0,255))
    changed = np.any(tile != edited, axis=2)
    assert not np.any(changed & (mask==0)) and 1000 < changed.sum() < 9000
    pts = np.column_stack((xx+x0,yy+y0)).astype(np.float32)
    assert not np.any([cv2.pointPolygonTest(other,tuple(map(float,p)),False)>=0 for p in pts[::4]])
    out = bg.copy()
    out[y0:y0+shape[1],x0:x0+shape[0]] = edited
    points, _ = box_from_pts(np.vstack((hull,pts)), MARGIN_23, bg.shape[1],bg.shape[0])
    coverage_wire = points_in_box(points, pts)
    coverage_pad = points_in_box(points,hull)
    assert coverage_wire==1 and coverage_pad==1, (coverage_wire,coverage_pad)
    return out, points, dict(**details, anchor=anchor, rotation_deg=angle, scale=scale, changed_pixels=int(changed.sum()),
                             pad_hull=hull.tolist(),wire_coverage=coverage_wire,pad_coverage=coverage_pad)


def main():
    cv2.setNumThreads(1)
    root = WORK/'dataset'
    train_imgs, train_lbls = root/'images/train', root/'labels/train'
    for p in [train_imgs,train_lbls]: p.mkdir(parents=True,exist_ok=True)
    control_rows = list(csv.DictReader((WORK.parent/'native/sampling.csv').open()))
    files = [r['image'] for r in control_rows]
    slots = {cls: [] for cls in (2,3)}
    rng = np.random.default_rng(83)
    for name in files:
        p=ROOT/'data/labels_v2/train'/(Path(name).stem+'.txt')
        ids=[int(row.split()[0]) for row in p.read_text().splitlines()]
        if ids in ([2],[3]): slots[ids[0]].append(name)
    slots={c:list(rng.choice(sorted(names),16,replace=False)) for c,names in slots.items()}
    replaced={n for names in slots.values() for n in names}
    for name in files:
        if name in replaced: continue
        if not (train_imgs/name).is_symlink(): (train_imgs/name).symlink_to(ROOT/'data/images/train'/name)
        labelname=Path(name).stem+'.txt'
        if not (train_lbls/labelname).is_symlink(): (train_lbls/labelname).symlink_to(ROOT/'data/labels_v2/train'/labelname)
    for category, src_dir in [('images','images'),('labels','labels_v2')]:
        val=root/category/'val'; val.mkdir(exist_ok=True)
        for src in sorted((ROOT/'data'/src_dir/'val').glob('*.bmp' if category=='images' else '*.txt')):
            if not (val/src.name).is_symlink(): (val/src.name).symlink_to(src)
    donors={c:[extract(c, d) for d in specs] for c,specs in DONORS.items()}
    records=[]
    previews=[]
    for i,(bgname, anchors) in enumerate(ANCHORS.items()):
        bg=train_image(bgname,[0])
        _,_,_,pads=build_maps(bg)
        for c in (2,3):
            anchor=anchors[c-2]
            for j,(angle,scale) in enumerate(TRANSFORMS):
                stem=Path(slots[c][4*i+j]).stem
                result,obb,record=paste(bg,pads,c,donors[c][(i+j)%3],anchor,angle,scale)
                assert cv2.imwrite(str(train_imgs/(stem+'.png')),result,[cv2.IMWRITE_PNG_COMPRESSION,1])
                flat=(obb/np.array([2500,2480])).flatten()
                (train_lbls/(stem+'.txt')).write_text(f'{c} '+' '.join(f'{x:.7f}' for x in flat)+'\n')
                records.append(dict(file=stem+'.png',background=bgname,cls=c,replaces_original=slots[c][4*i+j],**record))
                # Inspection rendering only. Actual training images keep their original photometry.
                vis=cv2.LUT(result,GAMMA)
                cv2.polylines(vis,[np.int32(obb)],True,(45,215,60),3)
                x=300 if c==2 else 1060
                thumb=cv2.resize(vis[1520:2480,x:x+1200],(254,203),interpolation=cv2.INTER_AREA)
                cv2.putText(thumb,f'{bgname}/{c}/{int(angle)}',(3,15),0,.43,(255,255,0),1,cv2.LINE_AA)
                previews.append(thumb)
    assert len(records)==32 and len(files)==len(list(train_imgs.iterdir()))==len(list(train_lbls.iterdir()))
    assert len(set(files))==len(files)
    assert cv2.imwrite(str(WORK/'all_transplants.jpg'),np.vstack([np.hstack(previews[i:i+8]) for i in range(0,32,8)]))
    (WORK/'provenance.json').write_text(json.dumps(dict(real_images=len(files)-32,synthetic_images=32,
          seed=83, matched_training_control='runs/obb_v4/native/train', records=records),indent=2))
    cfg=yaml.safe_load((ROOT/'data_clean_v2_no_dark.yaml').read_text())
    cfg.update(path=str(root),train='images/train',val='images/val')
    (WORK/'dataset.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    print('originals',len(files)-32,'synthetic',len(records),'pad classes',Counter(r['cls'] for r in records))

if __name__=='__main__': main()
