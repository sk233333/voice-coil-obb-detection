"""Mine source training images only. Rank class-4 misses and false positives separately."""
from pathlib import Path
import sys, json
import cv2
import numpy as np
from ultralytics import YOLO
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'runs/obb_v4/polygon_eval'))
from evaluate import intersect_over_union
v8=root/'runs/obb_v8_probes'
ds=v8/'data'
model=YOLO(v8/'exp0/weights/epoch7.pt')
rows=[]
for split,name,_,_ in json.loads((v8/'manifest.json').read_text()):
    if split!='train':continue
    image=ds/'images/train'/name
    labels=np.loadtxt(ds/'labels/train'/(image.stem+'.txt'),ndmin=2)
    pred=model.predict(str(image),imgsz=640,rect=False,device=0,batch=1,conf=.05,iou=.7,max_det=300,verbose=False)[0]
    h,w=pred.orig_shape
    gt=[r[1:].reshape(4,2).astype('f')*np.array([w,h],'f') for r in labels if r[0]==4]
    obb=pred.obb
    scores=obb.conf.cpu().numpy()
    idx=np.flatnonzero(obb.cls.cpu().numpy()==4)
    polys=obb.xyxyxyxy.cpu().numpy()
    ious=[max([intersect_over_union(g,polys[j]) for j in idx]+[0]) for g in gt]
    rows.append(dict(name=name,has4=bool(gt),min_iou=float(min(ious,default=1)),fp_score=float(max([scores[j] for j in idx if max([intersect_over_union(g,polys[j]) for g in gt]+[0])<.5]+[0])),normal=bool(np.all(labels[:,0]==0))))
hard=sorted((r for r in rows if r['has4']),key=lambda r:r['min_iou'])[:12]
fp=sorted((r for r in rows if not r['has4'] and r['fp_score']>0),key=lambda r:-r['fp_score'])[:16]
extra=[r['name'] for r in hard+fp]
remove=sorted(r['name'] for r in rows if r['normal'] and r['fp_score']==0 and r['name'] not in extra)
drop=set(np.random.default_rng(83).choice(remove,len(extra),replace=False))
paths=sorted((ds/'images/train').glob('*.bmp'))
lst=[str(p) for p in paths if p.name not in drop]+[str(ds/'images/train'/n) for n in extra]
assert len(lst)==len(paths)==646
(out/'hard.txt').write_text('\n'.join(lst)+'\n')
(out/'mining.json').write_text(json.dumps(dict(hard=hard,fp=fp,removed=sorted(drop),rows=rows),indent=1))
