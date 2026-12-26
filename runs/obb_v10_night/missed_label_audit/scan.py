from pathlib import Path
import json
import cv2
import numpy as np
import torch
from ultralytics import YOLO
root=Path(__file__).resolve().parents[3]
base=root/'runs/obb_v8_probes/data'
model=YOLO(str(root/'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'),task='obb')
torch.set_num_threads(4);cv2.setNumThreads(0)
paths=sorted((base/'images/train').glob('*.bmp'))
unique=[]
for image in paths:
 if '__rep' in image.name:continue
 labels=np.loadtxt(base/'labels/train'/(image.stem+'.txt'),ndmin=2)
 classes=set(labels[:,0].astype(int).tolist())
 if classes.intersection({2,3}) and 4 not in classes:unique.append(image)
print('scanning eligible 2/3-only images',len(unique),flush=True)
rows=[]
for result in model.predict([str(p) for p in unique],imgsz=640,batch=4,conf=.001,iou=.7,device=0,workers=0,rect=False,verbose=False,stream=True):
 path=Path(result.path);lab=base/'labels/train'/(path.stem+'.txt')
 gt=np.loadtxt(lab,ndmin=2)
 polys=result.obb.xyxyxyxy.cpu().numpy();scores=result.obb.conf.cpu().numpy();classes=result.obb.cls.cpu().numpy().astype(int)
 if len(classes)==0:continue
 gt4=gt[gt[:,0]==4,1:].reshape(-1,4,2)
 for poly,score,cls in zip(polys,scores,classes):
  if cls!=4 or score<.01:continue
  best=0.
  for target in gt4:
   g=(target*np.array([result.orig_shape[1],result.orig_shape[0]])).astype(np.float32)
   area=cv2.intersectConvexConvex(cv2.convexHull(poly.astype(np.float32)),cv2.convexHull(g))[0]
   denom=cv2.contourArea(cv2.convexHull(poly.astype(np.float32)))+cv2.contourArea(cv2.convexHull(g))-area
   best=max(best,area/max(denom,1e-8))
  if best<.2:
   rows.append({'image':path.name,'score':float(score),'iou_existing4':float(best),'classes':sorted(set(gt[:,0].astype(int).tolist())),'poly':poly.tolist()})
rows.sort(key=lambda x:-x['score'])
out=root/'runs/obb_v10_night/missed_label_audit'
(out/'candidates.json').write_text(json.dumps(rows,indent=2))
print('candidate unmatched predictions',len(rows),flush=True)
for r in rows[:40]:print(r['image'],round(r['score'],3),round(r['iou_existing4'],2),r['classes'])
