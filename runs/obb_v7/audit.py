from pathlib import Path
import json
import os
import sys
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "runs/obb_v4/polygon_eval"))
from evaluate import intersect_over_union
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

audit = OUT / "review"
model = YOLO(str(next((ROOT / 'runs/obb_v6').glob('exp0*/weights/epoch4.pt'))))
lut = np.uint8((np.arange(256)/255)**0.45*255)
def read_boxes(path):
    rows = np.loadtxt(path, ndmin=2)
    return [(int(row[0]), row[1:].reshape(4, 2).astype('f') * np.array([2500,2480], 'f')) for row in rows]

def predicted(img):
    res = model.predict(img, imgsz=640, rect=False, conf=.001, iou=.7, max_det=300, device='cpu', verbose=False)[0].obb
    return [(int(c), p, float(s)) for c,p,s in zip(res.cls, res.xyxyxyxy.numpy(), res.conf)]

def label(img, text):
    cv2.putText(img,text,(6,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    return img

cross = []
hard = []
for p in sorted((ROOT / 'data/labels_v3/train').glob('*.txt')):
    boxes=read_boxes(p)
    if any(c==4 for c,_ in boxes):
        name=p.stem+'.bmp'
        im=cv2.imread(str(ROOT/'data/images/train'/name))
        predictions=predicted(im)
        ious=[max([intersect_over_union(q, r) for c,r,s in predictions if c==4 and s>=.05]+[0]) for c,q in boxes if c==4]
        hard.append((name,ious))
        continue
    for c,q in boxes:
        if c not in (2,3): continue
        x1,x2=(1520,2030) if c==2 else (430,940)
        pad=np.array([[x1,1595],[x2,1595],[x2,2055],[x1,2055]],'f')
        area=cv2.intersectConvexConvex(q,pad)[0]/cv2.contourArea(pad)
        cross.append((float(area), p.stem+'.bmp'))
cross_names=[]
for ratio,name in sorted(cross,reverse=True):
    if ratio>0 and name not in cross_names: cross_names.append(name)
    if len(cross_names)==8: break
print('cross',cross_names,'hard',sorted(hard,key=lambda r:min(r[1]))[:12],flush=True)
(audit/'source_selection.json').write_text(json.dumps(dict(cross=cross_names,train4=hard),indent=2,default=float))
sets={'multi':[('val','C1_3826.bmp.bmp'),('val','C1_3862.bmp.bmp'),('train','C1_3628.bmp.bmp')],
      'cross':[('train',n) for n in cross_names]}
for group,items in sets.items():
    thumbs=[]
    for split,name in items:
        im=cv2.imread(str(ROOT/'data/images'/split/name))
        gt=read_boxes(ROOT/'data/labels_v3'/split/(Path(name).stem+'.txt'))
        overlay=cv2.LUT(im,lut)
        for c,q in gt:
            cv2.polylines(overlay,[q.astype(int)],True,(100,230,100) if c==4 else (230,150,30),5)
        preds=predicted(im)
        for c,q,s in preds:
            if c==4 and s>=.05: cv2.polylines(overlay,[q.astype(int)],True,(220,70,240),4)
        tag=name.split('.')[0]
        square=LetterBox((640,640))(image=im)
        cv2.imwrite(str(audit/(tag+'_640.png')),square)
        cv2.imwrite(str(audit/(tag+'_native.jpg')),overlay)
        if group=='multi':
            tiles=[]
            for j,(c,q) in enumerate(gt):
                if c!=4: continue
                center=q.mean(0).astype(int)
                x=np.clip(center[0]-200,0,im.shape[1]-400)
                y=np.clip(center[1]-160,0,im.shape[0]-320)
                tiles.append(label(cv2.LUT(im[y:y+320,x:x+400],lut),f'{tag} GT{j+1} native'))
            cv2.imwrite(str(audit/(tag+'_details.jpg')),np.vstack(tiles))
        thumbs.append(np.hstack([label(cv2.LUT(square,lut),tag+' 640'),label(cv2.resize(overlay,(640,640)), 'GT + predictions')]))
    if thumbs: cv2.imwrite(str(audit/(group+'.jpg')),np.vstack(thumbs))
