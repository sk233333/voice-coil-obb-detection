from pathlib import Path
import hashlib,json,sys,torch,numpy as np
from ultralytics import YOLO
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'runs/obb_v4/polygon_eval'))
import evaluate as ev
base=root/'runs/obb_v8_probes/exp0'
sources=[base/'weights/epoch7.pt',out/'unfreeze4/weights/epoch3.pt',out/'mined4/weights/epoch3.pt']
folder=out/'uniform_soup'
folder.mkdir(exist_ok=True)
models=[YOLO(str(s)).model.cpu().float().eval() for s in sources]
states=[m.state_dict() for m in models]
for s in states[1:]: assert s.keys()==states[0].keys()
with torch.no_grad():
 for k,t in states[0].items():
  if t.is_floating_point():t.copy_(torch.stack([s[k] for s in states]).mean(0))
ck=torch.load(sources[0],map_location='cpu',weights_only=False)
ck.update(model=models[0],ema=None,optimizer=None,epoch=-1,updates=0)
w=folder/'model.pt'
torch.save(ck,w)
a=ev.predict(w,folder/'val.npz',root/'runs/obb_v8_probes/data/labels/val')
b=np.load(base/'eval/epoch7.npz')
d=ev.compare(b,np.load(folder/'val.npz'),2000,17)
m=(a['cls']==4)&(a['score']>=.05)
tp=int(a['hit'][m,0].sum())
d.update(sources=[str(s) for s in sources],weights=[1/3]*3,tp4=tp,fp4=int(m.sum())-tp)
(folder/'comparison.json').write_text(json.dumps(d,indent=2))
print(ev.report(ev.Scorer(a).ap(np.ones(100,int)))['polygon_mAP50_95'],tp,d['fp4'],d['paired_image_bootstrap_95pct'])
