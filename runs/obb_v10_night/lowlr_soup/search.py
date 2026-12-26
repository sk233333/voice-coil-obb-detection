from pathlib import Path
import json, hashlib
import numpy as np
import torch
from ultralytics import YOLO
import sys
folder=Path(__file__).resolve().parent; root=folder.parents[2]
sys.path.insert(0,str(root/'runs/obb_v4/polygon_eval')); import evaluate
torch.set_num_threads(2)
sources=[folder.parent/'rare_soup_fine2/alpha0.08.pt', folder.parent/'rare_rotate/lowlr08/train/weights/epoch0.pt']
models=[YOLO(str(x)).model.cpu().float().eval() for x in sources]
states=[x.state_dict() for x in models]
for alpha in [.05,.10,.20]:
 merged={k:(states[0][k]*(1-alpha)+states[1][k]*alpha if states[0][k].is_floating_point() else states[0][k]) for k in states[0]}
 m=models[0]; m.load_state_dict(merged,strict=True)
 ck=torch.load(sources[0],map_location='cpu',weights_only=False);ck.update(model=m,ema=None,optimizer=None,epoch=-1)
 path=folder/f'alpha{alpha:.2f}.pt';torch.save(ck,path)
 archive=evaluate.predict(path,folder/f'alpha{alpha:.2f}.npz',root/'runs/obb_v8_probes/data/labels/val')
 ap=evaluate.Scorer(archive).ap(np.ones(100,int))
 print(alpha,float(ap.mean()),(ap.mean(1)).tolist(),flush=True)
