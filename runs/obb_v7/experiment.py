"""Run a paired 211-position experiment from exp0/e4, with exact AdamW-step snapshots."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from ultralytics import YOLO

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V6 = ROOT / 'runs/obb_v6'
START = next(V6.glob('exp0*/weights/epoch4.pt'))
A = (V6/'lists/v4_seed83_211.txt').read_text().splitlines()
audit = json.loads((OUT/'review/source_selection.json').read_text())
hard = [n for n, ious in audit['train4'] if min(ious)<.5] + ['C1_3628.bmp.bmp']
assert len(hard)==8
def classes(s):
    return {int(l.split()[0]) for l in (ROOT/'data/labels_v3/train'/(Path(s).stem+'.txt')).read_text().splitlines()}
# Protect known confusing normal leads, all cross-pad audit images, and rare classes.
protected = set(audit['cross']) | {'C1_773.bmp.bmp','C1_3723.bmp.bmp','C1_3548.bmp.bmp'}
pool=[s for s in A if classes(s)=={0} and Path(s).name not in protected]
drop=set(np.random.default_rng(83).choice(sorted(pool),2*len(hard),replace=False))
B=[s for s in A if s not in drop]+[s for s in A if Path(s).name in hard]*2
assert len(A)==len(B)==211
for arm,rows in [('A',A),('B',B)]:
    # Independent label caches. Unique aliases retain duplicate sampling positions.
    ds=OUT/('dataset_'+arm)
    for kind in ['images','labels']:
        (ds/kind/'train').mkdir(parents=True,exist_ok=True)
    paths=[]
    for j,s in enumerate(rows):
        src=Path(s)
        # Maintain the same filename ordering for common images as far as possible.
        name=src.stem+f'_{j:03d}'
        for kind,target,suffix in [('images',src,'.bmp'),('labels',ROOT/'data/labels_v3/train'/(src.stem+'.txt'),'.txt')]:
            dst=ds/kind/'train'/(name+suffix)
            if not dst.exists(): dst.symlink_to(target.resolve(strict=True))
        paths.append(str(ds/'images/train'/(name+'.bmp')))
    (OUT/(arm+'.txt')).write_text('\n'.join(rows)+'\n')
    cfg=yaml.safe_load((ROOT/'data_clean_v3.yaml').read_text())
    cfg.update(path=str(ds),train='images/train',val=str(ROOT/'data_clean_v3/images/val'))
    (ds/'data.yaml').write_text(yaml.safe_dump(cfg))
protocol=dict(start=str(START),sha256=hashlib.sha256(START.read_bytes()).hexdigest(),
              hard=hard,removed=sorted(drop),seed=83,steps=[10,20],learning_rate=.00025,
              epochs=3,gate='Repeat seed 84 if either A or B exceeds 2/16; keep step and arm fixed for reproduction.',
              per_arm={k:dict(positions=len(x),source_images=len(set(x)),positions_with_cls4=sum(4 in classes(s) for s in x)) for k,x in [('A',A),('B',B)]})
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))

def train(arm,seed):
    out=OUT/f'{arm}{seed}'
    if out.exists(): raise FileExistsError(out)
    model=YOLO(str(START),task='obb')
    seen=set()
    def snapshot(t):
        step=t.ema.updates
        if step not in (10,20) or step in seen: return
        state={int(st['step']) for st in t.optimizer.state.values() if 'step' in st}
        assert state=={step},(step,state)
        ema=deepcopy(t.ema.ema).half()
        torch.save(dict(model=None,ema=ema,updates=step,train_args=vars(t.args),epoch=t.epoch),out/f'step{step}.pt')
        seen.add(step)
        print('SNAPSHOT',arm,step,flush=True)
    model.add_callback('on_train_batch_end',snapshot)
    model.train(data=str(OUT/('dataset_'+arm)/'data.yaml'),project=str(OUT),name=out.name,
                epochs=3,batch=8,imgsz=640,workers=0,device='cpu',deterministic=True,seed=seed,
                optimizer='AdamW',lr0=.00025,lrf=.1,cos_lr=True,momentum=.937,weight_decay=.0005,
                warmup_epochs=0,nbs=32,freeze=10,mosaic=0,close_mosaic=0,fliplr=0,flipud=0,
                degrees=0,translate=0,scale=0,shear=0,perspective=0,mixup=0,cutmix=0,copy_paste=0,
                hsv_h=.002,hsv_s=.08,hsv_v=.12,val=False,amp=False,save=False,plots=False,rect=False,verbose=False)
    assert seen=={10,20}

if __name__=='__main__':
    for arm in 'AB': train(arm,int(sys.argv[1]))
