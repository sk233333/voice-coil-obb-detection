"""Train/evaluate serially on the frozen split; save sparse checkpoints and rank by macro polygon AP."""
from pathlib import Path
import csv, json, hashlib, os, random, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
BASE=ROOT/'runs/obb_v8_probes'
START=BASE/'exp0/weights/epoch7.pt'
os.environ['YOLO_CONFIG_DIR']=str(OUT/'runtime')
os.environ['YOLO_OFFLINE']='true'
sys.path.insert(0,str(ROOT/'runs/obb_v4/polygon_eval'))
import evaluate as ev
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.data.augment import RandomFlip

class PadMirror:
    def __init__(self):
        self.flip=RandomFlip(p=1.0,direction='horizontal')

    def __call__(self, labels):
        if random.random()<.5:
            labels=self.flip(labels)
            c=labels['cls']
            labels['cls']=np.where(c==2,3,np.where(c==3,2,c)).astype(c.dtype)
        return labels

class MirrorTrainer(OBBTrainer):
    def build_dataset(self,img_path,mode='train',batch=None):
        ds=super().build_dataset(img_path,mode,batch)
        if mode=='train':
            ds.transforms.insert(-1,PadMirror())
        return ds

def score(path,archive,name):
    a=np.load(archive)
    assert np.array_equal(a['files'],ref['files']) and a['split_sha256']==ref['split_sha256']
    assert str(a['weight_sha256'])==hashlib.sha256(path.read_bytes()).hexdigest()
    ap=ev.Scorer(a).ap(np.ones(len(a['files']),int));sel=(a['cls']==4)&(a['score']>=.05)
    tp=int(a['hit'][sel,0].sum())
    return dict(name=name,weight=str(path),archive=str(archive),map=float(ap.mean()),classes=ap.mean(1).tolist(),tp4=tp,fp4=int(sel.sum())-tp)
def save():
    table=sorted(rows.values(),key=lambda r:-r['map'])
    p=OUT/'leaderboard.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(table,indent=1));tmp.replace(p)

def run(name,start,epochs,lr,mirror,seed=83,freeze=0,augment=False,period=5):
    folder=OUT/name
    if not folder.exists():
        model=YOLO(str(start),task='obb')
        model.train(trainer=MirrorTrainer if mirror else OBBTrainer,data=str(BASE/'data/data.yaml'),
          project=str(OUT),name=name,epochs=epochs,batch=8,workers=4,device=0,imgsz=640,amp=False,
          optimizer='AdamW',nbs=32,lr0=lr,lrf=.08,cos_lr=True,freeze=freeze,
          warmup_epochs=1 if epochs>=20 else 0,seed=seed,deterministic=True,
          mosaic=0,close_mosaic=0,mixup=0,cutmix=0,copy_paste=0,fliplr=0,flipud=0,
          scale=.06 if augment else 0,translate=.018 if augment else 0,degrees=2 if augment else 0,
          hsv_h=.002,hsv_s=.08,hsv_v=.12,weight_decay=.0005,momentum=.937,
          save_period=period,save=True,val=False,plots=False,verbose=False)
        del model
        torch.cuda.empty_cache()
    with (folder/'results.csv').open() as f:
        assert len(list(csv.DictReader(f)))==epochs,name
    checkpoints=sorted((folder/'weights').glob('epoch*.pt'))+[folder/'weights/last.pt']
    for ck in checkpoints:
        target=folder/'eval'/(ck.stem+'.npz')
        target.parent.mkdir(exist_ok=True)
        if not target.exists(): ev.predict(ck,target,BASE/'data/labels/val')
        r=score(ck,target,name+'/'+ck.stem); rows[r['name']]=r;save()
    print('SCORED',name,sorted(((r['name'],r['map']) for r in rows.values()),key=lambda t:-t[1])[:3],flush=True)
def best_of(prefix):
    return Path(max((r for r in rows.values() if r['name'].startswith(prefix+'/')),key=lambda r:r['map'])['weight'])

if __name__=='__main__':
    ref=np.load(BASE/'exp0/eval/epoch7.npz')
    rows={}
    for name,folder in [('baseline',BASE/'exp0'),('previous_full',ROOT/'runs/obb_v9_literature/unfreeze')]+[(n,OUT/n) for n in ('unfreeze4','mined4','control4')]:
        for a in (folder/'eval').glob('epoch*.npz'):
            if name=='baseline' and a.stem!='epoch7': continue
            r=score(folder/'weights'/(a.stem+'.pt'),a,name+'/'+a.stem); rows[r['name']]=r
    save()
    torch.set_num_threads(8)
    run('mirror_n',START,12,.00012,True,period=3)
    run('s_transfer',OUT/'yolo11s-obb.pt',60,.00075,True,augment=True,period=10)
    run('n_transfer',ROOT/'weights/yolo11n-obb.pt',60,.00075,True,augment=True,period=10)
    tz=ZoneInfo('Asia/Shanghai')
    cutoff=datetime(2026,12,26,8,35,tzinfo=tz)
    i=0
    while datetime.now(tz)<cutoff:
        # Alternate candidate families, mixing adaptation and regularized fine-tuning.
        # Refine the leading checkpoint within the family, not a repeatedly mined validation subset.
        family=['s_transfer','n_transfer','mirror_n'][i%3]
        eligible=[r for r in rows.values() if r['name'].startswith(family+'/') or r['name'].startswith('refine_'+family+'_')]
        weight=Path(max(eligible,key=lambda r:r['map'])['weight'])
        run(f'refine_{family}_{i:02d}',weight,12,[.0001,.00005,.00016][(i//3)%3],
            mirror=i%2==0,seed=91+i,freeze=[0,4,0][i%3],augment=i%2==1,period=4)
        i+=1
