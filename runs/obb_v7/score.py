import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'runs/obb_v4/polygon_eval'))
from evaluate import predict, Scorer, NAMES

def score(key, archive, base):
    for field in ('files','split_sha256','targets','ultralytics'):
        assert np.array_equal(archive[field],base[field]),field
    ap=Scorer(archive).ap(np.ones(len(archive['files']),int))
    sel=(archive['cls']==4)&(archive['score']>=.05)
    targets=archive['targets'][:,4]
    hits=archive['hit'][sel,0]
    indices=archive['image'][sel]
    tps=np.bincount(indices[hits],minlength=len(targets))
    fps=np.bincount(indices[~hits],minlength=len(targets))
    single=targets==1
    multi=targets>1
    assert np.all(tps<=targets)
    rows=[dict(image=str(name),gt=int(t),tp=int(tp),fp=int(fp)) for name,t,tp,fp in zip(archive['files'],targets,tps,fps)]
    with (OUT/(key+'_image.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return dict(map=round(float(ap.mean()*100),3),ap4=round(float(ap[4].mean()*100),3),tp=int(tps.sum()),fp=int(fps.sum()),single_tp=int(tps[single].sum()),single_gt=int(targets[single].sum()),multi_tp=int(tps[multi].sum()),multi_gt=int(targets[multi].sum()),hits=[r['image'] for r in rows if r['tp']])
if __name__=='__main__':
    v6=ROOT/'runs/obb_v6'
    base=np.load(next(v6.glob('exp0*/eval/epoch4.npz')))
    results={'exp0_e4':score('exp0_e4',base,base)}
    results['exp9']=score('exp9',np.load(next(v6.glob('exp9*/eval/epoch1.npz'))),base)
    for p in sorted(OUT.glob('[AB][0-9][0-9]/step*.pt')):
        path=p.with_suffix('.npz')
        arc=np.load(path) if path.exists() else predict(p,path,ROOT/'data/labels_v3/val')
        assert str(arc['weight_sha256'])==hashlib.sha256(p.read_bytes()).hexdigest()
        key=p.parent.name+'_'+p.stem
        results[key]=score(key,arc,base)
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
