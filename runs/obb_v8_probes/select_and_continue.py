"""Select the full-validation winner and continue on the same frozen data."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import yaml

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'runs/obb_v4/polygon_eval'))
import evaluate as ev

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def chosen(run):
    folder=out/run
    metrics=json.loads((folder/'epoch_metrics.json').read_text())
    rows={k:v for k,v in metrics['epochs'].items() if k.startswith('epoch')}
    assert len(rows)==(30 if run=='main30' else 10)
    key=max(rows,key=lambda k:rows[k]['all_mAP50_95'])
    archive=np.load(folder/'eval'/(key+'.npz'))
    weights=folder/'weights'/(key+'.pt')
    assert digest(weights)==str(archive['weight_sha256'])
    selected=(archive['cls']==4)&(archive['score']>=.05)
    total=int(archive['targets'][:,4].sum())
    tp=int(archive['hit'][selected,0].sum())
    checkpoint=torch.load(weights,weights_only=False,map_location='cpu')
    return dict(run=run,epoch=int(key[5:])+1,weight=str(weights),hash=digest(weights),
        split=str(archive['split_sha256']),mAP=rows[key]['all_mAP50_95'],
        classes={c:r['AP50_95'] for c,r in rows[key]['classes_all'].items()},
        tp4=tp,gt4=total,fp4=int(selected.sum())-tp,updates=checkpoint['updates'],
        last_map=rows['epoch'+str(len(rows)-1)]['all_mAP50_95'])

if __name__=='__main__':
    while not all((out/r/'epoch_metrics.json').exists() for r in ('v2','exp0')):
        time.sleep(15)
    configs=[yaml.safe_load((out/r/'args.yaml').read_text()) for r in ('v2','exp0')]
    assert all(configs[0][k]==configs[1][k] for k in configs[0] if k not in ('model','name','save_dir'))
    probes=[chosen(r) for r in ('v2','exp0')]
    assert probes[0]['split']==probes[1]['split']
    winner=max(probes,key=lambda p:p['mAP'])
    result=dict(probes=probes,selected_probe=winner)
    path=out/'selection.json'
    path.write_text(json.dumps(result,indent=2))
    # Carry the selected checkpoint into the low end of the agreed 30-50 epoch budget.
    cmd=[sys.executable,'-u',str(root/'runs/obb_v6/train_v6.py'),'--start',winner['weight'],
         '--data-yaml',str(out/'data/data.yaml'),'--out',str(out/'main30'),'--seed','83',
         '--epochs','30','--threads','8','--lr0','0.0002','--freeze','10','--batch','8',
         '--eval-labels',str(out/'data/labels/val')]
    with (out/'main30.log').open('w') as log:
        subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    main=chosen('main30')
    assert main['split']==winner['split']
    result.update(main=main,retained=max([main,winner],key=lambda p:p['mAP']))
    path.write_text(json.dumps(result,indent=2))
