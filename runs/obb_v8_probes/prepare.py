import collections
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import yaml

out=Path(__file__).resolve().parent
root=out.parents[1]
data=out/'data'
source=root/'data/labels_v4_human'
state=json.loads((root/'review/human_labeler_state.json').read_text())['items']
assert len(state)==700 and all(i['status']=='accepted' for i in state.values())
manifest=[]
stats={}
for split,expected in [('train',600),('val',100)]:
    images=sorted((root/'data/images'/split).glob('*.bmp'))
    assert len(images)==expected
    counts=collections.Counter()
    for kind in ['images','labels']:
        (data/kind/split).mkdir(parents=True)
    for im in images:
        assert state[split+'::'+im.name]['status']=='accepted'
        raw=(source/split/(im.stem+'.txt')).read_bytes()
        rows=np.loadtxt(raw.decode().splitlines(),ndmin=2)
        assert rows.shape[1]==9 and np.isfinite(rows).all()
        classes=rows[:,0].astype(int)
        assert np.array_equal(classes,rows[:,0]) and min(classes)>=0 and max(classes)<6
        assert not(0 in classes and len(classes)>1 or 1 in classes and 5 in classes)
        for row in rows:
            p=row[1:].astype('f').reshape(4,2)
            assert p.min()>=0 and p.max()<=1 and cv2.isContourConvex(p) and cv2.contourArea(p)>0,im
        counts.update(classes.tolist())
        reps=(4 if 1 in classes else 2 if 4 in classes else 1) if split=='train' else 1
        for k in range(reps):
            stem=im.stem+(f'__rep{k}' if k else '')
            (data/'images'/split/(stem+'.bmp')).symlink_to(im)
            (data/'labels'/split/(stem+'.txt')).write_bytes(raw)
        manifest.append([split,im.name,reps,hashlib.sha256(raw).hexdigest()])
    stats[split]=dict(unique=len(images),positions=sum(r[2] for r in manifest if r[0]==split),boxes=dict(counts))
cfg=yaml.safe_load((root/'data_clean_v4.yaml').read_text())
cfg['path']=str(data)
(data/'data.yaml').write_text(yaml.safe_dump(cfg))
(out/'manifest.json').write_text(json.dumps(manifest,indent=1))
(out/'protocol.json').write_text(json.dumps(dict(stats=stats,seed=83,epochs=10,freeze=10,lr0=.0002,selection='max full-100 polygon mAP50-95 over epochs 1..10',sampling='class 1 x4, else class 4 x2, others x1'),indent=2))
print(stats)
