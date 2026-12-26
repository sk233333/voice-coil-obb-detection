from pathlib import Path
import json, random
from collections import Counter
out=Path(__file__).resolve().parent
base=out.parents[2]/'runs/obb_v8_probes'
train=base/'data/images/train'
labels=base/'data/labels/train'
original=sorted(train.glob('*.bmp'))
assert len(original)==646
rows=json.loads((base/'manifest.json').read_text())
extra=[]; normal=[]
for split,name,reps,_ in rows:
    if split!='train':continue
    image=train/name
    kinds={int(l.split()[0]) for l in (labels/(image.stem+'.txt')).read_text().splitlines()}
    if kinds=={0}:normal.append(image)
    if 1 in kinds: extra.extend([image]*3)
    elif 4 in kinds:extra.append(image)
drop=set(random.Random(271).sample(normal,len(extra)))
sample=[f for f in original if f not in drop]+extra
assert len(sample)==len(original)
for key,lst in [('control',original),('rare',sample)]:
    (out/(key+'.txt')).write_text('\n'.join(str(f) for f in lst)+'\n')
(out/'sampling.json').write_text(json.dumps(dict(positions=len(sample),extra=Counter(f.name for f in extra),removed=sorted(f.name for f in drop)),indent=1))
