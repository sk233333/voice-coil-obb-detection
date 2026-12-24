"""Prespecified 50:50 interpolation of the pre-relabel model and its adapted descendant."""
from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

out=Path(__file__).resolve().parent
root=out.parents[2]
source=root/'runs/obb_n/weights/best.pt'
parser=argparse.ArgumentParser()
parser.add_argument('--replicate',action='store_true')
args=parser.parse_args()
adapted=root/'runs/obb_v4/native'/('seed84' if args.replicate else '.')/'train/weights/last.pt'
base=torch.load(source,map_location='cpu',weights_only=False)
target=torch.load(adapted,map_location='cpu',weights_only=False)
assert base.get('ema') is None and target.get('ema') is None
a=base['model'].float().eval()
b=target['model'].float().eval()
assert a.yaml==b.yaml and a.names==b.names
a_state=a.state_dict()
b_state=b.state_dict()
assert a_state.keys()==b_state.keys()
for key,value in b_state.items():
    if value.is_floating_point():
        assert torch.isfinite(value).all() and torch.isfinite(a_state[key]).all()
        value.copy_(value.lerp(a_state[key],.5))
    # BatchNorm integer update counts from the descendant are immaterial in eval.
ckpt={k:target[k] for k in ('version','docs','license','train_args')}
ckpt.update(model=b,ema=None,epoch=-1,optimizer=None,sources=[str(source),str(adapted)],alpha=.5)
path=out/('seed84.pt' if args.replicate else 'candidate.pt')
torch.save(ckpt,path)
assert all(torch.equal(b_state[k],v) for k,v in YOLO(str(path)).model.state_dict().items())
