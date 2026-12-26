from pathlib import Path
import inspect
import runpy
import sys
import torch
from ultralytics.data import build as data_build
from ultralytics.models.yolo.detect import train as detect_train
folder=Path(__file__).resolve().parent;root=folder.parents[2]
source=inspect.getsource(data_build.build_dataloader)
old='6148914691236517205 + RANK'
assert source.count(old)==1
namespace=dict(vars(data_build))
exec(source.replace(old,'6148914691236517205 + RANK + (29 if shuffle else 0)'),namespace)
detect_train.build_dataloader=namespace['build_dataloader']
data=root/'runs/obb_v10_night/rare_rotate/data.yaml'
sys.argv=['train_v6.py','--start',str(root/'runs/obb_v10_night/lowlr_soup/alpha0.05.pt'),
 '--out',str(folder/'train'),'--data-yaml',str(data),
 '--eval-labels',str(root/'runs/obb_v8_probes/data/labels/val'),
 '--epochs','2','--workers','4','--device','0','--threads','4','--freeze','10','--lr0','.00001','--batch','4','--seed','83']
runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
