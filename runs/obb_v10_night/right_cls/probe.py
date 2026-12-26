from pathlib import Path
import runpy,sys,torch
folder=Path(__file__).resolve().parent;root=folder.parents[2]
from pathlib import Path
import runpy,sys,torch
from ultralytics.utils.loss import v8OBBLoss
original_init=v8OBBLoss.__init__
base_forward=torch.nn.BCEWithLogitsLoss.forward
def weighted_forward(self,logits,targets):
 loss=base_forward(self,logits,targets)
 weights=getattr(self,'class_weights',None)
 return loss if weights is None else loss*weights.to(device=loss.device,dtype=loss.dtype)
torch.nn.BCEWithLogitsLoss.forward=weighted_forward
def init(self,model):
 original_init(self,model)
 self.bce.class_weights=torch.tensor([1.,1.,1.,1.5,1.,1.])
v8OBBLoss.__init__=init
data=root/'runs/obb_v8_probes/data'
sys.argv=['train_v6.py','--start',str(folder.parent/'refine_mirror_n_14/weights/last.pt'),
 '--out',str(folder/'train2'),'--data-yaml',str(data/'data.yaml'),'--eval-labels',str(data/'labels/val'),
 '--epochs','2','--workers','4','--device','0','--threads','4','--freeze','10','--lr0','.00005','--batch','4','--seed','83']
runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
