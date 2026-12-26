"""Two matched probes. Train-time periodic orientation supervision on elongated class-4 positives."""
from pathlib import Path
import math
import runpy
import sys
import torch
from ultralytics.utils.loss import RotatedBboxLoss

folder=Path(__file__).resolve().parent
root=folder.parents[2]
gain=float(sys.argv[1])
assert gain in (0.,.25)
standard=RotatedBboxLoss.forward
def forward(self,pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,target_scores_sum,fg_mask):
    box,dfl=standard(self,pred_dist,pred_bboxes,anchor_points,target_bboxes,target_scores,target_scores_sum,fg_mask)
    if gain:
        gold=target_bboxes[fg_mask]
        pred=pred_bboxes[fg_mask]
        mass=target_scores[...,4][fg_mask]
        long=gold[:,2:4].amax(1)
        short=gold[:,2:4].amin(1).clamp_min(1e-6)
        weight=mass*(long>=3*short)
        pred_axis=pred[:,4]+(pred[:,3]>pred[:,2])*(math.pi/2)
        gold_axis=gold[:,4]+(gold[:,3]>gold[:,2])*(math.pi/2)
        penalty=(torch.sin(pred_axis-gold_axis).square()*weight).sum()/weight.sum().clamp_min(1)
        box=box+gain*penalty
    return box,dfl
RotatedBboxLoss.forward=forward
v8=root/'runs/obb_v8_probes'
sys.argv=['train_v6.py','--start',str(folder.parent/'refine_mirror_n_14/weights/last.pt'),
          '--out',str(folder/('control' if gain==0 else 'angle')),
          '--data-yaml',str(v8/'data/data.yaml'),'--eval-labels',str(v8/'data/labels/val'),
          '--epochs','2','--workers','4','--device','0','--threads','4','--freeze','10',
          '--lr0','.00005','--batch','4','--seed','83']
runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
