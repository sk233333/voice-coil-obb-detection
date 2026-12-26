from pathlib import Path
import runpy
import sys
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import RotatedBboxLoss

folder = Path(__file__).resolve().parent
root = folder.parents[2]
standard = RotatedBboxLoss.forward

def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
    box, dfl = standard(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask)
    mass = target_scores[..., 3][fg_mask]
    gold = target_bboxes[fg_mask]
    delta = pred_bboxes[fg_mask][:,:2] - gold[:,:2]
    theta = gold[:,4]
    x = delta[:,0]*theta.cos() + delta[:,1]*theta.sin()
    y = -delta[:,0]*theta.sin() + delta[:,1]*theta.cos()
    offset = torch.stack((x,y),1)/gold[:,2:4].clamp_min(.1)
    error = F.smooth_l1_loss(offset,torch.zeros_like(offset),beta=.1,reduction='none').sum(1)
    return box+.5*(mass*error).sum()/target_scores_sum, dfl

RotatedBboxLoss.forward = forward
data = root/'runs/obb_v8_probes/data'
sys.argv = ['train_v6.py','--start',str(folder.parent/'refine_mirror_n_14/weights/last.pt'),
            '--out',str(folder/'train'),'--data-yaml',str(data/'data.yaml'),'--eval-labels',str(data/'labels/val'),
            '--epochs','2','--workers','4','--device','0','--threads','4','--freeze','10','--lr0','.00005','--batch','4','--seed','83']
runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
