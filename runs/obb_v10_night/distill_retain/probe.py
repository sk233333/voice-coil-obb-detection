"""Add soft class targets from the frozen 11s teacher on high-score anchors."""
from pathlib import Path
import runpy
import sys

import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.utils.loss import v8OBBLoss

folder = Path(__file__).resolve().parent
root = folder.parents[2]
teacher = YOLO(str(folder.parent/'refine_s_transfer_18/weights/epoch0.pt')).model.float().eval()
teacher.requires_grad_(False)
prior = YOLO(str(folder.parent/'refine_mirror_n_14/weights/last.pt')).model.float().eval()
prior.requires_grad_(False)
standard = v8OBBLoss.__call__

def distill(self, preds, batch):
    losses, items = standard(self, preds, batch)
    if not torch.is_grad_enabled():
        return losses, items
    features, _ = preds
    with torch.no_grad():
        teacher.to(batch['img'].device)
        raw, _ = teacher(batch['img'])
        targets = raw[:, [5,7], :]
        prior.to(batch['img'].device)
        prior_raw, _ = prior(batch['img'])
        retained = prior_raw[:, [4,6,8,9], :]
    logits = torch.cat([f[:, [4*self.reg_max+1,4*self.reg_max+3]].flatten(2) for f in features],2)
    assert logits.shape == targets.shape
    mask = targets >= .05
    penalty = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    weight = targets*mask
    loss = (penalty*weight).sum()/weight.sum().clamp_min(1)
    other = torch.cat([f[:, [4*self.reg_max+c for c in (0,2,4,5)]].flatten(2) for f in features],2)
    # Equal class weighting for the strongest anchors on each training image.
    top_scores, indices = retained.topk(12, dim=2)
    previous_logits = torch.logit(top_scores.clamp(1e-6,1-1e-6))
    preservation = F.smooth_l1_loss(other.gather(2,indices), previous_logits)
    loss = loss + preservation
    losses = losses.clone()
    losses[1] += .25*loss*logits.shape[0]
    return losses,items

v8OBBLoss.__call__ = distill
data = root/'runs/obb_v8_probes/data'
sys.argv=['train_v6.py','--start',str(folder.parent/'refine_mirror_n_14/weights/last.pt'),
          '--out',str(folder/'train'),'--data-yaml',str(data/'data.yaml'),
          '--eval-labels',str(data/'labels/val'),'--epochs','2','--workers','4',
          '--device','0','--threads','4','--freeze','10','--lr0','.00005','--batch','4','--seed','83']
runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
