"""Add a train-only aligned rotated IoU term for classes 2, 3, 4."""
from pathlib import Path
import runpy
import sys

import cv2
import numpy as np
import torch
from ultralytics.utils.loss import RotatedBboxLoss
from ultralytics.utils.ops import xywhr2xyxyxyxy


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def inside(points, polygon):
    edge = polygon.roll(-1, dims=1) - polygon
    side = cross(edge[:, None], points[:, :, None] - polygon[:, None])
    return (side >= 0).all(-1) | (side <= 0).all(-1)


def polygon_iou(pred, gold):
    # Work in a shared local coordinate system to reduce area cancellation.
    a = xywhr2xyxyxyxy(pred) - gold[:, None, :2]
    b = xywhr2xyxyxyxy(gold) - gold[:, None, :2]
    u = (a.roll(-1, dims=1) - a)[:, :, None]
    v = (b.roll(-1, dims=1) - b)[:, None]
    offset = b[:, None] - a[:, :, None]
    denom = cross(u, v)
    parallel = denom.abs() < 1e-7
    safe = denom.masked_fill(parallel, 1.)
    t, s = cross(offset, v) / safe, cross(offset, u) / safe
    intersect = ~parallel & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
    intersection = a[:, :, None] + t.clamp(0., 1.)[..., None] * u
    points = torch.cat((a, b, intersection.flatten(1, 2)), 1)
    valid = torch.cat((inside(a, b), inside(b, a), intersect.flatten(1)), 1)
    centroid = (points * valid[..., None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]
    points = points - centroid[:, None]
    angle = torch.atan2(points[..., 1], points[..., 0]).masked_fill(~valid, 4.)
    permutation = angle.argsort(1)
    ordered = points.gather(1, permutation[..., None].expand(-1, -1, 2))
    ordered = torch.where(valid.gather(1, permutation)[..., None], ordered, ordered[:, :1])
    area = .5 * cross(ordered, ordered.roll(-1, dims=1)).sum(1).abs()
    union = pred[:, 2:4].prod(1) + gold[:, 2:4].prod(1) - area
    return (area / union.clamp_min(1e-7)).clamp(0., 1.)


def check():
    rand = torch.Generator().manual_seed(26)
    a, b = [torch.rand(256, 5, generator=rand) for _ in range(2)]
    for boxes in (a, b):
        boxes[:, 2:4] = boxes[:, 2:4] * 2 + .005
        boxes[:, 4] *= np.pi
    b[:2] = a[:2]
    b[2:4, 0] += 10
    a.requires_grad_()
    actual = polygon_iou(a, b)
    x, y = [xywhr2xyxyxyxy(box.detach()).numpy() for box in (a,b)]
    ref = []
    for poly, other in zip(x,y):
        area = cv2.intersectConvexConvex(poly,other)[0]
        ref.append(area / (cv2.contourArea(poly)+cv2.contourArea(other)-area))
    error = np.max(np.abs(actual.detach().numpy()-ref))
    actual.sum().backward()
    assert error < 2e-4 and torch.isfinite(a.grad).all(), error
    print('max abs IoU error',error,flush=True)


if __name__ == '__main__':
    check()
    if '--check' in sys.argv:
        sys.exit()
    standard = RotatedBboxLoss.forward
    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        box, dfl = standard(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask)
        mass = target_scores[..., 2:5].sum(-1)
        selected = fg_mask & (mass > 0)
        if selected.any():
            iou = polygon_iou(pred_bboxes[selected], target_bboxes[selected])
            box = box + .4 * ((1. - iou) * mass[selected]).sum() / target_scores_sum
        return box, dfl
    RotatedBboxLoss.forward = forward
    folder = Path(__file__).resolve().parent
    root = folder.parents[2]
    data = root/'runs/obb_v8_probes/data'
    sys.argv = ['train_v6.py','--start',str(folder.parent/'refine_mirror_n_14/weights/last.pt'),
                '--out',str(folder/'train'),'--data-yaml',str(data/'data.yaml'),
                '--eval-labels',str(data/'labels/val'),'--epochs','2','--workers','4',
                '--device','0','--threads','4','--freeze','10','--lr0','.00005','--batch','4','--seed','83']
    runpy.run_path(str(root/'runs/obb_v6/train_v6.py'),run_name='__main__')
