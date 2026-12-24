"""Train the native YOLO regression/angle output layers on exact train-quadrilateral IoU.

The trainable layers act independently at each anchor. Cache their frozen input
at eight well-aligned anchors per object, then differentiate the exact same
YOLO decoder on those locations. No validation image or label enters training.
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import xywhr2xyxyxyxy, xyxyxyxy2xywhr
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.tal import dist2rbox

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / 'runs/obb_v2_no_dark/weights/best.pt'
SIZE = 640


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def area(points):
    # Center before applying the shoelace formula to retain FP32 precision.
    centered = points - points.mean(1, keepdim=True)
    return cross(centered, centered.roll(-1, 1)).sum(1).abs() / 2


def inside(points, quad):
    edges = quad.roll(-1, 1) - quad
    values = cross(edges[:, None], points[:, :, None] - quad[:, None])
    return (values >= -1e-5).all(-1) | (values <= 1e-5).all(-1)


def polygon_iou(pred, target):
    # All possible vertices of the intersection of two convex quadrilaterals.
    p, q = pred[:, :, None], target[:, None]
    a = (pred.roll(-1, 1) - pred)[:, :, None]
    b = (target.roll(-1, 1) - target)[:, None]
    denominator = cross(a, b)
    valid = denominator.abs() > 1e-7
    safe = torch.where(valid, denominator, 1.0)
    t = cross(q - p, b) / safe
    u = cross(q - p, a) / safe
    intersects = valid & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    intersections = p + a * torch.where(intersects, t, 0.0)[..., None]
    pts = torch.cat((pred, target, intersections.flatten(1, 2)), 1)
    mask = torch.cat((inside(pred, target), inside(target, pred), intersects.flatten(1)), 1)
    count = mask.sum(1)
    center = (pts * mask[..., None]).sum(1) / count.clamp_min(1)[:, None]
    centered = pts - center[:, None]
    angles = torch.atan2(centered[..., 1], centered[..., 0]).masked_fill(~mask, 8)
    index = angles.argsort(1)
    ordered = centered.gather(1, index[..., None].expand(-1,-1,2))
    position = torch.arange(pts.size(1), device=pts.device)[None, :]
    next_i = (position + 1) % count.clamp_min(1)[:, None]
    following = ordered.gather(1, next_i[..., None].expand(-1,-1,2))
    inter = (cross(ordered, following) * (position < count[:, None])).sum(1).abs() / 2
    return (inter / (area(pred) + area(target) - inter).clamp_min(1e-6)).clamp(0, 1)


def check_geometry():
    g = torch.Generator().manual_seed(80)
    one = torch.rand(192, 5, generator=g) * torch.tensor([50, 50, 34, 28, 3])
    one[:, 2:4] += 2
    two = one + torch.randn(one.shape, generator=g) * torch.tensor([9, 10, 2, 1, .5])
    two[:, 2:4].clamp_(min=1)
    p = xywhr2xyxyxyxy(one).requires_grad_()
    q = xywhr2xyxyxyxy(two)
    ious = polygon_iou(p, q)
    refs = []
    for a,b in zip(p.detach().numpy(), q.numpy()):
        inter = cv2.intersectConvexConvex(a,b)[0]
        refs.append(inter / (cv2.contourArea(a)+cv2.contourArea(b)-inter))
    diff = float((ious-torch.tensor(refs)).abs().max())
    assert diff < 2e-4 and torch.isfinite(torch.autograd.grad(ious.sum(), p)[0]).all()
    print('max exact polygon IoU difference vs OpenCV:',diff,flush=True)


def decode(head, level, regf, anglef, anchors):
    reg = head.cv2[level][-1]
    angle_layer = head.cv4[level][-1]
    logits = F.linear(regf, reg.weight[:,:,0,0], reg.bias)
    theta = (F.linear(anglef, angle_layer.weight[:,:,0,0], angle_layer.bias).sigmoid()-.25)*math.pi
    dist = logits.reshape(-1,4,head.reg_max).softmax(-1) @ torch.arange(head.reg_max,dtype=logits.dtype)
    return torch.cat((dist2rbox(dist,theta,anchors)*head.stride[level],theta),1)


@torch.no_grad()
def collect(model):
    net = model.model.eval()
    head = net.model[-1]
    buffers = {}
    handles = []
    def hook(key):
        def capture(_, inputs):
            buffers[key] = inputs[0]
        return capture
    for level in range(3):
        for key, branch in [('reg',head.cv2),('angle',head.cv4)]:
            handles.append(branch[level][-1].register_forward_pre_hook(hook((key,level))))
    groups=[[] for _ in range(3)]
    images=sorted((ROOT/'data/images/train').glob('*.bmp'))
    assert len(images)==600
    letterbox = LetterBox((SIZE,SIZE),auto=False)
    largest_error = 0
    for index,img in enumerate(images):
        image=cv2.imread(str(img))
        h,w=image.shape[:2]
        gain=min(SIZE/h,SIZE/w)
        nw,nh=round(w*gain),round(h*gain)
        offset=torch.tensor([round((SIZE-nw)/2-.1),round((SIZE-nh)/2-.1)])
        source=letterbox(image=image)
        x=torch.from_numpy(np.ascontiguousarray(source[:,:,::-1].transpose(2,0,1))).float().unsqueeze(0)/255
        y=net(x)[0][0].T
        labels=ROOT/'data/labels_v2/train'/(img.stem+'.txt')
        for obj,row in enumerate(labels.read_text().splitlines()):
            c,*vals=row.split()
            cls=int(c)
            points=torch.tensor(list(map(float,vals))).view(4,2)*torch.tensor([nw,nh])+offset
            gt=xyxyxyxy2xywhr(points[None])
            boxes=y[:,[0,1,2,3,10]]
            similarity=batch_probiou(gt, boxes)[0].clamp_min(0)
            score=(y[:,4+cls].clamp_min(1e-8).sqrt()*similarity.square())
            indices=score.topk(8).indices
            for level in range(3):
                side=SIZE//int(head.stride[level])
                start=sum((SIZE//int(s))**2 for s in head.stride[:level])
                selected=indices[(indices>=start)&(indices<start+side*side)]
                if not len(selected): continue
                local=selected-start
                regf=buffers['reg',level][0].flatten(1).T[local]
                anglef=buffers['angle',level][0].flatten(1).T[local]
                anchors=head.anchors.T[selected]
                orig=boxes[selected]
                decoded=decode(head,level,regf,anglef,anchors)
                largest_error=max(largest_error,(orig-decoded).abs().max().item())
                for i in range(len(local)):
                    groups[level].append((regf[i],anglef[i],anchors[i],points,orig[i],torch.tensor(cls)))
        if (index+1)%150==0:
            print(f'Cached {index+1} / {len(images)} training images',flush=True)
    for handle in handles: handle.remove()
    print('cached/native max decode difference (px or rad):',largest_error,flush=True)
    assert largest_error < .01
    return [tuple(torch.stack(column) for column in zip(*rows)) if rows else () for rows in groups]


def fit(cache, seed):
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    source=torch.load(BASE,map_location='cpu',weights_only=False)
    net=source['model'].float().eval().requires_grad_(False)
    head=net.model[-1]
    params=[]
    for branch in (head.cv2,head.cv4):
        for layers in branch:
            params.extend(layers[-1].requires_grad_(True).parameters())
    opt=torch.optim.AdamW(params,lr=.00035,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=160,eta_min=.000035)
    counts=torch.bincount(torch.cat([g[5] for g in cache if g]),minlength=6)
    weights=counts.max().div(counts.clamp_min(1)).sqrt().clamp(max=3)
    level_ids=torch.cat([torch.full((len(group[5]),),i) for i,group in enumerate(cache) if group])
    local_ids=torch.cat([torch.arange(len(group[5])) for group in cache if group])
    draw_weights=weights[torch.cat([group[5] for group in cache if group])]
    curve=[]
    for step in range(160):
        selection=torch.multinomial(draw_weights,128,replacement=True,generator=generator)
        opt.zero_grad()
        total=0.
        for level,g in enumerate(cache):
            take=local_ids[selection[level_ids[selection]==level]]
            if not len(take): continue
            r,a,anchor,target,original,_=[t[take] for t in g]
            pred=decode(head,level,r,a,anchor)
            target_iou=polygon_iou(xywhr2xyxyxyxy(pred),target)
            scaled=(pred[:,:4]-original[:,:4])/original[:,2:4].repeat(1,2).clamp_min(8.)
            # Soft anchor to the source model to limit drift on sparse examples.
            penalty=scaled.square().sum(1)+(pred[:,4]-original[:,4]).sin().square()
            total=total+((1-target_iou)+0.15*penalty).sum()/len(selection)
        assert torch.isfinite(total)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        curve.append((step+1,total.item()))
    # Reset runtime-only caches and preserve the standard Ultralytics model type.
    net.requires_grad_(False)
    ckpt={k:source[k] for k in ('version','license','docs','train_args')}
    ckpt.update(model=net,epoch=-1,ema=None,optimizer=None,
                experiment={'seed':seed,'steps':160,'method':'polygon_iou_terminal_regression'})
    path=OUT/f'seed{seed}.pt'
    torch.save(ckpt,path)
    with (OUT/f'seed{seed}_loss.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['step','loss'])
        writer.writerows(curve)
    print(f'seed {seed}: trained 160 optimizer steps, saved {path}',flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    check_geometry()
    cache=collect(YOLO(str(BASE)))
    assert sum(len(g[5]) for g in cache if g)==704*8
    for seed in (17,29):
        fit(cache,seed)
