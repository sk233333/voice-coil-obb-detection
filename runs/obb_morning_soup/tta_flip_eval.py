import os, sys, math, tempfile
os.environ['OMP_NUM_THREADS'] = '16'
import numpy as np, torch, cv2
from pathlib import Path
torch.set_num_threads(16)
from ultralytics import YOLO
from ultralytics.utils import nms
from ultralytics.utils.nms import TorchNMS, batch_probiou
from ultralytics.models.yolo.obb.predict import OBBPredictor
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runs/obb_v4/polygon_eval'))
import evaluate as ev

def main(weights):
    yolo = YOLO(str(weights), task='obb')
    model = yolo.model.eval()
    pred = OBBPredictor(overrides=dict(model=str(weights), task='obb', conf=0.001, iou=0.7, max_det=300, imgsz=640, device='cpu', half=False, rect=False))
    pred.setup_model(model=model)
    pred.model = yolo
    pred.args = type('A', (), dict(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=300, task='obb'))()

    images = sorted((ROOT / 'data/images/val').glob('*.bmp'))
    targets, gt, split_sha = ev.load_gt(images, ROOT / 'runs/obb_v8_probes/data/labels/val')
    gt_pack = ev._pack_polys(gt)

    def unflip_det(d):
        out = d.clone()
        out[:, 0] = 640.0 - d[:, 0]
        out[:, 6] = math.pi - d[:, 6]
        c = out[:, 5].clone()
        out[:, 5] = torch.where(c == 2, torch.tensor(3.0), torch.where(c == 3, torch.tensor(2.0), c))
        return out

    o1_list, o2_list, tensors, pre_res, o2_list_only = [], [], [], [], []
    with torch.no_grad():
        for im_p in images:
            im0 = cv2.imread(str(im_p))
            im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=im0)
            t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)[::-1])).float().div(255).unsqueeze(0)
            o1 = model(t)[0]
            o2 = model(torch.flip(t, dims=[3]))[0]
            o2u = torch.cat([640.0 - o2[:, 0:1], o2[:, 1:2], o2[:, 2:3], o2[:, 3:4], o2[:, 4:5], o2[:, 5:6], o2[:, 7:8], o2[:, 6:7], o2[:, 8:10], math.pi - o2[:, 10:11]], dim=1)
            cat = torch.cat([o1, o2u], dim=2)
            pre_res.append(nms.non_max_suppression(cat, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0])
            tensors.append((im0, t))
            o1_list.append(nms.non_max_suppression(o1, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0])
            u2 = unflip_det(nms.non_max_suppression(o2, 0.001, 0.7, None, False, max_det=300, nc=6, rotated=True)[0])
            o2_list.append(u2)
            o2_list_only.append(u2)

    def score_dets(det_lists):
        cls_ids, scores, image_ids, matched = [], [], [], []
        for index, det in enumerate(det_lists):
            r = pred.construct_result(det, tensors[index][1], tensors[index][0], str(images[index]))
            polys = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            clss = r.obb.cls.cpu().numpy().astype(int)
            confs = r.obb.conf.cpu().numpy()
            for c in range(6):
                idx = np.flatnonzero(clss == c)
                idx = idx[np.argsort(-confs[idx], kind='stable')]
                if not len(idx):
                    continue
                matched.extend(ev.match_boxes(gt[index][c], [cv2.convexHull(polys[i]) for i in idx]))
                scores.extend(confs[idx].tolist())
                cls_ids.extend([c] * len(idx))
                image_ids.extend([index] * len(idx))
        hit = np.asarray(matched, bool).reshape(-1, 10)
        g_img, g_cls, g_poly = gt_pack
        with tempfile.NamedTemporaryFile(suffix='.npz') as tf:
            np.savez(tf.name, targets=targets, cls=np.array(cls_ids, int), score=np.array(scores, np.float32),
                     image=np.array(image_ids, int), hit=hit, files=np.array([p.name for p in images]),
                     split_sha256=split_sha, weight_sha256='tta', g_img=g_img, g_cls=g_cls, g_poly=g_poly)
            a = np.load(tf.name)
            return ev.Scorer(a).ap(np.ones(100, int)).mean(1) * 100

    for name, lst in [('baseline', o1_list), ('branch2_only', o2_list_only), ('pre_16800', pre_res)]:
        r = score_dets(lst)
        print(f"{name}: mAP={r.mean():.4f}% cls={[round(x,2) for x in r]}", flush=True)
    for iou_t in (0.4, 0.5, 0.6, 0.7):
        merged = []
        for d1, d2 in zip(o1_list, o2_list):
            both = torch.cat([d1, d2], 0)
            boxes = torch.cat([both[:, :4], both[:, 6:7]], 1)
            keep = TorchNMS.fast_nms(boxes, both[:, 4], iou_t, iou_func=batch_probiou)[:300]
            merged.append(both[keep])
        r = score_dets(merged)
        print(f"union_iou{iou_t}: mAP={r.mean():.4f}% cls={[round(x,2) for x in r]}", flush=True)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'runs/obb_morning_soup/u6_r2_best.pt')
