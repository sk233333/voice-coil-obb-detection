"""Paired fixed-budget final-layer fine-tuning of a standard six-class OBB model."""
import copy
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.loss import RotatedBboxLoss, v8OBBLoss


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
WEIGHTS = ROOT / "runs/obb_v2_no_dark/weights/best.pt"
DATA = ROOT / "data_clean_v2_no_dark.yaml"
SEED, STEPS, BATCH, LR = 41, 120, 8, 0.0002


def bounded_kl(pred, target):
    # KL(N_pred || N_target), using a standard deviation of side/2.
    pxy, pwh, pa = pred[:, :2], pred[:, 2:4].clamp_min(1e-5), pred[:, 4]
    txy, twh, ta = target[:, :2], target[:, 2:4].clamp_min(1e-5), target[:, 4]
    pw, ph = pwh.unbind(-1)
    tw, th = twh.unbind(-1)
    dx, dy = (pxy - txy).unbind(-1)
    c2, s2 = (pa - ta).cos().square(), (pa - ta).sin().square()
    trace = (pw.square() * c2 + ph.square() * s2) / tw.square()
    trace += (pw.square() * s2 + ph.square() * c2) / th.square()
    dx_t = dx * ta.cos() + dy * ta.sin()
    dy_t = dy * ta.cos() - dx * ta.sin()
    mahalanobis = 4 * ((dx_t / tw).square() + (dy_t / th).square())
    log_det_ratio = 2 * (twh.log() - pwh.log()).sum(-1)
    kl = (0.5 * (trace + mahalanobis + log_det_ratio - 2)).clamp_min(0)
    distance = torch.log1p(kl)
    return distance / (1 + distance)


def test_kl():
    a = torch.tensor([[3., 2., 20., 3., 0.4]], dtype=torch.float64)
    torch.testing.assert_close(bounded_kl(a, a), torch.zeros(1, dtype=a.dtype), atol=1e-12, rtol=0)
    b = a.clone()
    b[:, 4] += 0.2
    dist = bounded_kl(b, a)
    assert 0 < dist.item() < 1
    square = a.clone()
    square[:, 2] = square[:, 3]
    rotated = square.clone()
    rotated[:, 4] += 0.2
    assert bounded_kl(rotated, square).item() < 1e-12
    alt = a[:, [0, 1, 3, 2, 4]].clone()
    alt[:, 4] += math.pi / 2
    torch.testing.assert_close(bounded_kl(alt, a), torch.zeros(1, dtype=a.dtype), atol=1e-12, rtol=0)
    b[:, 0] += 1
    scale = a.new_tensor([3, 3, 3, 3, 1])
    torch.testing.assert_close(bounded_kl(b, a), bounded_kl(b * scale, a * scale), atol=1e-12, rtol=0)
    b.requires_grad_()
    bounded_kl(b, a).sum().backward()
    assert torch.isfinite(b.grad).all()


class BlendedLoss(RotatedBboxLoss):
    def forward(self, pred_dist, pred_bboxes, anchors, targets, scores, score_sum, mask):
        iou, dfl = super().forward(pred_dist, pred_bboxes, anchors, targets, scores, score_sum, mask)
        weights = scores.sum(-1)[mask]
        kl = (bounded_kl(pred_bboxes[mask], targets[mask]) * weights).sum() / score_sum
        return 0.7 * iou + 0.3 * kl, dfl


def make_dataset(temp):
    imgs = temp / "images/train"
    lbls = temp / "labels/train"
    imgs.mkdir(parents=True)
    lbls.mkdir(parents=True)
    for image in sorted((ROOT / "data/images/train").glob("*.bmp")):
        (imgs / image.name).symlink_to(image)
        target = ROOT / "data/labels_v2/train" / (image.stem + ".txt")
        assert target.is_file()
        (lbls / target.name).symlink_to(target)
    return YOLODataset(img_path=str(imgs), task="obb", data=yaml.safe_load(DATA.read_text()),
                       imgsz=640, augment=False, rect=False, cache=False, hyp=get_cfg())


def final_layers(model):
    head = model.model[-1]
    layers = [scale[-1] for group in (head.cv2, head.cv3, head.cv4) for scale in group]
    assert len(layers) == 9 and all(isinstance(x, torch.nn.Conv2d) and x.kernel_size == (1, 1) for x in layers)
    return layers


def cached_forward(layers, inputs):
    raw = [layer(x) for layer, x in zip(layers, inputs)]
    feats = [torch.cat((raw[i], raw[i + 3]), 1) for i in range(3)]
    angles = torch.cat([logit.flatten(2) for logit in raw[6:]], 2)
    return feats, (angles.sigmoid() - 0.25) * math.pi


def cache_inputs(model, dataset, temp):
    captures = {}
    def bind(index):
        def capture(module, args):
            captures[index] = args[0].detach()
        return capture
    layers = final_layers(model)
    hooks = [layer.register_forward_pre_hook(bind(i)) for i, layer in enumerate(layers)]
    labels, features = [], []
    largest_error = 0.
    try:
        with torch.no_grad():
            for first in range(0, len(dataset), BATCH):
                rows = [dataset[i] for i in range(first, min(first + BATCH, len(dataset)))]
                labels.extend((row['cls'], row['bboxes']) for row in rows)
                images = torch.stack([r['img'] for r in rows]).float() / 255
                assert images.shape[1:] == (3, 640, 640)
                (_, (reference, reference_angle)) = model(images)
                inputs = [captures[i] for i in range(len(layers))]
                if first == 0:
                    features = [np.memmap(temp / f"activation_{i}.bin", mode="w+", dtype="float32",
                                          shape=(len(dataset), *x.shape[1:])) for i, x in enumerate(inputs)]
                for feature, x in zip(features, inputs):
                    feature[first:first + len(rows)] = x.numpy()
                if first == 0 or first + len(rows) == len(dataset):
                    cached = [torch.from_numpy(f[first:first + len(rows)]) for f in features]
                    feats, angles = cached_forward(layers, cached)
                    for observed, expected in zip([*feats, angles], [*reference, reference_angle]):
                        largest_error = max(largest_error, float((observed - expected).abs().max()))
                        torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-6)
                if first % 120 == 0:
                    print(f"cached {first + len(rows)}/{len(dataset)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    for feature in features:
        feature.flush()
    return labels, features, largest_error


def make_schedule(labels):
    rng = np.random.default_rng(SEED)
    image_classes = [set(cls.int().flatten().tolist()) for cls, _ in labels]
    freq = Counter(c for classes in image_classes for c in classes)
    factors = np.array([min(4., max((math.sqrt(max(freq.values()) / freq[c]) for c in classes), default=1.))
                        for classes in image_classes])
    ids = list(range(len(labels)))
    repeats = np.ones(len(labels), dtype=np.int32)
    while len(ids) < BATCH * STEPS:
        weights = np.where(repeats < 4, factors / repeats, 0)
        i = int(rng.choice(len(labels), p=weights / weights.sum()))
        repeats[i] += 1
        ids.append(i)
    rng.shuffle(ids)
    return np.array(ids).reshape(STEPS, BATCH), {str(k): freq[k] for k in sorted(freq)}


def train_arms(base, labels, features, schedule):
    arms = {}
    for name in ("tfa", "tfa_kld"):
        model = copy.deepcopy(base)
        layers = final_layers(model)
        params = [param for layer in layers for param in layer.parameters()]
        for param in params:
            param.requires_grad_(True)
        criterion = v8OBBLoss(model)
        if name == "tfa_kld":
            criterion.bbox_loss = BlendedLoss(criterion.reg_max)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0005)
        arms[name] = (model, layers, criterion, opt)
    with (OUT / "train.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "arm", "box_loss", "cls_loss", "dfl_loss"])
        for step, ids in enumerate(schedule, 1):
            inp = [torch.from_numpy(f[ids]) for f in features]
            batch = {
                "cls": torch.cat([labels[i][0] for i in ids]),
                "bboxes": torch.cat([labels[i][1] for i in ids]),
                "batch_idx": torch.cat([torch.full((len(labels[i][0]),), bi) for bi, i in enumerate(ids)]),
            }
            for name, (_, layers, criterion, opt) in arms.items():
                opt.zero_grad(set_to_none=True)
                loss, items = criterion(cached_forward(layers, inp), batch)
                assert torch.isfinite(loss).all()
                (loss.sum() / len(ids)).backward()
                torch.nn.utils.clip_grad_norm_([p for l in layers for p in l.parameters()], 10., error_if_nonfinite=True)
                opt.step()
                writer.writerow([step, name, *items.tolist()])
            if step % 10 == 0:
                stream.flush()
                print(f"trained paired arms {step}/{STEPS}", flush=True)
    return arms


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    cv2.setNumThreads(0)
    test_kl()
    base = YOLO(str(WEIGHTS)).model.float().eval()
    base.requires_grad_(False)
    base.args = get_cfg(overrides=base.args)
    with TemporaryDirectory(dir=OUT, prefix="features_") as tmp:
        temp = Path(tmp)
        dataset = make_dataset(temp)
        assert len(dataset) == 600
        labels, features, largest_error = cache_inputs(base, dataset, temp)
        schedule, freq = make_schedule(labels)
        names = [Path(path).name for path in dataset.im_files]
        (OUT / "schedule.json").write_text(json.dumps([[names[i] for i in batch] for batch in schedule]))
        method = {"base": str(WEIGHTS), "base_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                  "train_images": len(dataset), "class_image_frequency": freq, "optimizer_steps": STEPS,
                  "batch": BATCH, "lr": LR, "seed": SEED, "schedule": "same 960 draws; every original present once or more, max 4, square-root inverse frequency tempered by existing draws",
                  "source": ["https://arxiv.org/abs/2003.06957", "https://arxiv.org/abs/2106.01883"],
                  "optimizer": "AdamW(weight_decay=0.0005), clip_grad_norm=10, constant lr",
                  "augmentation": "Ultralytics validation LetterBox, fixed 640 square, no stochastic augmentation",
                  "cache": "FP32 last linear conv inputs; raw outputs and angles checked first and final batches",
                  "max_abs_raw_reconstruction_error": largest_error, "frozen": "All BN and all parameters except 9 final 1x1 conv weights and biases",
                  "losses": {"tfa": "standard Ultralytics v8OBBLoss",
                             "tfa_kld": "replace bbox term by 0.7*ProbIoU_loss + 0.3*weighted_bounded_KL(pred||target); assignment, BCE and DFL unchanged"},
                  "selection": "fixed final step for both arms without intermediate validation"}
        (OUT / "method.json").write_text(json.dumps(method, indent=2) + "\n")
        arms = train_arms(base, labels, features, schedule)
        del features
    ckpt0 = torch.load(WEIGHTS, weights_only=False, map_location="cpu")
    base_state = base.state_dict()
    for name, (model, _, _, _) in arms.items():
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        allowed = {key for key, param in model.named_parameters() if param.requires_grad}
        changed = {key for key, x in model.state_dict().items() if not torch.equal(x, base_state[key])}
        assert len(allowed) == 18 and changed and changed <= allowed
        model.args = vars(model.args)
        ckpt = {k: ckpt0[k] for k in ("version", "license", "docs", "train_args")}
        ckpt.update(model=model.eval(), ema=None, optimizer=None, epoch=-1)
        path = dest / "best.pt"
        torch.save(ckpt, path)
        candidate = YOLO(str(path))
        assert all(torch.equal(t, candidate.model.state_dict()[key]) for key, t in model.state_dict().items())
        result = candidate.val(data=str(DATA), imgsz=640, device="cpu", workers=0, batch=BATCH, plots=False,
                               verbose=True, project=str(dest), name="val", exist_ok=True)
        summary = {"mAP50": float(result.box.map50), "mAP50-95": float(result.box.map),
                   "classes": {str(c): dict(zip(("precision", "recall", "AP50", "AP50-95"),
                                                map(float, result.class_result(i))))
                               for i, c in enumerate(result.ap_class_index)},
                   "images": 100, "instances": int(sum(result.nt_per_class)), "steps": STEPS,
                   "changed_tensors": sorted(changed), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        assert summary["instances"] == 116
        (dest / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("FINAL", name, summary["mAP50"], summary["mAP50-95"], summary["classes"]["4"], flush=True)


if __name__ == "__main__":
    main()
