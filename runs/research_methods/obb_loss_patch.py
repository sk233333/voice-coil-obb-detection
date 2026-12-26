"""Process-local training-only loss fusion patches for Ultralytics 8.3.x YOLO11-OBB.

Usage (never edits site-packages, zero effect on inference graph / ONNX export):
    from ultralytics import YOLO
    from obb_loss_patch import attach_loss_fusion

    model = YOLO(".../epoch.pt", task="obb")
    attach_loss_fusion(model, kld_alpha=0.25, angle_gain=0.2, neg_cls_weight=[1,0.6,1,1,0.5,1])
    model.train(data="data_clean_v4.yaml", ...)

References:
  - KLD loss: Yang et al., NeurIPS 2021, ported from MMRotate kld_loss/xy_wh_r_2_xy_sigma.
  - angle_loss: Ultralytics YOLO26 OBB `calculate_angle_loss` (official main branch source).
  - Negative-class gradient damping: simplified static counterpart of EQL v2 (CVPR 2021)
    and Seesaw Loss (arXiv:2008.10032) for rare positive classes (here classes 1 and 4).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
from ultralytics.utils.loss import RotatedBboxLoss
from ultralytics.utils.metrics import probiou


def xy_wh_r_2_xy_sigma(xywhr: torch.Tensor):
    shape = xywhr.shape
    wh = xywhr[..., 2:4].clamp(min=1e-7, max=1e7).reshape(-1, 2)
    r = xywhr[..., 4].reshape(-1)
    cos_r, sin_r = torch.cos(r), torch.sin(r)
    R = torch.stack((cos_r, -sin_r, sin_r, cos_r), dim=-1).reshape(-1, 2, 2)
    S = 0.5 * torch.diag_embed(wh)
    sigma = R.bmm(S.square()).bmm(R.permute(0, 2, 1)).reshape(shape[:-1] + (2, 2))
    return xywhr[..., :2], sigma


def kld_loss_rot(pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor,
                 fun: str = "log1p", tau: float = 1.0, alpha: float = 1.0,
                 sqrt: bool = True, symmetric: bool = True) -> torch.Tensor:
    """Per-element KLD rotated-box loss in [0, 1], exactly 0 for identical boxes."""
    xy_p, Sigma_p = xy_wh_r_2_xy_sigma(pred_bboxes)
    xy_t, Sigma_t = xy_wh_r_2_xy_sigma(target_bboxes)

    def _kld(sp, st, mup, mut):
        det_p = sp.det().clamp(min=1e-12)
        sp_inv = torch.stack((sp[..., 1, 1], -sp[..., 0, 1],
                              -sp[..., 1, 0], sp[..., 0, 0]), dim=-1).reshape(-1, 2, 2)
        sp_inv = sp_inv.reshape(sp.shape) / det_p.unsqueeze(-1).unsqueeze(-1)
        dxy = (mup - mut).unsqueeze(-1)
        xy_dist = 0.5 * dxy.permute(0, 2, 1).bmm(sp_inv).bmm(dxy).view(-1)
        whr_dist = 0.5 * sp_inv.bmm(st).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        whr_dist = whr_dist + 0.5 * (sp.det().clamp(min=1e-12).log() - st.det().clamp(min=1e-12).log()) - 1
        d = (xy_dist / (alpha * alpha) + whr_dist).clamp(min=1e-9)
        return d

    d = _kld(Sigma_p, Sigma_t, xy_p, xy_t)
    if symmetric:
        # Jeffreys (symmetric KL) / 2 keeps symmetric & zero at identity
        d = 0.5 * (d + _kld(Sigma_t, Sigma_p, xy_t, xy_p))
    if sqrt:
        d = ((d - 1e-6).clamp(min=0.0) + 1e-12).sqrt()
    if fun == "log1p":
        d = torch.log1p(d)
    elif fun == "none":
        pass
    elif fun != "sqrt":
        raise ValueError(fun)
    if tau >= 1.0:
        return 1.0 - 1.0 / (tau + d)
    return d / tau


def angle_loss_yolo26(pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor,
                      weight: torch.Tensor, lambda_val: float = 3.0) -> torch.Tensor:
    """Exact port of Ultralytics `calculate_angle_loss` numerator (per-element, unnormalized)."""
    w_t, h_t = target_bboxes[:, 2].clamp(min=1e-6), target_bboxes[:, 3].clamp(min=1e-6)
    log_ar = torch.log(w_t / h_t)
    scale_weight = torch.exp(-(log_ar ** 2) / (lambda_val ** 2))
    delta_theta = pred_bboxes[:, 4] - target_bboxes[:, 4]
    delta_theta_wrapped = delta_theta - torch.round(delta_theta / math.pi) * math.pi
    return scale_weight * (torch.sin(2 * delta_theta_wrapped) ** 2) * weight


class FusionRotatedBboxLoss(RotatedBboxLoss):
    def __init__(self, reg_max: int, kld_alpha: float = 0.25, angle_gain: float = 0.2,
                 kld_fun: str = "log1p", kld_tau: float = 1.0):
        super().__init__(reg_max)
        self.kld_alpha = kld_alpha
        self.angle_gain = angle_gain
        self.kld_fun = kld_fun
        self.kld_tau = kld_tau

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou_piou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_piou = ((1.0 - iou_piou) * weight).sum() / target_scores_sum
        loss = (1.0 - self.kld_alpha) * loss_piou

        if self.kld_alpha > 0:
            # sqrt=False avoids infinite sqrt derivative near zero KLD (NaN risk)
            l_kld = kld_loss_rot(pred_bboxes[fg_mask], target_bboxes[fg_mask],
                                 fun=self.kld_fun, tau=self.kld_tau, sqrt=False)
            loss = loss + self.kld_alpha * ((l_kld * weight).sum() / target_scores_sum)

        if self.angle_gain > 0:
            l_ang = angle_loss_yolo26(pred_bboxes[fg_mask], target_bboxes[fg_mask], weight)
            loss = loss + self.angle_gain * (l_ang.sum() / target_scores_sum)

        if self.dfl_loss is not None:
            from ultralytics.utils.loss import bbox2dist
            from ultralytics.utils.ops import xywh2xyxy
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_bboxes.device)
        return loss, loss_dfl


class RareNegBCEWrapper(nn.Module):
    """Wraps criterion.bce (BCEWithLogitsLoss, reduction='none') with per-class negative damping."""

    def __init__(self, base_bce: nn.Module, neg_weights: list[float]):
        super().__init__()
        self.base_bce = base_bce
        self.register_buffer("neg_w", torch.tensor(neg_weights, dtype=torch.float32))

    def forward(self, pred_scores, target_scores):
        bce = self.base_bce(pred_scores, target_scores)
        w = self.neg_w.to(bce.dtype).view(1, 1, -1)
        is_neg = (target_scores < 0.5).to(bce.dtype)
        mult = is_neg * w + (1.0 - is_neg)
        return bce * mult


def patch_criterion(crit, kld_alpha: float = 0.25, angle_gain: float = 0.2,
                    neg_cls_weight: list[float] | None = None,
                    kld_fun: str = "log1p", kld_tau: float = 1.0):
    crit.bbox_loss = FusionRotatedBboxLoss(
        crit.reg_max, kld_alpha=kld_alpha, angle_gain=angle_gain, kld_fun=kld_fun, kld_tau=kld_tau
    ).to(crit.device)
    if neg_cls_weight is not None:
        crit.bce = RareNegBCEWrapper(crit.bce, neg_cls_weight).to(crit.device)
    return crit


def attach_loss_fusion(model, kld_alpha: float = 0.25, angle_gain: float = 0.2,
                       neg_cls_weight: list[float] | None = None,
                       kld_fun: str = "log1p", kld_tau: float = 1.0):
    """Register Ultralytics callback so patch is applied when trainer builds criterion.

    Works for both fresh training and resuming/fine-tuning; training-only, never exported.
    """
    def _apply(trainer):
        trainer.model.criterion = patch_criterion(
            trainer.model.criterion, kld_alpha=kld_alpha, angle_gain=angle_gain,
            neg_cls_weight=neg_cls_weight, kld_fun=kld_fun, kld_tau=kld_tau,
        )

    model.add_callback("on_train_start", _apply)
    return model
