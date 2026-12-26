"""LD 定位分布蒸馏补丁（YOLO11-OBB 原生兼容版，进程内挂载，不改 .venv / 不改导出模型结构）。

思想与超参来源：
  - Localization Distillation for Object Detection (Zheng et al., TPAMI 2023, arXiv:2204.05957)
  - 官方代码: https://github.com/HikariTJU/LD (Apache-2.0)
    - 损失类型: KnowledgeDistillationKLDivLoss (LD-main/mmdet/models/losses/kd_loss.py:40)
    - 官方超参: T=10, loss_weight=0.25, 软标签 softmax(logits/T), KL * T^2
    - VLR (Valuable Localization Region): 只在有价值定位区域蒸馏 -> 此处用 YOLO 正样本分配掩码 fg_mask

与 yolo-distiller 开源实现相比规避的坑：
  - 不引入任何需要训练的对齐卷积/生成器网络（LD-DFL 只比较 pred_distri logits），
    因此不存在「辅助网络参数未加入 optimizer」的隐患；
  - 教师始终保持 eval() 且 requires_grad_(False)，不会污染 BN running stats，梯度不回传教师；
  - 每个教师每个 batch 只做 1 次前向；支持多教师软概率平均（ensemble soft distribution）；
  - YOLO11 n/s/m 的 reg_max 均为 16，因此 s(9.75M) 或 m 教师可以直接蒸馏 n(2.68M) 学生，
    教师与学生 anchor 网格同为 stride 8/16/32（8400 点）一一对应。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def extract_dfl_logits(preds, reg_max: int, nc: int) -> torch.Tensor:
    """Extract pred_distri (B, 8400, 4*reg_max) from YOLO-OBB train or eval forward output."""
    feats = preds[0] if isinstance(preds[0], list) else preds[1][0]
    batch = feats[0].shape[0]
    no = reg_max * 4 + nc
    cat = torch.cat([xi.view(batch, no, -1) for xi in feats], 2)
    pred_distri = cat[:, : reg_max * 4, :]
    return pred_distri.permute(0, 2, 1).contiguous()


def dfl_kd_loss(student_logits: torch.Tensor, teacher_logits_list: list[torch.Tensor],
                mask: torch.Tensor, T: float = 10.0) -> torch.Tensor:
    """Ensemble LD-DFL loss on positive locations.

    Args:
        student_logits: (B, A, 4*R) student DFL logits.
        teacher_logits_list: list of (B, A, 4*R) detached teacher DFL logits.
        mask: (B, A) bool positive mask (fg_mask).
        T: distillation temperature (LD default 10).
    Returns:
        Scalar KD loss averaged over positive locations and 4 box sides.
    """
    if mask.sum() == 0:
        return (student_logits * 0).sum()
    s = student_logits[mask].float().view(-1, 4, student_logits.shape[-1] // 4)  # (N, 4, R)
    t_probs = []
    for t_logits in teacher_logits_list:
        t = t_logits[mask].float().view_as(s)
        t_probs.append(F.softmax(t / T, dim=-1))
    p_teacher = torch.stack(t_probs, dim=0).mean(dim=0).detach()  # ensemble mean prob (N, 4, R)
    log_p_s = F.log_softmax(s / T, dim=-1)
    # KL(P_teacher || P_student) * T^2, summed over bins R, averaged over 4 sides and N locations
    kl_per_side = (p_teacher * (torch.log(p_teacher.clamp_min(1e-12)) - log_p_s)).sum(dim=-1)  # (N, 4)
    return (kl_per_side * (T * T)).mean()


class LDDistillWrapper:
    """Wraps an existing v8OBBLoss criterion (or an already loss-patched criterion)."""

    def __init__(self, base_criterion, teacher_models: list, T: float = 10.0, kd_gain: float = 0.05):
        self.base = base_criterion
        self.teachers = [getattr(t, "module", t).eval() for t in teacher_models]
        for t in self.teachers:
            for p in t.parameters():
                p.requires_grad_(False)
        self.T = float(T)
        self.kd_gain = float(kd_gain)
        self.last_kd_loss = 0.0
        self._fg_mask = None
        # Hook inner bbox_loss to capture fg_mask without duplicating TAL assignment logic
        self._hook_handle = self.base.bbox_loss.register_forward_pre_hook(self._capture_mask)

    def _capture_mask(self, module, args):
        # RotatedBboxLoss.forward(pred_dist, pred_bboxes, anchor_points, target_bboxes,
        #                        target_scores, target_scores_sum, fg_mask)
        if len(args) >= 7:
            self._fg_mask = args[6]
        return None

    # Expose common attributes in case trainer/others access them
    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)

    def to(self, device=None, *args, **kwargs):
        self.base.to(device, *args, **kwargs) if device is not None else self.base.to(*args, **kwargs)
        if device is not None:
            for t in self.teachers:
                t.to(device)
        return self

    @torch.no_grad()
    def _teacher_forward_logits(self, images: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for t in self.teachers:
            tp = t(images)
            out.append(extract_dfl_logits(tp, self.base.reg_max, self.base.nc))
        return out

    def __call__(self, preds, batch):
        self._fg_mask = None
        loss_vec, loss_items = self.base(preds, batch)
        # forward hook handle stays alive across batches

        if self.kd_gain > 0 and self._fg_mask is not None and self._fg_mask.sum() > 0:
            # Reuse student raw logits directly from preds (no extra student forward!)
            s_logits = extract_dfl_logits(preds, self.base.reg_max, self.base.nc)
            t_logits_list = self._teacher_forward_logits(batch["img"])
            kd_raw = dfl_kd_loss(s_logits, t_logits_list, self._fg_mask, self.T)
            self.last_kd_loss = float(kd_raw.detach().item())
            kd_weighted = self.kd_gain * kd_raw * loss_vec.new_tensor(batch["img"].shape[0])
            # Add to box slot (index 0) so BaseTrainer's loss_vec.sum() includes KD
            loss_vec = torch.stack([loss_vec[0] + kd_weighted, loss_vec[1], loss_vec[2]])
        return loss_vec, loss_items
