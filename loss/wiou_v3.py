"""
WIoU v3：Wise-IoU v3（动态非单调聚焦的边界框回归损失）

论文：Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism", 2023.

三个版本的递进：
    v1（距离注意力）  L = R_WIoU * L_IoU，R_WIoU = exp(dist² / (W²+H²))
    v3（非单调聚焦）  L = r * R_WIoU * L_IoU
        - 离群度   β = L_IoU* / L̄_IoU（L̄_IoU 为 L_IoU 的滑动均值，* 表示 detach）
        - 梯度增益 r = β / (δ · α^(β-δ))
        - 物理含义：β<δ 的高质量 anchor 增益被压低（防过拟合）；中等 β 被放大（重点）；
          β 很大的离群点被抑制（低质量样本的有害梯度不再带崩训练）。
          这正是 VisDrone 满图小目标/低质量样本需要的动态聚焦。

与仓库 v1（loss/wiou.py）的差异：仅叠加 r（v3 增益）。L_IoU 沿用 CIoU，便于 v1↔v3 隔离对比。
（论文原用 L_IoU=1-IoU；本仓库 v1 已用 1-CIoU，故 v3 保持一致，不引入第二个变量。）

超参（论文常用值，可调）：
    ALPHA = 1.9   非单调增益曲线形状
    DELTA = 3.0   β=δ 时 r=1 的分界
    MOMENTUM = 0.9  L̄_IoU 滑动均值动量
"""

from __future__ import annotations

import torch

from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

WIoU_EPS = 1e-7    # 防 W²+H² 为 0
WIoU_R_MAX = 8.0   # 距离注意力上界（同 v1，防梯度爆炸）
ALPHA = 1.9        # 非单调增益曲线形状
DELTA = 3.0        # β=δ 时 r=1
MOMENTUM = 0.9     # L̄_IoU 滑动均值动量
BETA_MAX = 10.0    # β 上界，防 α^(β-δ) 溢出


class WIoUv3BboxLoss(BboxLoss):
    """CIoU 换成 r * R_WIoU * (1-CIoU)，DFL 沿用父类。"""

    def __init__(self, reg_max: int = 16):
        super().__init__(reg_max)
        # L̄_IoU 滑动均值（buffer 随 .to(device) 迁移）；初值 1.0 会在前几个 batch 被动量快速冲掉
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz=None,
        stride=None,
        *args,
        **kwargs,
    ):
        fg_idx = fg_mask.nonzero(as_tuple=True) if fg_mask.dtype == torch.bool else fg_mask
        weight = target_scores[fg_idx].sum(-1, keepdim=True)

        pred_fg = pred_bboxes[fg_idx].float()
        target_fg = target_bboxes[fg_idx].float()

        ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)  # [N_fg, 1]
        liou = 1.0 - ciou

        # 距离注意力 R_WIoU（同 v1；带梯度，提供中心距离方向的梯度）
        px = (pred_fg[:, 0] + pred_fg[:, 2]) / 2.0
        py = (pred_fg[:, 1] + pred_fg[:, 3]) / 2.0
        tx = (target_fg[:, 0] + target_fg[:, 2]) / 2.0
        ty = (target_fg[:, 1] + target_fg[:, 3]) / 2.0
        tw = target_fg[:, 2] - target_fg[:, 0]
        th = target_fg[:, 3] - target_fg[:, 1]
        dist_sq = (px - tx) ** 2 + (py - ty) ** 2
        denom = tw**2 + th**2 + WIoU_EPS
        exponent = (dist_sq / denom).clamp(max=20.0)
        r_wiou = torch.exp(exponent).clamp(max=WIoU_R_MAX).unsqueeze(-1)  # [N_fg, 1]

        # 非单调聚焦增益 r_v3（detach，纯梯度增益）
        with torch.no_grad():
            liou_d = liou.detach()
            self.iou_mean.mul_(1.0 - MOMENTUM).add_(MOMENTUM * liou_d.mean())
            beta = (liou_d / self.iou_mean).clamp(max=BETA_MAX)  # 离群度 [N_fg, 1]
            r_v3 = (beta / (DELTA * (ALPHA ** (beta - DELTA)))).clamp(min=0.0)

        loss_wiou = r_v3 * r_wiou * liou
        loss_iou = (loss_wiou * weight).sum() / target_scores_sum

        # DFL：沿用父类/v1 逻辑
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


def patch_wiou_v3_loss():
    """把 BboxLoss 换成 WIoU v3（幂等）。"""
    from ultralytics.utils import loss as loss_mod

    loss_mod.BboxLoss = WIoUv3BboxLoss
