"""
WIoU：Wise-IoU（带距离注意力的边界框回归损失）

论文：Tong et al., "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism", 2023.

本实现用 WIoU v1 的核心（距离注意力）：
    R_WIoU = exp( (‖c_p - c_gt‖²) / (W_gt² + H_gt²) )
    L_WIoU = R_WIoU * (1 - CIoU)

含义：目标越小（W_gt²+H_gt² 越小），同样的中心偏移会被放大得越狠，从而把回归梯度
聚焦到「难定位的小目标」上。这正是 VisDrone 的短板（满图小目标）。
与 NWD 的本质区别：NWD 换掉了 IoU 度量；WIoU 保留 IoU/CIoU，只加一个乘性注意力权重。

注意：AMP 下像素坐标平方会溢出 FP16，故这里强制 FP32 计算（同 loss/reploss.py）。
DFL 完全沿用父类逻辑。
"""

from __future__ import annotations

import torch

from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

WIoU_EPS = 1e-7  # 防止 W_gt²+H_gt² 为 0
WIoU_R_MAX = 8.0  # 距离注意力上界，防止极端预测框导致梯度爆炸


class WIoUBboxLoss(BboxLoss):
    """CIoU 换成 R_WIoU * (1-CIoU)，DFL 沿用父类。"""

    def __init__(self, reg_max: int = 16):
        super().__init__(reg_max)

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

        # FP32 计算 WIoU 项（像素坐标平方在 FP16 下会溢出）
        pred_fg = pred_bboxes[fg_idx].float()
        target_fg = target_bboxes[fg_idx].float()

        ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)  # [N_fg, 1]

        # 距离注意力 R_WIoU
        px = (pred_fg[:, 0] + pred_fg[:, 2]) / 2.0
        py = (pred_fg[:, 1] + pred_fg[:, 3]) / 2.0
        tx = (target_fg[:, 0] + target_fg[:, 2]) / 2.0
        ty = (target_fg[:, 1] + target_fg[:, 3]) / 2.0
        tw = target_fg[:, 2] - target_fg[:, 0]
        th = target_fg[:, 3] - target_fg[:, 1]
        dist_sq = (px - tx) ** 2 + (py - ty) ** 2
        denom = tw**2 + th**2 + WIoU_EPS
        # 先 clamp 指数再 exp：退化 GT（tw=th=0 → denom≈1e-7）会让 dist_sq/denom→∞，
        # exp(∞)=inf 再经 clamp 的反向产生 0*inf=NaN（epoch149 崩的根因）。exp(20) 有限，梯度安全。
        exponent = (dist_sq / denom).clamp(max=20.0)
        r = torch.exp(exponent).clamp(max=WIoU_R_MAX).unsqueeze(-1)  # [N_fg, 1]，避免与 [N_fg,1] 的 ciou 广播成外积

        loss_wiou = r * (1.0 - ciou)
        loss_iou = (loss_wiou * weight).sum() / target_scores_sum

        # DFL：完全沿用父类/NWD 逻辑
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


def patch_wiou_loss():
    """把 BboxLoss 换成 WIoU（幂等）。"""
    from ultralytics.utils import loss as loss_mod

    loss_mod.BboxLoss = WIoUBboxLoss
