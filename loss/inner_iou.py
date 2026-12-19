"""
Inner-IoU：带辅助边界框的 IoU 损失（专门针对小目标）

论文：Zhang et al., "Inner-IoU: More Effective Intersection over Union Loss
with Auxiliary Bounding Box", 2023。

核心：把预测框与目标框都按因子 r(<1) 朝中心缩成「内部辅助框」，再在辅助框上算
CIoU（即 Inner-CIoU）。r=1 时退化为普通 CIoU。
对小目标（框小、IoU 梯度稀疏）更敏感、回归更快；对大目标则缓解 IoU 饱和。
VisDrone 满图小目标，r 通常取 0.5~0.7（越小越偏小目标，但过小会不稳定）。

DFL / cls 损失沿用 Ultralytics 原样，只替换 BboxLoss 里的 IoU 项。
"""

from __future__ import annotations

import torch

from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist

# ---------- 论文超参（训练前可改这里）----------
INNER_IOU_R = 0.7  # 内部框缩放因子；1.0=退化 CIoU；小目标可试 0.5


def xyxy_to_inner(xyxy: torch.Tensor, r: float) -> torch.Tensor:
    """把 [N,4] xyxy 框按因子 r 朝中心缩成内部框。"""
    x1, y1, x2, y2 = xyxy.unbind(dim=-1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1).clamp(min=0.0) * r
    h = (y2 - y1).clamp(min=0.0) * r
    return torch.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dim=-1)


class InnerIoUBboxLoss(BboxLoss):
    """CIoU 换成 Inner-CIoU，DFL 沿用父类。"""

    def __init__(self, reg_max: int = 16, r: float = INNER_IOU_R):
        super().__init__(reg_max)
        self.r = r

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
        # 8.4 用 nonzero 索引，避免布尔 mask 在新版 gather 上的同步问题
        fg_idx = fg_mask.nonzero(as_tuple=True) if fg_mask.dtype == torch.bool else fg_mask
        weight = target_scores[fg_idx].sum(-1, keepdim=True)

        pred_fg = pred_bboxes[fg_idx].float()
        target_fg = target_bboxes[fg_idx].float()

        inner_pred = xyxy_to_inner(pred_fg, self.r)
        inner_target = xyxy_to_inner(target_fg, self.r)

        # Inner-CIoU：在内部框上算 CIoU。bbox_iou 返回 [N_fg, 1]
        iou = bbox_iou(inner_pred, inner_target, xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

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


def patch_inner_iou_loss():
    """把 BboxLoss 换成 Inner-CIoU（幂等）。"""
    from ultralytics.utils import loss as loss_mod

    loss_mod.BboxLoss = InnerIoUBboxLoss
