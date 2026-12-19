"""
NWD Loss：Normalized Wasserstein Distance
论文：Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection"

对应论文改动 4：在 YOLOv8 原有 CIoU + DFL 上，把 box 损失改成

    L_box = λ * L_CIoU + (1-λ) * L_NWD

小目标问题
----------
IoU / CIoU 对“差 1～2 个像素”极其敏感：两个 8x8 的框错开 2 像素，IoU 会崩。
NWD 把框看成 2D 高斯（中心为均值、宽高的一半为标准差），用 Wasserstein-2 距离
衡量两个高斯的差异，再归一化到 (0,1]，对极小框更平滑。

公式
----
框 (cx, cy, w, h)  ↔  高斯 N(m, Σ)，m=(cx,cy)，Σ=diag((w/2)^2, (h/2)^2)

    W2^2 = ||m1-m2||^2 + ||Σ1^{1/2}-Σ2^{1/2}||_F^2
         = (cx1-cx2)^2 + (cy1-cy2)^2 + ((w1-w2)^2 + (h1-h2)^2) / 4

    NWD = exp(-W2^2 / C)
    L_NWD = 1 - NWD

C 是归一化常数。原论文对 640 输入常用 12.8，本文件做成可改超参。
λ 默认 0.5，消融时扫 {0.3, 0.5, 0.7} 即可。

DFL / cls 损失保持 Ultralytics 原样，只改 BboxLoss 里的 IoU 项。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist

# ---------- 论文超参（训练前可改这里，不必改 Ultralytics 源码）----------
NWD_LAMBDA = 0.5  # λ，CIoU 权重；1-λ 为 NWD 权重
NWD_C = 12.8  # 归一化常数 C，与 640 输入配套；若 imgsz=1024 可试 20.48


def xyxy_to_nwd(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, c: float = NWD_C) -> torch.Tensor:
    """
    计算 NWD 相似度（越大越好，范围 (0,1]）。

    Args:
        pred_xyxy:   [N, 4]  xyxy
        target_xyxy: [N, 4]  xyxy
        c: 归一化常数 C
    Returns:
        nwd: [N]  每个正样本一对框的 NWD
    """
    # 转中心点 + 宽高（高斯均值与轴对齐标准差的 2 倍）
    px1, py1, px2, py2 = pred_xyxy.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(dim=-1)

    pcx = (px1 + px2) / 2.0
    pcy = (py1 + py2) / 2.0
    pw = (px2 - px1).clamp(min=0.0)
    ph = (py2 - py1).clamp(min=0.0)

    tcx = (tx1 + tx2) / 2.0
    tcy = (ty1 + ty2) / 2.0
    tw = (tx2 - tx1).clamp(min=0.0)
    th = (ty2 - ty1).clamp(min=0.0)

    # W2^2 平方 Wasserstein 距离（NWD 论文原公式用 W2^2，指数里不再开方）
    center_dist = (pcx - tcx) ** 2 + (pcy - tcy) ** 2
    wh_dist = ((pw - tw) ** 2 + (ph - th) ** 2) / 4.0
    w2_sq = (center_dist + wh_dist).clamp(min=0.0)

    return torch.exp(-w2_sq / c)


class NWDBboxLoss(BboxLoss):
    """
    替换 Ultralytics BboxLoss：
    - 定位：λ*(1-CIoU) + (1-λ)*(1-NWD)
    - DFL：完全沿用父类逻辑
    """

    def __init__(self, reg_max=16, nwd_lambda: float = NWD_LAMBDA, nwd_c: float = NWD_C):
        super().__init__(reg_max)
        self.nwd_lambda = nwd_lambda
        self.nwd_c = nwd_c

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
        """
        对齐 Ultralytics 8.4 的 BboxLoss.forward 签名（多了 imgsz、stride）。

        pred_bboxes / target_bboxes 已是 xyxy，且 target 已除以 stride。
        """
        # 8.4 用 nonzero 索引，避免布尔 mask 在新版 gather 上的同步问题
        fg_idx = fg_mask.nonzero(as_tuple=True) if fg_mask.dtype == torch.bool else fg_mask
        weight = target_scores[fg_idx].sum(-1, keepdim=True)

        pred_fg = pred_bboxes[fg_idx]
        target_fg = target_bboxes[fg_idx]

        # ----- CIoU：官方默认定位损失 -----
        # bbox_iou 返回 [N_fg, 1]，不能再 unsqueeze，否则与 loss_nwd 的 [N_fg, 1]
        # 广播成 [N_fg, N_fg] 外积，把 box_loss 放大 ~N_fg 倍（此前 box_loss≈12800 的来源）
        iou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)
        loss_ciou = 1.0 - iou

        # ----- NWD：针对极小框的平滑定位损失 -----
        nwd = xyxy_to_nwd(pred_fg, target_fg, c=self.nwd_c)
        loss_nwd = (1.0 - nwd).unsqueeze(-1)

        loss_box = self.nwd_lambda * loss_ciou + (1.0 - self.nwd_lambda) * loss_nwd
        loss_iou = (loss_box * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        elif imgsz is not None and stride is not None:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist_n = pred_dist * stride
            pred_dist_n[..., 0::2] /= imgsz[1]
            pred_dist_n[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist_n[fg_idx], target_ltrb[fg_idx], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


def patch_bbox_loss():
    """
    把 Ultralytics 的 BboxLoss.forward 换成 NWD 联合损失。
    必须在 YOLO().train() 之前调用（见 register.apply_yolov8_patches）。
    """
    from ultralytics.utils import loss as loss_mod

    # 直接替换类，v8DetectionLoss.__init__ 里的 BboxLoss(...) 会实例化本类
    loss_mod.BboxLoss = NWDBboxLoss
