"""
RepLoss：排斥损失（Repulsion Loss），针对密集遮挡的小目标。

论文：Wang et al., "Repulsion Loss: Detecting Pedestrians in a Crowd", CVPR 2018.

动机
----
NWD 解决的是「极小框 IoU 不稳定」（尺寸），但没解决 VisDrone 的核心痛点：
「目标密集、互相遮挡，预测框容易被邻近目标拉走」。RepLoss 让每个正样本的预测框
既吸引到自己的 GT，又排斥其他 GT（RepGT 项）和其他预测框（RepBox 项）。

本实现先做 RepGT（主项）：
    L_RepGT = Σ SmoothLn(IoG(P, G_rep)) / |P+|
    G_rep = 与 P 的 IoU 最大、且非其指定 GT 的邻近 GT
    IoG(P,G) = |P∩G| / |G|（交集 / 邻近 GT 面积，比 IoU 对遮挡更稳）
    SmoothLn(x) = -ln(1-x)  (x<σ) ; (x-σ)/(1-σ)-ln(1-σ)  (x≥σ)，σ=0.5

集成方式：patch v8DetectionLoss.get_assigned_targets_and_loss，在原 box 损失上叠加
REPLOSS_WEIGHT * hyp.box * L_RepGT（与 box 损失同尺度，REPLOSS_WEIGHT 即论文的 α）。
与 NWD 正交，可叠加（--loss nwd --reploss）。
"""

from __future__ import annotations

import math

import torch

REPLOSS_WEIGHT = 0.1  # RepGT 权重（论文 α=0.5 是针对 smooth-L1 尺度；VisDrone 密集、SmoothLn 均值~1.1，0.5 会主导 box 损失导致 epoch10 关 mosaic 时梯度爆炸，降到 0.1）
REPLOSS_SIGMA = 0.5


def _smooth_ln(x: torch.Tensor, sigma: float = REPLOSS_SIGMA) -> torch.Tensor:
    """SmoothLn(x)，x∈[0,1]。避免 -ln(1-x) 在 x→1 时爆炸。"""
    safe = x.clamp(max=1.0 - 1e-6)
    log_branch = -torch.log(1.0 - safe)
    linear_branch = (x - sigma) / (1.0 - sigma) - math.log(1.0 - sigma)
    return torch.where(x < sigma, log_branch, linear_branch)


def _inter_area(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """两组 [N,4] xyxy 的交集面积 [N]。"""
    x1 = torch.max(a[:, 0], b[:, 0])
    y1 = torch.max(a[:, 1], b[:, 1])
    x2 = torch.min(a[:, 2], b[:, 2])
    y2 = torch.min(a[:, 3], b[:, 3])
    return (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)


def _area(a: torch.Tensor) -> torch.Tensor:
    return (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])


def _pairwise_iou(pb: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """[n,4] 与 [M,4] 的逐对 IoU -> [n, M]（bbox_iou 只支持同形 element-wise）。"""
    pb = pb.unsqueeze(1)  # [n,1,4]
    gb = gb.unsqueeze(0)  # [1,M,4]
    x1 = torch.max(pb[..., 0], gb[..., 0])
    y1 = torch.max(pb[..., 1], gb[..., 1])
    x2 = torch.min(pb[..., 2], gb[..., 2])
    y2 = torch.min(pb[..., 3], gb[..., 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area_p = (pb[..., 2] - pb[..., 0]) * (pb[..., 3] - pb[..., 1])
    area_g = (gb[..., 2] - gb[..., 0]) * (gb[..., 3] - gb[..., 1])
    union = area_p + area_g - inter
    return inter / union.clamp(min=1e-7)


def repgt_loss(pred_boxes, gt_boxes, target_gt_idx, fg_mask, sigma=REPLOSS_SIGMA):
    """RepGT：每个正样本预测框对其「非指定、IoU 最大的邻近 GT」的排斥损失。

    Args:
        pred_boxes:    [B, N, 4] 预测框（像素 xyxy，anchor 单位 × stride 后）
        gt_boxes:      [B, M, 4] 全量 GT（像素 xyxy，零填充）
        target_gt_idx: [B, N] long 每个 anchor 的指定 GT 下标
        fg_mask:       [B, N] bool 前景掩码
    """
    # AMP 下前向是 FP16：面积（像素² 可到 ~40 万）会溢出、且 1-1e-6 会舍入成 1.0 导致 -log(0)=inf。
    # 这里强制 FP32 计算，避免梯度 NaN。
    pred_boxes = pred_boxes.float()
    gt_boxes = gt_boxes.float()

    B = pred_boxes.shape[0]
    total = pred_boxes.new_zeros(())
    count = 0
    for b in range(B):
        fg = fg_mask[b].nonzero().squeeze(-1)
        if fg.numel() == 0:
            continue
        pb = pred_boxes[b][fg]  # [n, 4]
        gi = target_gt_idx[b][fg]  # [n]
        gb = gt_boxes[b]  # [M, 4]
        valid = gb.sum(1) > 0
        if valid.sum() == 0:
            continue
        # 邻近 GT = 与 P 的 IoU 最大、且非其指定 GT
        iou = _pairwise_iou(pb, gb)  # [n, M]
        iou = iou.masked_fill(~valid.unsqueeze(0), -1.0)
        own = torch.arange(gb.shape[0], device=gb.device).unsqueeze(0) == gi.unsqueeze(1)
        iou = iou.masked_fill(own, -1.0)
        neighbor = gb[iou.argmax(dim=1)]  # [n, 4]
        iog = (_inter_area(pb, neighbor) / _area(neighbor).clamp(min=1e-6)).clamp(0.0, 1.0)
        total = total + _smooth_ln(iog, sigma).sum()
        count += fg.numel()
    return total / max(count, 1)


def patch_reploss() -> None:
    """把 RepGT 叠加到 v8DetectionLoss 的 box 损失上（幂等）。"""
    from ultralytics.utils.loss import v8DetectionLoss

    if getattr(v8DetectionLoss, "_reploss_patched", False):
        return
    orig = v8DetectionLoss.get_assigned_targets_and_loss

    def get_assigned_targets_and_loss(self, preds, batch):
        (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss, loss_detach = orig(
            self, preds, batch
        )
        # 重建 pred_bboxes（anchor 单位）与全量 gt_bboxes（像素）
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # [B, N, 4] anchor 单位
        batch_size = batch["img"].shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_distri.dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        _, gt_bboxes = targets.split((1, 4), 2)  # [B, M, 4] 像素

        rep = repgt_loss(pred_bboxes * stride_tensor, gt_bboxes, target_gt_idx, fg_mask)
        loss = torch.stack([loss[0] + REPLOSS_WEIGHT * self.hyp.box * rep, loss[1], loss[2]])
        loss_detach = dict(loss_detach)
        loss_detach["box_loss"] = loss[0].detach()
        return (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss, loss_detach

    v8DetectionLoss.get_assigned_targets_and_loss = get_assigned_targets_and_loss
    v8DetectionLoss._reploss_patched = True
