"""
密度辅助损失：把 DAFF 的密度热图监督到对象中心的高斯核 GT 上。

通过 monkey-patch DetectionModel.loss 实现：在原检测损失之上叠加密度回归损失，
不改 site-packages 源码（与 register.py 的 patch 风格一致）。

超参
----
DAFF_DENSITY_WEIGHT: 密度损失权重（相对检测损失，检测损失 ≈ 1~5 量级）
DAFF_DENSITY_SIGMA:  高斯核 sigma（密度图坐标下，像素）
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nn.daff import DAFF

DAFF_DENSITY_WEIGHT = 20.0
DAFF_DENSITY_SIGMA = 1.5


def _gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma) + 1)
    xs = torch.arange(-r, r + 1, dtype=torch.float32)
    return torch.exp(-(xs[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma**2))


def build_density_gt(batch: dict, dens_h: int, dens_w: int, device: torch.device) -> torch.Tensor:
    """从 batch 标签构造对象中心高斯密度图 [B, 1, dens_h, dens_w]，值域 [0,1]。

    batch["bboxes"] 为 ultralytics 训练侧的 [cx, cy, w, h] 归一化坐标（0~1，letterbox 后），
    故中心在密度图上的位置 = (cx * dens_w, cy * dens_h)。中心先二值化、再小高斯卷积模糊，
    全部向量化，避免逐对象 Python 循环（VisDrone 每图 ~800 目标，逐对象循环是 CPU 瓶颈）。
    """
    B = batch["img"].shape[0]
    gt = torch.zeros(B, 1, dens_h, dens_w, device=device)
    bboxes = batch.get("bboxes")
    if bboxes is None or bboxes.numel() == 0:
        return gt
    idx = batch["batch_idx"].to(device)
    bboxes = bboxes.to(device)
    cx = (bboxes[:, 0] * dens_w).round().long().clamp(0, dens_w - 1)
    cy = (bboxes[:, 1] * dens_h).round().long().clamp(0, dens_h - 1)
    for i in range(B):
        m = idx == i
        if m.any():
            gt[i, 0, cy[m], cx[m]] = 1.0
    k = _gaussian_kernel(DAFF_DENSITY_SIGMA).unsqueeze(0).unsqueeze(0).to(gt)
    return F.conv2d(gt, k, padding=k.shape[-1] // 2).clamp_(0.0, 1.0)


def _collect_density(model) -> list[torch.Tensor]:
    """收集模型里所有 DAFF 模块本轮的密度图。"""
    return [m.last_density for m in model.modules() if isinstance(m, DAFF) and m.last_density is not None]


def _density_loss(dens_list: list[torch.Tensor], batch: dict) -> torch.Tensor:
    # 只构建最细分辨率的 GT，其余 max_pool 下采样，避免每层重复遍历目标
    finest = max(dens_list, key=lambda d: d.shape[-1] * d.shape[-2])
    _, _, h, w = finest.shape
    gt_fine = build_density_gt(batch, h, w, finest.device)
    loss = torch.zeros((), device=finest.device)
    for dens in dens_list:
        _, _, dh, dw = dens.shape
        gt = gt_fine if (dh == h and dw == w) else F.max_pool2d(gt_fine, h // dh)
        loss = loss + F.mse_loss(dens, gt)
    return loss / max(len(dens_list), 1)


def patch_density_loss() -> None:
    """把密度辅助损失挂到 DetectionModel.loss 上（幂等）。"""
    from ultralytics.nn.tasks import DetectionModel

    if getattr(DetectionModel, "_daff_patched", False):
        return
    orig_loss = DetectionModel.loss

    def loss(self, batch, preds=None):
        loss_val, loss_items = orig_loss(self, batch, preds)
        dens = _collect_density(self.model)
        if dens:
            dloss = _density_loss(dens, batch)
            loss_val = loss_val + DAFF_DENSITY_WEIGHT * dloss
            loss_items = dict(loss_items)  # 不污染原 dict
            loss_items["density_loss"] = dloss.detach()
        return loss_val, loss_items

    DetectionModel.loss = loss
    DetectionModel._daff_patched = True
