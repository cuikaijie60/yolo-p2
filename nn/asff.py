"""
ASFF：自适应空间特征融合（Adaptively Spatial Feature Fusion）

论文：Liu et al., "Learning Spatial Fusion for Single-Shot Object Detection".
对 P3/P4/P5 三个检测特征按可学习权重自适应融合，让每个像素自动选择最合适的尺度，
利于小目标更好地利用高分辨率特征。

集成方式：neck 之后、Detect 之前插入 3 个 ASFF（level 0/1/2 分别输出 P3/P4/P5 尺度）。
构造签名 ASFF(ch, level)：ch 为三个输入层的通道列表，level 为输出层级（0=P3,1=P4,2=P5）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASFF(nn.Module):
    """对 3 个输入特征做自适应融合，输出单个指定尺度的特征。"""

    def __init__(self, ch: list[int], level: int = 0):
        super().__init__()
        self.level = level
        self.ch = list(ch)
        inter = self.ch[level]

        # 每个输入层压缩到目标层的通道数
        self.compress = nn.ModuleList(
            [nn.Conv2d(c, inter, 1) if c != inter else nn.Identity() for c in self.ch]
        )
        # 每个输入层预测一个空间权重（1 通道）
        self.weight_conv = nn.ModuleList([nn.Conv2d(inter, 1, 3, padding=1) for _ in self.ch])
        self.softmax = nn.Softmax(dim=1)

    def _resize(self, x: torch.Tensor, src: int, dst: int) -> torch.Tensor:
        if src == dst:
            return x
        if src < dst:  # 源分辨率更高 -> 降采样
            scale = 2 ** (dst - src)
            return F.avg_pool2d(x, scale)
        # 源分辨率更低 -> 上采样
        scale = 2 ** (src - dst)
        return F.interpolate(x, scale_factor=scale, mode="nearest")

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        # feats 顺序 = [P3(最高分辨率), P4, P5(最低分辨率)]，index 与 self.level 对应
        resized = [
            self.compress[i](self._resize(f, i, self.level)) for i, f in enumerate(feats)
        ]
        weights = torch.cat([self.weight_conv[i](f) for i, f in enumerate(resized)], dim=1)
        weights = self.softmax(weights)  # [B, 3, H, W]
        return sum(weights[:, i : i + 1] * resized[i] for i in range(3))
