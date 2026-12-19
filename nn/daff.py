"""
DAFF：Density-Aware adaptive multi-scale Feature Fusion（密度感知自适应多尺度特征融合）

设计动机
--------
ASFF 让每个像素学一个与尺度无关的标量权重，学不出「密集小目标区应偏重高分辨率」
这种与目标密度强相关的门控，所以在 P2 上实测无增益（-0.0037）。DAFF 在 ASFF 之上
引入一个显式密度估计分支：
  - density 分支从本层特征预测一个 [0,1] 密度热图（对象中心高斯核 GT 监督，见 loss/density.py）；
  - 每个尺度的融合门控 gate 以 [压缩特征, 密度图] 为输入，因此能学到
    「密集区 → 高分辨率特征权重更高、稀疏区 → 低分辨率语义权重更高」。

构造签名 DAFF(ch, level)：ch 为三个输入层通道列表，level 为输出层级
（P2 头体系下 0=P2,1=P3,2=P4；基线体系下 0=P3,1=P4,2=P5）。
与 ASFF 的集成方式一致：neck 之后、Detect 之前插入 3 个 DAFF。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DAFF(nn.Module):
    def __init__(self, ch: list[int], level: int = 0):
        super().__init__()
        self.level = level
        self.ch = list(ch)
        inter = self.ch[level]

        # 每个输入层压缩到目标层的通道数
        self.compress = nn.ModuleList(
            [nn.Conv2d(c, inter, 1) if c != inter else nn.Identity() for c in self.ch]
        )

        # 密度估计分支：本层特征 -> 1 通道密度热图（瓶颈 mid=64，控制参数量）
        mid = 64
        self.density = nn.Sequential(
            nn.Conv2d(inter, mid, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(mid, 1, 1),
        )

        # 密度感知门控：每个尺度一个，输入 [压缩特征, 密度图]
        self.gate = nn.ModuleList(
            [nn.Conv2d(inter + 1, 1, 3, padding=1) for _ in self.ch]
        )
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=1)

        # 训练时缓存密度图，供 density loss 读取（见 loss/density.py）
        self.last_density: torch.Tensor | None = None

    def _resize(self, x: torch.Tensor, src: int, dst: int) -> torch.Tensor:
        if src == dst:
            return x
        if src < dst:
            return F.avg_pool2d(x, 2 ** (dst - src))
        return F.interpolate(x, scale_factor=2 ** (src - dst), mode="nearest")

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        # feats 顺序 = [最高分辨率, ..., 最低分辨率]，index 与 self.level 对应
        resized = [self.compress[i](self._resize(f, i, self.level)) for i, f in enumerate(feats)]

        dens = self.sigmoid(self.density(resized[self.level]))  # [B, 1, H, W]
        self.last_density = dens

        gates = [self.sigmoid(self.gate[i](torch.cat([r, dens], dim=1))) for i, r in enumerate(resized)]
        gates = self.softmax(torch.cat(gates, dim=1))  # [B, 3, H, W]

        return sum(gates[:, i : i + 1] * resized[i] for i in range(len(resized)))
