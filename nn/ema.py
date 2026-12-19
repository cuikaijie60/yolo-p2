"""
EMA：Efficient Multi-scale Attention
论文：Ouyang et al., "Efficient Multi-Scale Attention Module with Cross-Spatial Learning"

对应论文改动 3 的注意力核：只放在 Neck 的 C2f_EMA 里，不插 Backbone。

为什么不用 CBAM/SE
-----------------
SE 只有通道，CBAM 是通道+空间串行，EI 审稿已经看腻。
EMA 的差异点：
- 把通道分成 G 组，组内做跨空间学习，参数比 CBAM 更轻；
- 同时建模 1x1（沿高/宽的条带池化）和 3x3 局部卷积两条路径；
- 两条路径的空间描述互相加权，再 sigmoid 回乘特征。

计算量
-----
组数 factor 默认 8。YOLOv8s Neck 通道经 width=0.5 后为 64/128/256，均可被 8 整除。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EMA(nn.Module):
    """高效多尺度注意力，输入输出通道数、分辨率不变。"""

    def __init__(self, channels: int, factor: int = 8):
        """
        Args:
            channels: 输入特征通道 C
            factor:   分组数 G，要求 C % G == 0
        """
        super().__init__()
        self.groups = factor
        assert channels % self.groups == 0, (
            f"EMA 要求通道可被 factor={factor} 整除，当前 channels={channels}"
        )
        group_c = channels // self.groups

        self.softmax = nn.Softmax(dim=-1)
        # 全局平均池化，得到每个组的通道描述 [B*G, C/G, 1, 1]
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        # 沿宽方向压成条带：保留高度，用于建模垂直结构（无人机图里的杆状/行人）
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        # 沿高方向压成条带：保留宽度
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(group_c, group_c)
        self.conv1x1 = nn.Conv2d(group_c, group_c, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(group_c, group_c, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W] -> 同形状
        """
        b, c, h, w = x.size()
        # 分组：[B*G, C/G, H, W]
        group_x = x.reshape(b * self.groups, -1, h, w)

        # ----- 路径 1：条带池化 + 1x1，编码跨空间的长程依赖 -----
        x_h = self.pool_h(group_x)  # [B*G, C/G, H, 1]
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)  # [B*G, C/G, W, 1]
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))  # 沿“长度”维拼接后投影
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        # 高、宽注意力图回乘，GroupNorm 稳定分组尺度
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())

        # ----- 路径 2：3x3 局部卷积，编码邻域纹理（车辆轮廓、屋顶等）-----
        x2 = self.conv3x3(group_x)

        # ----- 交叉空间加权：用路径1的全局描述去调路径2的空间图，反之亦然 -----
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(
            b * self.groups, 1, h, w
        )

        return (group_x * weights.sigmoid()).reshape(b, c, h, w)
