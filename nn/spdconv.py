"""
SPDConv：Space-to-Depth Convolution（空间到深度卷积）

对应论文改动 1：替换 YOLOv8 Backbone 浅层 stride=2 下采样。

为什么要改
-----------
YOLOv8 默认用 stride=2 的 Conv 做下采样，等效于隔点丢像素。
低空无人机图里行人/车辆往往只有几像素到十几像素，这一丢，
小目标在进入 Neck 之前空间信息已经残缺。

做法
----
1. Space-to-Depth：把 2x2 邻域的 4 个像素拆到通道维，分辨率 /2，通道 *4。
   像素被重排，而不是被平均或丢弃。
2. 再接 stride=1 的 3x3 Conv，把 4c1 压到目标通道 c2，同时做特征提取。

相对原版 Conv(c1, c2, k=3, s=2)
- 空间：同样得到 H/2, W/2
- 信息：4 个子像素全部保留到通道里
- 代价：中间通道是 4c1，但只出现在浅层 1～2 处，参数量可控

YAML 写法（c1 由解析器自动填入）::

    - [-1, 1, SPDConv, [128]]   # 输出通道 128（再乘 width 系数）
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """Space-to-Depth + 无步长卷积，用于替代浅层 stride=2 Conv。"""

    def __init__(self, c1: int, c2: int, k: int = 3):
        """
        Args:
            c1: 输入通道（parse_model 自动从上一层读取）
            c2: 输出通道（YAML 里写的那个数，再经 width 缩放）
            k:  space-to-depth 之后的卷积核大小，默认 3
        """
        super().__init__()
        # Space-to-Depth 后通道变为 4*c1，再用 stride=1 卷积投影到 c2。
        # 这里绝不能再用 s=2，否则等于把刚保住的分辨率又降掉一次。
        self.conv = Conv(c1 * 4, c2, k=k, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]，要求 H、W 为偶数（640 输入、连续 /2 时均满足）。

        四个切片对应 2x2 窗口里的四个位置：
            (偶行偶列) (奇行偶列) (偶行奇列) (奇行奇列)
        cat 之后：[B, 4C, H/2, W/2]
        """
        x = torch.cat(
            [
                x[..., 0::2, 0::2],  # 左上
                x[..., 1::2, 0::2],  # 左下
                x[..., 0::2, 1::2],  # 右上
                x[..., 1::2, 1::2],  # 右下
            ],
            dim=1,
        )
        return self.conv(x)
