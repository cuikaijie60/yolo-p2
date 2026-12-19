"""
C2f_EMA：仅用于 Neck 的 C2f + EMA

对应论文改动 3：Neck 的 4 处 C2f 换成 C2f_EMA，Backbone 仍用原版 C2f。

结构
----
原 C2f：cv1 拆两支 -> n 个 Bottleneck 堆叠 -> concat -> cv2
C2f_EMA：在 C2f 输出上接 EMA，通道和分辨率不变。

为什么只改 Neck
--------------
- Backbone 负责通用表征，乱加注意力参数涨得快、涨点不稳定；
- Neck 正在做 P2/P3/P4 跨尺度融合，此时用 EMA 压复杂地面背景更对症；
- 论文消融可单独一行：+C2f_EMA。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import C2f

from .ema import EMA


class C2f_EMA(C2f):
    """Neck 用 C2f，输出端接 EMA。构造参数与 C2f 完全一致，方便 YAML 解析。"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """
        Args 与 Ultralytics C2f 相同：
            c1, c2: 入/出通道
            n: Bottleneck 重复次数（parse_model 会按 depth 缩放后 insert）
            shortcut: Neck 默认 False，与官方 YOLOv8 head 一致
            g, e: 分组与扩展比
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        # EMA 作用在 C2f 融合之后的 c2 通道上
        self.ema = EMA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """先走原 C2f 跨阶段融合，再做多尺度注意力重标定。"""
        return self.ema(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """与 C2f.forward_split 对齐，部署/fuse 时可能走到这条路径。"""
        return self.ema(super().forward_split(x))
