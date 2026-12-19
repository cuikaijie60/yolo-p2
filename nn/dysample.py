"""
DySample：动态上采样（Dynamic Sampling）

论文：Liu et al., "Learning to Upsample by Learning to Sample", ICCV 2023.
用于替换 YOLOv8 neck 里固定的 nn.Upsample(nearest)，学出更锐利的上采样，
利于小目标在 P2/P3 高分辨率特征上的表达。

此处实现官方默认的 'lp'（linear + PixelShuffle）变体，scale=2，groups=4。
构造签名 DySample(c1, scale=2)：c1 由 parse_model 自动填入，通道数不变。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normal_init(module: nn.Module, mean: float = 0.0, std: float = 0.02, bias: float = 0.0) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _constant_init(module: nn.Module, val: float = 0.0) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, val)


class DySample(nn.Module):
    """动态上采样，输出分辨率 = 输入 × scale，通道数不变。"""

    def __init__(self, c1: int, scale: int = 2, style: str = "lp", groups: int = 4):
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ("lp", "pl")
        assert c1 >= groups and c1 % groups == 0, f"DySample 要求 c1({c1}) 能被 groups({groups}) 整除"

        # offset 卷积：从输入特征预测采样偏移（2 通道 = x/y）
        if style == "pl":
            assert c1 >= scale**2 and c1 % scale**2 == 0
            in_c = c1 // scale**2
            out_c = 2 * groups
        else:
            in_c = c1
            out_c = 2 * groups * scale**2
        self.offset = nn.Conv2d(in_c, out_c, 1)
        _normal_init(self.offset, std=0.001)

        self.register_buffer("init_pos", self._init_pos(), persistent=False)

    def _init_pos(self) -> torch.Tensor:
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return (
            torch.stack(torch.meshgrid(h, h, indexing="ij"))
            .transpose(1, 2)
            .repeat(1, self.groups, 1)
            .reshape(1, -1, 1, 1)
        )

    def _sample(self, x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H, device=x.device) + 0.5
        coords_w = torch.arange(W, device=x.device) + 0.5
        coords = (
            torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij"))
            .transpose(1, 2)
            .unsqueeze(1)
            .unsqueeze(0)
            .type(x.dtype)
            .to(x.device)
        )
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = (
            F.pixel_shuffle(coords.view(B, -1, H, W), self.scale)
            .view(B, 2, -1, self.scale * H, self.scale * W)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        return F.grid_sample(
            x.reshape(B * self.groups, -1, H, W),
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        ).view(B, -1, self.scale * H, self.scale * W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset(x) * 0.25 + self.init_pos
        return self._sample(x, offset)
