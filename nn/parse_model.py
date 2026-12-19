"""
自定义 parse_model。

为什么要自己写一份
-----------------
Ultralytics 的 parse_model 用 ``if m in {Conv, C2f, ...}`` 字面量集合
决定如何把 YAML 里的 ``[128]`` 补成 ``(c1, c2, ...)``。
自定义的 SPDConv / C2f_EMA 不在集合里，会走到 else：只传 YAML 原参数，
缺 c1，直接报错。

本文件只解析本项目 YAML 用到的模块，行为与官方 depth/width 缩放一致。
在 register.apply_yolov8_patches() 里替换 ``ultralytics.nn.tasks.parse_model``。
"""

from __future__ import annotations

import ast
import contextlib

import torch
import torch.nn as nn

from ultralytics.nn.modules import C2f, Concat, Conv, Detect, SPPF
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.ops import make_divisible

from .asff import ASFF
from .c2f_ema import C2f_EMA
from .daff import DAFF
from .dysample import DySample
from .spdconv import SPDConv

# YAML 第三列模块名 -> 类。新增模块只改这里和下面两个 frozenset。
MODULE_MAP = {
    "Conv": Conv,
    "SPDConv": SPDConv,
    "C2f": C2f,
    "C2f_EMA": C2f_EMA,
    "SPPF": SPPF,
    "Concat": Concat,
    "Detect": Detect,
    "DySample": DySample,
    "ASFF": ASFF,
    "DAFF": DAFF,
}

# 需要自动填 (c1, c2) 并把 YAML 第一个参数当 c2 的模块
_CHANNEL_MODULES = (Conv, SPDConv, C2f, C2f_EMA, SPPF)

# 需要把 repeats n 插入 args[2] 的 CSP 类模块（与官方 C2f 相同）
_REPEAT_MODULES = (C2f, C2f_EMA)


def parse_model(d, ch, verbose=True):
    """
    把 yolov8s-spd-ema-p234.yaml 解析成 nn.Sequential。

    depth_multiple / width_multiple 来自 YAML 的 scales['s']：
        s: [0.33, 0.50, 1024]
    所以本配置对应 YOLOv8s，而不是 n/m/l/x。
    """
    max_channels = float("inf")
    # Ultralytics 8.4 Detect 签名: Detect(nc, reg_max, end2end, ch)
    # legacy=True 走 YOLOv8 的 Conv 分类头，False 会走 YOLO11 的 DWConv 头
    legacy = True
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    if scales:
        scale = d.get("scale") or tuple(scales.keys())[0]
        depth, width, max_channels = scales[scale]
        if verbose:
            LOGGER.info(f"{colorstr('scale:')} {scale}  depth={depth}  width={width}")

    if act:
        Conv.default_act = eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10} {'module':<45}{'arguments':<30}")

    ch = [ch]  # ch[i] = 第 i 层输出通道；ch[-1] 为上一层
    layers, save, c2 = [], [], ch[-1]

    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        # f: 输入来自哪一层；n: 重复次数；m: 模块名；args: YAML 参数列表
        if isinstance(m, str) and m.startswith("nn."):
            m = getattr(nn, m[3:])
        else:
            m = MODULE_MAP[m] if isinstance(m, str) else m

        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

        n = n_ = max(round(n * depth), 1) if n > 1 else n  # YOLOv8s: 3->1, 6->2

        if m in _CHANNEL_MODULES:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if m in _REPEAT_MODULES:
                # C2f / C2f_EMA 签名: (c1, c2, n, shortcut, ...)
                args.insert(2, n)
                n = 1
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
            # 8.4: Detect(nc, reg_max, end2end, ch)
            # 旧写法只 append(ch) 会把通道列表塞进 reg_max，触发 int+list
            args.extend([reg_max, end2end, [ch[x] for x in f]])
            m.legacy = legacy
            c2 = ch[f[0]]
        elif m is DySample:
            # 通道不变，YAML 只给 scale；c1 自动填入
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif m is ASFF:
            # 多输入：f 为 3 个检测层索引，YAML 给 level；ch 列表 + level 传入
            ch_list = [ch[x] for x in f]
            c2 = ch_list[args[0]]
            args = [ch_list, *args]
        elif m is DAFF:
            # 同 ASFF：多输入融合，YAML 给 level
            ch_list = [ch[x] for x in f]
            c2 = ch_list[args[0]]
            args = [ch_list, *args]
        else:
            # nn.Upsample 等：通道不变
            c2 = ch[f]

        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        t = str(m)[8:-2].replace("__main__.", "")
        n_params = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            LOGGER.info(f"{i:>3}{str(f):>20}{n_:>3}{n_params:10.0f} {t:<45}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)

    return nn.Sequential(*layers), sorted(save)
