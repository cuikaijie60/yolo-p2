"""
按类别频率计算分类权重，用于罕见类加权（VisDrone 的 bicycle / awning-tricycle / truck 等）。

v8DetectionLoss 已有 class_weights 钩子（getattr(model, "class_weights") 且不为 None 时
会乘到 cls 的 BCE 上）。这里只负责从训练标签统计频率、算出权重张量，训练入口把它挂到
DetectionModel.class_weights 即可，无需改 site-packages。

默认 inverse_sqrt（1/sqrt(n)）——对罕见类温和提升、常见类温和压低，避免 inverse(1/n)
对极度不平衡的类压得太狠导致过拟合罕见类。另有 inverse / effective_number 可选。
"""

from __future__ import annotations

import glob
import math
from collections import Counter
from pathlib import Path

import torch
import yaml


def compute_class_weights(data_yaml: str | Path, mode: str = "inverse_sqrt") -> tuple[torch.Tensor, list[int]]:
    """从 data.yaml 的训练标签统计类别频率，返回归一化权重 [nc]（均值=1）与各类计数。

    Args:
        data_yaml: 数据集 yaml 路径（含 path / train / names 字段）
        mode: inverse_sqrt（默认）| inverse | effective_number
    """
    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    nc = len(d["names"])
    base = Path(d["path"])
    train_rel = d["train"].replace("images", "labels")  # images/train -> labels/train
    labdir = base / train_rel

    counter: Counter = Counter()
    for f in glob.glob(str(labdir / "*.txt")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    counter[int(line.split()[0])] += 1

    counts = [counter.get(i, 0) for i in range(nc)]
    if mode == "inverse_sqrt":
        w = [1.0 / math.sqrt(max(n, 1)) for n in counts]
    elif mode == "inverse":
        w = [1.0 / max(n, 1) for n in counts]
    elif mode == "effective_number":
        # Class-Balanced Loss (Cui et al., CVPR 2019)：w = (1-β)/(1-β^n)
        beta = 0.9999
        w = [(1.0 - beta) / (1.0 - beta ** max(n, 0)) for n in counts]
    else:
        raise ValueError(f"unknown mode: {mode}")

    w = torch.tensor(w, dtype=torch.float32)
    w = w / w.mean()  # 归一化到均值=1，保持损失整体量级不变
    return w, counts
