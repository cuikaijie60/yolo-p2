"""DAFF 冒烟测试：构建模型、前向、检查密度分支与参数量。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from register import apply_yolov8_patches

apply_yolov8_patches()  # 注册 DAFF + patch parse_model / density loss

from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.torch_utils import get_num_params  # noqa: E402

from nn.daff import DAFF  # noqa: E402


def check(cfg: str, tag: str) -> None:
    m = YOLO(cfg)
    model = m.model
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        out = model(x)  # predict 路径
    n_p = get_num_params(model)
    daffs = [mod for mod in model.model.modules() if isinstance(mod, DAFF)]
    dens = [tuple(mod.last_density.shape) if mod.last_density is not None else None for mod in daffs]
    print(f"\n[{tag}] {cfg}")
    print(f"  Params: {n_p / 1e6:.3f} M")
    print(f"  DAFF 数量: {len(daffs)}, 密度图 shape: {dens}")
    if isinstance(out, dict):
        shapes = {k: tuple(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)}
    else:
        shapes = [tuple(t.shape) for t in out] if isinstance(out, (list, tuple)) else tuple(out.shape)
    print(f"  Detect 输出: {shapes}")


if __name__ == "__main__":
    check("models/ablation/daff.yaml", "基线+DAFF")
    check("models/ablation/p2-daff.yaml", "+P2+DAFF")
