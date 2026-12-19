"""
跑 ultralytics 内的对比基线（标准模型，无需 register patch）。

基线清单（本机可直跑）：
    YOLOv5n  -> yolov5nu.pt（ultralytics 版 YOLOv5n，u 后缀）
    YOLOv5s  -> yolov5su.pt
    YOLOv8n  -> yolov8n.pt
    YOLOv8s  -> yolov8s.pt
    YOLOv11n -> yolo11n.pt
    YOLOv11s -> yolo11s.pt
    RT-DETR-R18 -> models/baselines/rtdetr-r18.yaml（随机初始化，见文档）

统一协议：VisDrone.yaml / imgsz=640 / batch=16 / epochs=200 / seed=0 / 官方预训练初始化
（RT-DETR-R18 例外，该版本无 r18 预训练权重，随机初始化）。

用法：
    python scripts/run_baseline.py --model yolov8 --scale s
    python scripts/run_baseline.py --model yolo11 --scale n --epochs 1   # 冒烟测试
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402

# 加速：TF32 张量核 + cuDNN 自动选算法。
# 对 AMP 关闭（--no-amp）时的 fp32 路径约 +9%；开启 AMP 时对卷积仍有帮助。
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# (model, scale) -> 预训练权重文件名
WEIGHT_NAME = {
    ("yolov5", "n"): "yolov5nu.pt",
    ("yolov5", "s"): "yolov5su.pt",
    ("yolov8", "n"): "yolov8n.pt",
    ("yolov8", "s"): "yolov8s.pt",
    ("yolo11", "n"): "yolo11n.pt",
    ("yolo11", "s"): "yolo11s.pt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a standard ultralytics baseline")
    p.add_argument("--model", type=str, required=True,
                   choices=["yolov5", "yolov8", "yolo11", "rtdetr-r18"])
    p.add_argument("--scale", type=str, choices=["n", "s"], default="s")
    p.add_argument("--data", type=str, default="VisDrone.yaml")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                   help="AMP 混合精度（默认开启；--no-amp 关闭，RT-DETR 出 NaN 时回退）")
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--max-det", type=int, default=300,
                   help="每图最大检测数（VisDrone 密集场景用 902 避免截断召回；须与对比方法一致）")
    p.add_argument("--name", type=str, default=None,
                   help="输出目录名（默认 {model}-{scale}；泛化实验用 {dataset}_{method} 区分）")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.model == "rtdetr-r18":
        cfg = ROOT / "models" / "baselines" / "rtdetr-r18.yaml"
        model = YOLO(str(cfg), task="detect")  # RT-DETR 需显式指定 task
        name = args.name or "rtdetr-r18"
        pretrained = False
    else:
        weight = WEIGHT_NAME[(args.model, args.scale)]
        model = YOLO(weight)  # 加载官方预训练权重，微调到目标数据集
        name = args.name or f"{args.model}-{args.scale}"
        pretrained = True

    # 默认开启 AMP：RT-DETR 在 fp32 下反向极慢（grid_sample 反向 + fp32 GEMM），
    # AMP(fp16) 约 3 倍提速。ultralytics 提示 RT-DETR 的 AMP 可能 NaN，
    # 若 loss 出现 NaN 用 --no-amp 回退（配合上方 tf32/cudnn.benchmark 兜底）。
    amp = args.amp if args.amp is not None else True

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "baselines"),
        name=name,
        exist_ok=True,
        pretrained=pretrained,
        amp=amp,
        close_mosaic=args.close_mosaic,
        max_det=args.max_det,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
