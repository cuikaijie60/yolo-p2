"""
泛化实验编排：在 UAVDT / AI-TOD 上跑「你的方法 vs 基线」。

每个数据集上跑：
    1) 你的方法（YOLOv8s-SPD-EMA-P234 + NWD）—— 走 train.py（需 register patch）
    2) 基线 YOLOv8s —— 走 run_baseline.py
    3) 基线 YOLOv8n（可选，体现「轻量」参照）

用法（数据已下载并转好格式后）：
    python scripts/run_generalization.py                       # 默认 UAVDT + AI-TOD
    python scripts/run_generalization.py --datasets UAVDT.yaml --epochs 1   # 冒烟
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OURS_CFG = "models/yolov8s-spd-ema-p234.yaml"


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def dataset_tag(data_yaml: str) -> str:
    """UAVDT.yaml -> uavdt，AI-TOD.yaml -> ai_tod"""
    return Path(data_yaml).stem.replace("-", "_").lower()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run generalization experiments on UAVDT / AI-TOD")
    p.add_argument("--datasets", type=str, default="UAVDT.yaml,AI-TOD.yaml",
                   help="逗号分隔的数据集 yaml")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--include-yolov8n", action="store_true",
                   help="额外跑 YOLOv8n 作「更轻量」参照")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    for data in datasets:
        tag = dataset_tag(data)

        # 1) 你的方法（完整：SPD + EMA + P2 + NWD）
        run([sys.executable, "train.py",
             "--cfg", OURS_CFG,
             "--data", data,
             "--name", f"{tag}_ours",
             "--loss", "nwd",
             "--epochs", str(args.epochs),
             "--imgsz", str(args.imgsz),
             "--batch", str(args.batch),
             "--device", args.device,
             "--workers", str(args.workers)])

        # 2) 基线 YOLOv8s（同尺度公平对照）
        run([sys.executable, "scripts/run_baseline.py",
             "--model", "yolov8", "--scale", "s",
             "--data", data,
             "--name", f"{tag}_yolov8s",
             "--epochs", str(args.epochs),
             "--imgsz", str(args.imgsz),
             "--batch", str(args.batch),
             "--device", args.device,
             "--workers", str(args.workers)])

        # 3) 可选 YOLOv8n
        if args.include_yolov8n:
            run([sys.executable, "scripts/run_baseline.py",
                 "--model", "yolov8", "--scale", "n",
                 "--data", data,
                 "--name", f"{tag}_yolov8n",
                 "--epochs", str(args.epochs),
                 "--imgsz", str(args.imgsz),
                 "--batch", str(args.batch),
                 "--device", args.device,
                 "--workers", str(args.workers)])


if __name__ == "__main__":
    main()
