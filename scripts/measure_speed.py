"""
统一测 Params / GFLOPs / FPS，保证「轻量」对比口径一致。

- Params：get_num_params（M）
- GFLOPs：get_flops（640 输入）
- FPS：GPU batch=1，warmup 后 N 次平均，纯模型 forward（含检测头解码，不含 NMS 后处理）

单模型 CLI（结果追加写入 results/speed.csv）：
    python scripts/measure_speed.py --model models/yolov8s-spd-ema-p234.yaml --patch --name ours
    python scripts/measure_speed.py --model yolov8s.pt --name yolov8s

批量统一重测（推荐：一次跑完 12 个模型、同一协议、重写 speed.csv 并更新 md）：
    python scripts/measure_all.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def measure_fps(net: torch.nn.Module, device: str, imgsz: int, warmup: int, iters: int) -> float:
    """GPU batch=1 单次 forward 计时。device 传 "0" 或 "cuda:0" 或 "cpu"。"""
    # ultralytics 用 "0" 表示 GPU 0，torch 需要 "cuda:0"
    device = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)
    net = net.to(device).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    use_cuda = device != "cpu" and torch.cuda.is_available()
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            net(x)
        if use_cuda:
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
    return 1.0 / dt


def load_net(model_path: str, patch: bool = False) -> torch.nn.Module:
    """加载模型并返回底层 nn.Module。

    patch=True 时先 apply_yolov8_patches 再 import YOLO（本项目 SPDConv/C2f_EMA 需要）。
    注意：patch 是全局 monkey-patch、不可逆。同一进程内要先测完所有无 patch 模型再测
    patch 模型，否则官方 yaml（如 base-s.yaml）会走到自定义 parse_model。
    """
    if patch:
        from register import apply_yolov8_patches
        apply_yolov8_patches()

    if "rtdetr" in str(model_path).lower():
        from ultralytics import RTDETR
        return RTDETR(model_path).model
    from ultralytics import YOLO
    return YOLO(model_path).model


def measure_model(model_path: str, patch: bool, device: str, imgsz: int,
                  warmup: int, iters: int, reps: int = 1) -> dict:
    """测一个模型的 Params / GFLOPs / FPS。

    FPS 取 reps 次计时中位数（抗偶发抖动）；Params/GFLOPs 是确定值，只算一次。
    返回 dict：{"params_M", "gflops", "fps"}（gflops 计算失败时为字符串 "nan"）。
    """
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    net = load_net(model_path, patch)
    params_m = get_num_params(net) / 1e6
    try:
        gflops = get_flops(net, imgsz=imgsz)
    except Exception as e:  # RT-DETR 动态 decoder 可能 profile 失败
        print(f"[warn] {model_path} GFLOPs 计算失败（{e}），记为 nan")
        gflops = float("nan")

    fps_vals = [measure_fps(net, device, imgsz, warmup, iters) for _ in range(reps)]
    fps = statistics.median(fps_vals) if reps > 1 else fps_vals[0]

    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"params_M": round(params_m, 2),
            "gflops": round(gflops, 2) if gflops == gflops else "nan",
            "fps": round(fps, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure Params/GFLOPs/FPS uniformly")
    ap.add_argument("--model", required=True, help="yaml 或 .pt")
    ap.add_argument("--patch", action="store_true", help="你的方法（含 SPDConv/C2f_EMA）需要开启")
    ap.add_argument("--name", required=True, help="方法名，写入 CSV")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    row = measure_model(args.model, args.patch, args.device, args.imgsz,
                        args.warmup, args.iters, reps=1)
    row["method"] = args.name

    out_csv = ROOT / "results" / "speed.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = out_csv.exists()
    with out_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "params_M", "gflops", "fps"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"{args.name}: {row['params_M']} M, {row['gflops']} GFLOPs, {row['fps']} FPS")


if __name__ == "__main__":
    main()
