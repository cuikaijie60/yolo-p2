"""
统一重测全部模型的 Params/GFLOPs/FPS，并更新结果文件。

背景：speed.csv 里的 FPS 是不同时间、不同 GPU 状态下单模型脚本各测各的，导致同一个
YOLOv8s 结构在 ablation.md 记成 110.5、在 main_comparison.md 记成 145.2。本脚本一次进程
跑完 12 个模型、同一协议，消除漂移。

协议（所有模型完全一致）：
  - imgsz=640（与训练/评测一致）
  - GPU batch=1，warmup=20 次后计时 iters=200 次 forward
  - FPS 取 reps=3 次计时中位数（抗偶发抖动）
  - Params/GFLOPs 由 ultralytics get_num_params / get_flops 计算

产物：
  1. results/speed.csv          —— 全量重写（覆盖，不追加）
  2. results/ablation.md        —— 原位更新 Params/GFLOPs/FPS 三列
  3. results/main_comparison.md —— 同上
  md 里的 AP_small、脚注、外部方法（TPH/QueryDet）等手工内容一律保留不动。

用法：
    python scripts/measure_all.py                       # 完整重测（约几分钟）
    python scripts/measure_all.py --no-write --reps 1 --iters 20   # 快速冒烟，不落盘
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from measure_speed import measure_model  # noqa: E402
import collect_results  # noqa: E402  复用 TABLES / RESULTS 路径，保证行定义单一来源

# (method, model_path, patch)。method 名必须与 collect_results.py 里的 speed method 名一致。
# 顺序：先无 patch（官方结构，保证 baseline 与 yolov8s 走同一解析、结构一致），后 patch。
MODELS = [
    ("yolov5n",    "yolov5nu.pt",  False),
    ("yolov5s",    "yolov5su.pt",  False),
    ("yolov8n",    "yolov8n.pt",   False),
    ("yolov8s",    "yolov8s.pt",   False),
    ("yolo11n",    "yolo11n.pt",   False),
    ("yolo11s",    "yolo11s.pt",   False),
    ("rtdetr_r18", "models/baselines/rtdetr-r18.yaml", False),
    ("baseline",   "models/ablation/base-s.yaml",       False),
    ("p2",         "models/ablation/p2.yaml",           True),
    ("p2_spd",     "models/ablation/p2-spd.yaml",       True),
    ("p2_spd_ema", "models/ablation/p2-spd-ema.yaml",   True),
    ("ours",       "models/ablation/p2.yaml",           True),
]

# 含 Params/GFLOPs/FPS 列的 md 表（generalization 无这三列，跳过）
SPEED_TABLES = ["ablation", "main_comparison"]


def write_speed_csv(rows: dict[str, dict]) -> None:
    out = collect_results.SPEED_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "params_M", "gflops", "fps"])
        w.writeheader()
        for method, _path, _patch in MODELS:
            w.writerow({"method": method, **rows[method]})
    print(f"重写 {out}")


def update_markdown(table_key: str, rows: dict[str, dict]) -> None:
    """原位更新 md 表里的 Params/GFLOPs/FPS 三列，其余单元格（AP_small、脚注等）不动。"""
    table = collect_results.TABLES[table_key]
    cols = table["columns"]
    idx = {k: cols.index(k) for k in ("Params(M)", "GFLOPs", "FPS")}

    md = collect_results.RESULTS / f"{table_key}.md"
    if not md.exists():
        print(f"[warn] 找不到 {md}，跳过")
        return

    lines = md.read_text(encoding="utf-8").splitlines()
    out, updated = [], set()
    for line in lines:
        new = line
        for disp, _run, spd, _ext, _marks in table["rows"]:
            if spd is None or spd not in rows:
                continue
            if line.startswith(f"| {disp} |"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) != len(cols):
                    print(f"[warn] {table_key}.md 行「{disp}」列数不符（{len(cells)} != {len(cols)}），跳过")
                    break
                cells[idx["Params(M)"]] = str(rows[spd]["params_M"])
                cells[idx["GFLOPs"]] = str(rows[spd]["gflops"])
                cells[idx["FPS"]] = str(rows[spd]["fps"])
                new = "| " + " | ".join(cells) + " |"
                updated.add(spd)
                break
        out.append(new)
    md.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"更新 {md}（{len(updated)} 行）")


def main() -> None:
    ap = argparse.ArgumentParser(description="统一重测全部模型 Params/GFLOPs/FPS 并更新结果文件")
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3, help="FPS 计时重复次数，取中位数")
    ap.add_argument("--no-write", action="store_true", help="只测不写 speed.csv/md（用于冒烟）")
    args = ap.parse_args()

    if args.device != "cpu" and not torch.cuda.is_available():
        print("[warn] 未检测到 CUDA，将退回 CPU 测速（FPS 无参考意义）", file=sys.stderr)

    rows: dict[str, dict] = {}
    for method, path, patch in MODELS:
        print(f"\n=== 测 {method}（{path}） ===")
        rows[method] = measure_model(path, patch, args.device, args.imgsz,
                                     args.warmup, args.iters, args.reps)
        r = rows[method]
        print(f"{method}: {r['params_M']} M, {r['gflops']} GFLOPs, {r['fps']} FPS")

    # 一致性校验：baseline（base-s.yaml）与 yolov8s（yolov8s.pt）结构应完全一致
    b, y = rows["baseline"], rows["yolov8s"]
    if abs(float(b["fps"]) - float(y["fps"])) / float(y["fps"]) > 0.05:
        print(f"\n[warn] baseline {b['fps']} 与 yolov8s {y['fps']} FPS 偏差 >5%，"
              f"二者结构应一致，请检查测速条件")

    print("\n=== 汇总 ===")
    print(f"{'method':<12}{'params_M':>10}{'gflops':>10}{'fps':>10}")
    for method, _path, _patch in MODELS:
        r = rows[method]
        print(f"{method:<12}{r['params_M']:>10}{r['gflops']:>10}{r['fps']:>10}")

    if args.no_write:
        print("\n[--no-write] 跳过写盘")
        return
    write_speed_csv(rows)
    for key in SPEED_TABLES:
        update_markdown(key, rows)


if __name__ == "__main__":
    main()
