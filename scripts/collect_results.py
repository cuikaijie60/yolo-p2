"""
从 runs/**/results.csv + results/speed.csv 汇总生成三张论文表格到 results/。

读取来源：
  - 各实验 runs/<exp>/results.csv  → mAP50 / mAP50-95（取 mAP50-95 最大的 epoch）
  - results/speed.csv（measure_speed.py 生成）→ Params / GFLOPs / FPS

表格定义在下方 TABLES 常量里，训练 name 与 speed method 名需与之对齐
（见 docs/EXPERIMENTS.md 的命令清单）。AP_small 列留空，需单独 val 获取后手动填。

用法：
    python scripts/collect_results.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SPEED_CSV = RESULTS / "speed.csv"

# 三张表的行定义：
#   (显示名, runs 下的相对路径, speed.csv 里的 method 名, 是否外部方法[手动填])
TABLES = {
    "ablation": {
        "title": "消融实验（VisDrone，YOLOv8s 基线）",
        "columns": ["Method", "P2", "SPD", "EMA", "NWD",
                    "Params(M)", "GFLOPs", "FPS", "mAP50", "mAP50-95", "AP_small"],
        "rows": [
            ("Baseline (YOLOv8s)", "abl_base", "baseline", False, ["", "", "", ""]),
            ("+P2", "abl_p2", "p2", False, ["✓", "", "", ""]),
            ("+P2+SPD", "abl_p2_spd", "p2_spd", False, ["✓", "✓", "", ""]),
            ("+P2+SPD+EMA", "abl_p2_spd_ema", "p2_spd_ema", False, ["✓", "✓", "✓", ""]),
            ("+P2+SPD+EMA+NWD (Ours)", "nwd_fix_200", "ours", False, ["✓", "✓", "✓", "✓"]),
        ],
    },
    "main_comparison": {
        "title": "主对比（VisDrone）",
        "columns": ["Method", "Params(M)", "GFLOPs", "FPS", "mAP50", "mAP50-95", "AP_small"],
        "rows": [
            ("YOLOv5n", "baselines/yolov5-n", "yolov5n", False, None),
            ("YOLOv5s", "baselines/yolov5-s", "yolov5s", False, None),
            ("YOLOv8n", "baselines/yolov8-n", "yolov8n", False, None),
            ("YOLOv8s", "baselines/yolov8-s", "yolov8s", False, None),
            ("YOLOv11n", "baselines/yolo11-n", "yolo11n", False, None),
            ("YOLOv11s", "baselines/yolo11-s", "yolo11s", False, None),
            ("RT-DETR-R18", "baselines/rtdetr-r18", "rtdetr_r18", False, None),
            ("Ours", "nwd_fix_200", "ours", False, None),
            ("TPH-YOLOv5", None, None, True, None),
            ("QueryDet", None, None, True, None),
        ],
    },
    "generalization": {
        "title": "泛化对比（UAVDT / AI-TOD）",
        "columns": ["Dataset", "Method", "mAP50", "mAP50-95"],
        "rows": [
            ("UAVDT", "Ours", "uavdt_ours", "ours", None),
            ("UAVDT", "YOLOv8s", "uavdt_yolov8s", "yolov8s", None),
            ("AI-TOD", "Ours", "ai_tod_ours", "ours", None),
            ("AI-TOD", "YOLOv8s", "ai_tod_yolov8s", "yolov8s", None),
        ],
    },
}


def read_best_metrics(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        return None

    def f(r, key):
        try:
            return float(r.get(key) or 0.0)
        except ValueError:
            return 0.0

    best = max(rows, key=lambda r: f(r, "metrics/mAP50-95(B)"))
    return {"mAP50": f(best, "metrics/mAP50(B)"), "mAP50-95": f(best, "metrics/mAP50-95(B)")}


def read_speed() -> dict[str, dict]:
    if not SPEED_CSV.exists():
        return {}
    out = {}
    for row in csv.DictReader(SPEED_CSV.open()):
        out[row["method"]] = {"params_M": row.get("params_M", ""),
                              "gflops": row.get("gflops", ""),
                              "fps": row.get("fps", "")}
    return out


def fmt(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else (v or "—")


def build_ablation(rows, speed) -> str:
    lines = ["| " + " | ".join(TABLES["ablation"]["columns"]) + " |",
             "|" + "---|" * len(TABLES["ablation"]["columns"])]
    for disp, run_rel, spd, ext, marks in rows:
        m = read_best_metrics(RUNS / run_rel / "results.csv") if run_rel else {}
        m = m or {}
        s = speed.get(spd, {})
        cells = [disp, *marks,
                 fmt(s.get("params_M")), fmt(s.get("gflops")), fmt(s.get("fps")),
                 fmt(m.get("mAP50"), 4), fmt(m.get("mAP50-95"), 4), "—"]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def build_main(rows, speed) -> str:
    lines = ["| " + " | ".join(TABLES["main_comparison"]["columns"]) + " |",
             "|" + "---|" * len(TABLES["main_comparison"]["columns"])]
    for disp, run_rel, spd, ext, _ in rows:
        if ext:
            # 外部方法：留空待手动填
            lines.append(f"| {disp} | — | — | — | — | — | — |")
            continue
        m = read_best_metrics(RUNS / run_rel / "results.csv") if run_rel else {}
        m = m or {}
        s = speed.get(spd, {})
        cells = [disp, fmt(s.get("params_M")), fmt(s.get("gflops")), fmt(s.get("fps")),
                 fmt(m.get("mAP50"), 4), fmt(m.get("mAP50-95"), 4), "—"]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def build_generalization(rows, speed) -> str:
    lines = ["| " + " | ".join(TABLES["generalization"]["columns"]) + " |",
             "|" + "---|" * len(TABLES["generalization"]["columns"])]
    for dataset, disp, run_rel, spd, _ in rows:
        m = read_best_metrics(RUNS / run_rel / "results.csv") if run_rel else {}
        m = m or {}
        cells = [dataset, disp, fmt(m.get("mAP50"), 4), fmt(m.get("mAP50-95"), 4)]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    speed = read_speed()

    builders = {
        "ablation": (build_ablation, TABLES["ablation"]),
        "main_comparison": (build_main, TABLES["main_comparison"]),
        "generalization": (build_generalization, TABLES["generalization"]),
    }

    for key, (builder, table) in builders.items():
        md = f"# {table['title']}\n\n{builder(table['rows'], speed)}\n\n"
        (RESULTS / f"{key}.md").write_text(md, encoding="utf-8")
        print(f"生成 {RESULTS / (key + '.md')}")

    if not speed:
        print("\n提示：results/speed.csv 为空。请先跑 scripts/measure_speed.py 补 Params/GFLOPs/FPS。")
    print("\n注意：AP_small 列当前为空，需单独对 best.pt 跑 val 获取小目标 AP 后手动填入。")


if __name__ == "__main__":
    main()
