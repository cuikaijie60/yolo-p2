"""
方案 A 汇总：把 SPD / EMA 两行消融的多 seed 结果取「均值 ± 标准差」，
判断它们的增益是真实信号还是单次随机初始化的噪声。

读取每个 seed 对应 run 目录的 results.csv（取 mAP50-95 最大的 epoch，与 collect_results 一致），
汇总后输出 results/ablation_seeds.md，并在控制台打印判断结论。

用法（等 4 个新 seed 跑完后）：
    python scripts/aggregate_seeds.py
"""

from __future__ import annotations

import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

from collect_results import read_best_metrics  # noqa: E402

# 每个消融配置的 run 目录。seed 0 已存在；s1/s2 是方案 A 新补的两个 seed。
SEED_GROUPS = {
    "Baseline (YOLOv8s)": ["abl_base"],
    "+P2":                ["abl_p2"],
    "+P2+SPD":            ["abl_p2_spd", "abl_p2_spd_s1", "abl_p2_spd_s2"],
    "+P2+SPD+EMA":        ["abl_p2_spd_ema", "abl_p2_spd_ema_s1", "abl_p2_spd_ema_s2"],
    "+NWD (Ours)":        ["nwd_fix_200"],
}


def mean_std(vals: list[float]) -> tuple[float, float | None]:
    if len(vals) == 1:
        return vals[0], None
    return statistics.mean(vals), statistics.stdev(vals)  # 样本标准差（ddof=1）


def fmt(m: float, s: float | None) -> str:
    return f"{m:.4f}" if s is None else f"{m:.4f}±{s:.4f}"


def collect() -> dict[str, dict]:
    out = {}
    for name, dirs in SEED_GROUPS.items():
        m50, m5095 = [], []
        missing = []
        for d in dirs:
            m = read_best_metrics(RUNS / d / "results.csv")
            if m is None:
                missing.append(d)
                continue
            m50.append(m["mAP50"])
            m5095.append(m["mAP50-95"])
        if not m50:
            print(f"[warn] {name}: 没有任何可用结果（缺 {missing}）")
            continue
        if missing:
            print(f"[note] {name}: 缺少 {missing}，暂用已有 {len(m50)} 个 seed")
        out[name] = {
            "n": len(m50),
            "mAP50": mean_std(m50),
            "mAP50-95": mean_std(m5095),
        }
    return out


def verdict(rows: dict[str, dict]) -> list[str]:
    """给出相邻两行差值的粗判读（|Δ| 与上一行 std 的关系）。"""
    lines = []
    keys = list(SEED_GROUPS)
    for a, b in zip(keys, keys[1:]):
        if a not in rows or b not in rows:
            continue
        da = rows[a]["mAP50"][0]
        db, sb = rows[b]["mAP50"]
        d = db - da
        if sb is None:
            note = "（上一行单 seed，无方差）"
        elif abs(d) > 2 * sb:
            note = "→ 超出 2σ，倾向真实增益/损失"
        else:
            note = "→ 在 2σ 内，不能排除噪声"
        lines.append(f"{a} → {b}: ΔmAP50 = {d:+.4f} {note}")
    return lines


def main() -> None:
    rows = collect()
    if not rows:
        print("没有可汇总的结果，请先跑完方案 A 的 4 个训练。")
        return

    v = verdict(rows)

    print("\n=== 多 seed 汇总（mAP50 / mAP50-95） ===")
    for name, r in rows.items():
        print(f"{name:<20} n={r['n']}  mAP50={fmt(*r['mAP50'])}  mAP50-95={fmt(*r['mAP50-95'])}")
    print("\n=== 相邻增量判读 ===")
    for line in v:
        print(line)

    # 写 md
    md = ["# 消融多 seed 汇总（方案 A：SPD / EMA 两行）", ""]
    md.append("| Method | n_seed | mAP50 | mAP50-95 |")
    md.append("|---|---|---|---|")
    for name, r in rows.items():
        md.append(f"| {name} | {r['n']} | {fmt(*r['mAP50'])} | {fmt(*r['mAP50-95'])} |")
    md.append("")
    md.append("> 差值判读：")
    for line in v:
        md.append(f"> {line}")
    md.append("")
    (RESULTS / "ablation_seeds.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n已写 {RESULTS / 'ablation_seeds.md'}")


if __name__ == "__main__":
    main()
