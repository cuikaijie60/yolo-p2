#!/usr/bin/env bash
# 给 6 个 batch=8 的 SPD/EMA run 计算 per-size AP（small/medium/large）。
# 输出：每个 run 打印 per-size AP；完整日志写到 apsmall_<name>.log。
# 用法：bash scripts/compute_ap_small_all.sh
set -u
cd "$(dirname "$0")/.."
PY="C:/Users/XPU-Administrator/.conda/envs/yolo_coin/python.exe"

for d in abl_p2_spd abl_p2_spd_s1 abl_p2_spd_s2 abl_p2_spd_ema abl_p2_spd_ema_s1 abl_p2_spd_ema_s2; do
  pt="runs/$d/weights/best.pt"
  if [ ! -f "$pt" ]; then
    echo "===== $d : 缺少 $pt,跳过 ====="
    continue
  fi
  echo "===== $(date '+%F %T') AP_small: $d ====="
  "$PY" scripts/compute_ap_small.py --weights "$pt" --data VisDrone.yaml --batch 16 > "apsmall_$d.log" 2>&1
  echo "----- $d per-size AP -----"
  grep -aA 4 "per-size AP" "apsmall_$d.log" | head -n 5
done
echo "===== 全部完成 ====="
