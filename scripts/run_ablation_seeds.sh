#!/usr/bin/env bash
# 方案 A：补 seed 重跑 SPD / EMA 两行消融（各 2 个 seed），串行执行。
# 每个 run 约 3~6 小时，总时长约 12~24 小时；每 run 日志写到 <name>.log（项目根目录）。
# 用法：bash scripts/run_ablation_seeds.sh
set -u
cd "$(dirname "$0")/.."
PY="C:/Users/XPU-Administrator/.conda/envs/yolo_coin/python.exe"

run() {
  local name="$1"; local cfg="$2"; local seed="$3"
  echo "===== $(date '+%F %T') 开始 $name (seed=$seed) ====="
  "$PY" train.py --cfg "$cfg" --loss ciou --name "$name" --epochs 200 --seed "$seed" > "${name}.log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') 完成 $name (seed=$seed) rc=$rc ====="
  return $rc
}

run abl_p2_spd_s1     models/ablation/p2-spd.yaml     1
run abl_p2_spd_s2     models/ablation/p2-spd.yaml     2
run abl_p2_spd_ema_s1 models/ablation/p2-spd-ema.yaml 1
run abl_p2_spd_ema_s2 models/ablation/p2-spd-ema.yaml 2

echo "===== $(date '+%F %T') 方案 A 全部完成 ====="
