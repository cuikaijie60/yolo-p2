#!/usr/bin/env bash
# 方案 A（续训版）：从 s1 的 epoch 61 续训，再串行补跑剩余 3 个 seed，最后汇总。
# 每个 run 约 3~6 小时（s1 已跑 61/200，续训约 3~5 小时）；日志写到 <name>.log（项目根目录）。
# 用法：bash scripts/resume_ablation_seeds.sh
set -u
cd "$(dirname "$0")/.."
PY="C:/Users/XPU-Administrator/.conda/envs/yolo_coin/python.exe"

resume() {
  local name="$1"; local cfg="$2"; local seed="$3"
  echo "===== $(date '+%F %T') 续训 $name (seed=$seed) ====="
  "$PY" train.py --cfg "$cfg" --loss ciou --name "$name" --epochs 200 --seed "$seed" --resume > "${name}.log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') 完成 $name rc=$rc ====="
  return $rc
}

fresh() {
  local name="$1"; local cfg="$2"; local seed="$3"
  echo "===== $(date '+%F %T') 开始 $name (seed=$seed) ====="
  "$PY" train.py --cfg "$cfg" --loss ciou --name "$name" --epochs 200 --seed "$seed" > "${name}.log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') 完成 $name rc=$rc ====="
  return $rc
}

resume abl_p2_spd_s1     models/ablation/p2-spd.yaml     1
fresh  abl_p2_spd_s2     models/ablation/p2-spd.yaml     2
fresh  abl_p2_spd_ema_s1 models/ablation/p2-spd-ema.yaml 1
fresh  abl_p2_spd_ema_s2 models/ablation/p2-spd-ema.yaml 2

echo "===== $(date '+%F %T') 训练全部完成，开始汇总 ====="
"$PY" scripts/aggregate_seeds.py > aggregate_seeds.log 2>&1
echo "===== $(date '+%F %T') 汇总完成 rc=$? ====="
