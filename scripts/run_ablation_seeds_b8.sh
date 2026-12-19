#!/usr/bin/env bash
# 方案 A（batch=8 重跑版）：6 个 run（+P2+SPD ×3 seed、+P2+SPD+EMA ×3 seed）统一 batch=8 串行重跑，最后汇总。
# batch=8 把显存降到 ~8GB，避免 P2 头(33600 anchor)在 batch=16 下打满 16GB 导致的 CUDA 崩溃与几十倍降速。
# 每个 run 约 6~8 小时，总时长约 36~48 小时；日志写到 <name>.log（项目根目录）。
# 用法：bash scripts/run_ablation_seeds_b8.sh
set -u
cd "$(dirname "$0")/.."
PY="C:/Users/XPU-Administrator/.conda/envs/yolo_coin/python.exe"

fresh() {
  local name="$1"; local cfg="$2"; local seed="$3"
  echo "===== $(date '+%F %T') 开始 $name (seed=$seed, batch=8) ====="
  "$PY" train.py --cfg "$cfg" --loss ciou --name "$name" --epochs 200 --seed "$seed" --batch 8 > "${name}.log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') 完成 $name rc=$rc ====="
  return $rc
}

fresh abl_p2_spd        models/ablation/p2-spd.yaml     0
fresh abl_p2_spd_s1     models/ablation/p2-spd.yaml     1
fresh abl_p2_spd_s2     models/ablation/p2-spd.yaml     2
fresh abl_p2_spd_ema    models/ablation/p2-spd-ema.yaml 0
fresh abl_p2_spd_ema_s1 models/ablation/p2-spd-ema.yaml 1
fresh abl_p2_spd_ema_s2 models/ablation/p2-spd-ema.yaml 2

echo "===== $(date '+%F %T') 训练全部完成，开始汇总 ====="
"$PY" scripts/aggregate_seeds.py > aggregate_seeds.log 2>&1
echo "===== $(date '+%F %T') 汇总完成 rc=$? ====="
