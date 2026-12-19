#!/usr/bin/env bash
# DySample / ASFF 隔离实验：在基线和 +P2 两个基线上各测两个模块。
# 5 个 run 统一 batch=8、seed=0、200 epoch、纯 CIoU。基线 abl_base_b8 已训好。
# 用法：bash scripts/run_dysample_asff.sh
set -u
cd "$(dirname "$0")/.."
PY="C:/Users/XPU-Administrator/.conda/envs/yolo_coin/python.exe"

fresh() {
  local name="$1"; local cfg="$2"
  echo "===== $(date '+%F %T') 开始 $name (batch=8, seed=0) ====="
  "$PY" train.py --cfg "$cfg" --loss ciou --name "$name" --epochs 200 --seed 0 --batch 8 > "${name}.log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') 完成 $name rc=$rc ====="
  return $rc
}

fresh abl_p2_b8          models/ablation/p2.yaml
fresh abl_dysample_b8    models/ablation/dysample.yaml
fresh abl_asff_b8        models/ablation/asff.yaml
fresh abl_p2_dysample_b8 models/ablation/p2-dysample.yaml
fresh abl_p2_asff_b8     models/ablation/p2-asff.yaml

echo "===== $(date '+%F %T') 全部完成 ====="
