#!/usr/bin/env bash
# 隔离实验：SPD / EMA 单独挂到标准基线（无 P2），验证各自对小目标的作用。
# 3 个 run 统一 batch=8、seed=0、200 epoch、纯 CIoU。最后对 3 个 run 算 AP_small。
# 用法：bash scripts/run_iso_modules.sh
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

fresh abl_base_b8 models/ablation/base-s.yaml
fresh abl_spd_b8  models/ablation/spd.yaml
fresh abl_ema_b8  models/ablation/ema.yaml

echo "===== $(date '+%F %T') 训练完成，开始算 AP_small ====="
for d in abl_base_b8 abl_spd_b8 abl_ema_b8; do
  echo "----- $d per-size AP -----"
  "$PY" scripts/compute_ap_small.py --weights "runs/$d/weights/best.pt" --data VisDrone.yaml --batch 16 2>&1 | grep -aA 4 "per-size AP" | head -n 5
done
echo "===== 全部完成 ====="
