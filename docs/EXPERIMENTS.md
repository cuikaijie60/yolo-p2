# 实验手册

论文《面向低空无人机巡检的轻量小目标检测算法》的完整实验复现指南。
方法 = YOLOv8s + 三项结构改进（P2 头去 P5 / SPDConv 浅层下采样 / Neck C2f_EMA）+ NWD 联合损失。

## 1. 环境

- ultralytics 8.4.174（源码安装，`register.py` 用 monkey-patch 注入自定义模块）
- torch 2.14.1 + cu130，GPU RTX 5060 Ti 16GB
- 数据：VisDrone（已就绪，YOLO 格式）、UAVDT / AI-TOD（需下载 + 转换，见 §2）

## 2. 数据准备

| 数据集 | 位置 | 准备方式 |
|---|---|---|
| VisDrone | `datasets/VisDrone/` | ✅ 已就绪（`VisDrone.yaml` 指向它） |
| UAVDT | `datasets/UAVDT/` | 下载 → `python scripts/convert_uavdt.py --root <解压目录> --out datasets/UAVDT` |
| AI-TOD | `datasets/AI-TOD/` | 下载 → `python scripts/convert_aitod.py --train-json ... --val-json ... --img-dir ... --out datasets/AI-TOD` |

转换后把 `UAVDT.yaml` / `AI-TOD.yaml` 里的 `path` 改成实际路径（默认已写 `datasets/...`）。

## 3. 统一训练协议

| 项 | 值 |
|---|---|
| 输入分辨率 | 640（与 NWD_C=12.8 配套） |
| batch / epochs | 16 / 200（`close_mosaic=10`） |
| 优化器 / 初始 LR | ultralytics 默认 `auto` / 0.01 |
| seed | 0（`--seed 0`） |
| 数据划分 | 各数据集自带 train/val，不重划 |

**公平性说明（论文里需注明）**：
- 标准基线（YOLOv5/8/11）用**官方预训练权重**初始化（`yolov5nu.pt` / `yolov8s.pt` / `yolo11s.pt` 等）。
- 你的方法及消融变体因结构改动（SPD/EMA/P2）无法 strict 加载官方权重，**随机初始化**。
- RT-DETR-R18 在本环境无预训练权重，同样随机初始化。
- 对比时在表格脚注说明该差异，这是改进型论文的常见做法。

## 4. 消融实验（VisDrone）

```bash
python train.py --cfg models/ablation/base-s.yaml        --loss ciou --name abl_base
python train.py --cfg models/ablation/p2.yaml            --loss ciou --name abl_p2
python train.py --cfg models/ablation/p2-spd.yaml        --loss ciou --name abl_p2_spd
python train.py --cfg models/ablation/p2-spd-ema.yaml    --loss ciou --name abl_p2_spd_ema
python train.py --cfg models/yolov8s-spd-ema-p234.yaml   --loss nwd  --name yolov8s_spd_ema_nwd
```

5 行分别对应：Baseline / +P2 / +P2+SPD / +P2+SPD+EMA / +P2+SPD+EMA+NWD（完整方法）。

## 5. 主对比（VisDrone）

```bash
# s 系列（与你的方法同尺度，公平主对比）
python scripts/run_baseline.py --model yolov5 --scale s
python scripts/run_baseline.py --model yolov8 --scale s
python scripts/run_baseline.py --model yolo11 --scale s
# n 系列（更轻量参照，可一并跑）
python scripts/run_baseline.py --model yolov5 --scale n
python scripts/run_baseline.py --model yolov8 --scale n
python scripts/run_baseline.py --model yolo11 --scale n
# RT-DETR-R18
python scripts/run_baseline.py --model rtdetr-r18
```

TPH-YOLOv5 / QueryDet 是外部代码库，见 `reproduce_tph.md` / `reproduce_querydet.md`，跑完手动填回 `collect_results.py` 的表。

## 6. 泛化对比（UAVDT + AI-TOD）

```bash
python scripts/run_generalization.py                      # 默认两个数据集
python scripts/run_generalization.py --include-yolov8n    # 额外加 YOLOv8n
```

每个数据集上跑：你的方法 + YOLOv8s（+ 可选 YOLOv8n）。

## 7. 速度 / 参数量评测（生成 results/speed.csv）

```bash
# 你的方法 + 消融变体（需 --patch）
python scripts/measure_speed.py --model models/yolov8s-spd-ema-p234.yaml --patch --name ours
python scripts/measure_speed.py --model models/ablation/base-s.yaml        --patch --name baseline
python scripts/measure_speed.py --model models/ablation/p2.yaml            --patch --name p2
python scripts/measure_speed.py --model models/ablation/p2-spd.yaml        --patch --name p2_spd
python scripts/measure_speed.py --model models/ablation/p2-spd-ema.yaml    --patch --name p2_spd_ema
# 标准基线（无需 patch）
python scripts/measure_speed.py --model yolov5nu.pt  --name yolov5n
python scripts/measure_speed.py --model yolov5su.pt  --name yolov5s
python scripts/measure_speed.py --model yolov8n.pt   --name yolov8n
python scripts/measure_speed.py --model yolov8s.pt   --name yolov8s
python scripts/measure_speed.py --model yolo11n.pt   --name yolo11n
python scripts/measure_speed.py --model yolo11s.pt   --name yolo11s
python scripts/measure_speed.py --model models/baselines/rtdetr-r18.yaml --name rtdetr_r18
```

> `--name` 需与 `collect_results.py` 里的 method 名严格一致。

## 8. 汇总出表

```bash
python scripts/collect_results.py
```

生成 `results/{ablation,main_comparison,generalization}.md`。

**AP_small 说明**：results.csv 只记录 mAP50 / mAP50-95，不含小目标 AP。AP_small 需对 best.pt 单独跑 val 获取（ultralytics val 输出的 per-size 指标），手动填入 `results/*.md` 的 AP_small 列。

## 9. 单实验冒烟测试（1 epoch，确认能跑通再全量）

```bash
python train.py --cfg models/yolov8s-spd-ema-p234.yaml --epochs 1 --name smoke_test
python scripts/run_baseline.py --model yolov8 --scale s --epochs 1 --name smoke_base
```

## 10. 训练成本估算

VisDrone 训练 200 epoch @ 640，RTX 5060 Ti：单方法约 3–6 小时。
全部实验（5 消融 + 6~7 基线 + 2 数据集 × 2~3 方法）建议分批跑，`--device 0` 串行。
