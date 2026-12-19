# TPH-YOLOv5 复现指引（外部基线）

- 论文：TPH-YOLOv5: Improved YOLOv5 Based on Transformer Prediction Head for Object Detection on Drone-Captured Scenarios（ICCV 2021 VisDrone Workshop）
- 官方仓库：https://github.com/cv516Buaa/tph-yolov5 （基于 ultralytics YOLOv5）

## 环境（建议单独 conda 环境）

TPH-YOLOv5 基于老版 YOLOv5，与本项目（ultralytics 8.4）环境**不要混用**，建议：

```bash
conda create -n tph python=3.8
conda activate tph
git clone https://github.com/cv516Buaa/tph-yolov5.git
cd tph-yolov5
pip install -r requirements.txt   # 老版 torch（1.x），与 RTX 50 系 GPU 可能需手动装支持新版 CUDA 的 torch
```

> 注意：RTX 5060 Ti（Blackwell 架构）对老 torch（<2.x）兼容差，若装不上，可考虑在支持的机器 / 老 GPU 上复现，或升 torch 后按报错微调 YOLOv5 代码。

## 数据准备

TPH 仓库自带 `data/VisDrone.yaml`（其划分与 VisDrone 官方一致，10 类）。
直接把本项目已转好的 VisDrone 数据指向它，或按其要求把数据放到 `tph-yolov5/VisDrone/`。
确保 `data/VisDrone.yaml` 的 `train/val` 路径指向本项目 `datasets/VisDrone/images/{train,val}`。

## 训练（官方命令）

```bash
python train.py --img 1536 --adam --batch 4 --epochs 80 \
    --data ./data/VisDrone.yaml \
    --weights yolov5l.pt \
    --hy data/hyps/hyp.VisDrone.yaml \
    --cfg models/yolov5l-xs-tph.yaml \
    --name v5l-xs-tph
```

- 输入 1536（TPH 原设定，为小目标用大分辨率），与本项目 640 不同——**在论文表格脚注注明**。
- 主干 yolov5l，参数量/计算量远大于你的 YOLOv8s 方法，对比时突出你的「轻量」优势。

## 评测

训练完成后用 `val.py` 或 `detect.py` 得到 mAP50 / mAP50-95，记录 Params/GFLOPs/FPS（可用本项目 `measure_speed.py` 的思路在 TPH 环境里测，或按其 README）。

## 回填

把最终 mAP / Params / GFLOPs / FPS 填入本项目 `scripts/collect_results.py` 的 `TABLES["main_comparison"]` 里 TPH-YOLOv5 那一行（当前为外部占位）。
