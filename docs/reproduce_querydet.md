# QueryDet 复现指引（外部基线）

- 论文：QueryDet: Cascaded Sparse Query for Accelerating High-Resolution Small Object Detection（CVPR 2022 Oral）
- 官方仓库：https://github.com/ChenhongyiYang/QueryDet-PyTorch （基于 Detectron2）

## 环境（强烈建议 Linux）

QueryDet 依赖 **Detectron2 + spconv 2.1 + PyTorch 1.8.1（CUDA 10.2）**，在 Windows 上几乎无法直接安装。
建议在 Linux 机器（或 WSL2 / 远程 GPU 服务器）上复现：

```bash
# 参考官方 README 的环境：
#   Detectron2 v0.4 + PyTorch 1.8.1 + CUDA 10.2
pip install spconv-cu102==2.1.25   # 官方已移除 APEX 依赖，FP16 走 PyTorch AMP
git clone https://github.com/ChenhongyiYang/QueryDet-PyTorch.git
cd QueryDet-PyTorch
python setup.py build develop
```

> 若没有 CUDA 10.2 环境，可尝试新 CUDA 对应的 spconv 版本，但需自行解决兼容问题。

## 数据准备（VisDrone）

```bash
# 把 VisDrone 放到 data/visdrone，或软链到本项目 datasets/VisDrone
mkdir -p data/visdrone
ln -s /path/to/YOLOV8_SPD_EMA/datasets/VisDrone data/visdrone
python visdrone/data_prepare.py --visdrone-root data/visdrone
```

## 训练 / 评测（官方命令）

```bash
# 训练（RetinaNet 基线 与 QueryDet 各有 configs/visdrone/ 下的配置）
python train_visdrone.py --config-file configs/visdrone/querydet.yaml
# 评测
bash eval_visdrone.sh /path/to/visdrone_infer.json
```

具体 config 名与参数以仓库 README 为准（训练脚本 `train_visdrone.py`、配置在 `configs/visdrone/`）。

## 回填

QueryDet 是 RetinaNet-R50 + CSQ，参数量/算力远大于你的轻量方法。记录其 VisDrone mAP（约 37~39 量级），
连同 Params/GFLOPs/FPS 填入本项目 `scripts/collect_results.py` 的 `TABLES["main_comparison"]` 里 QueryDet 那一行。

## 备注

QueryDet 与本项目在 Windows + 新 CUDA 环境不兼容，属于「外部环境单独复现」的基线；
论文里可注明「QueryDet 结果在其官方 Detectron2 环境复现」。
