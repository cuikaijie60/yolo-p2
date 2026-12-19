"""
计算 AP_small / AP_medium / AP_large（COCO 面积分档，640 输入空间）。

ultralytics 默认只输出整体 mAP50/mAP50-95，不含 per-size。这里基于 DetectionValidator
采集 GT 面积 + 预测匹配关系，按面积分档后用 ap_per_class 重算。

用法：
    python scripts/compute_ap_small.py --weights runs/nwd_fix_200/weights/best.pt --data VisDrone.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from register import apply_yolov8_patches  # noqa: E402
apply_yolov8_patches()

from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.models.rtdetr.val import RTDETRValidator  # noqa: E402
from ultralytics.utils import ops  # noqa: E402
from ultralytics.utils.metrics import ap_per_class, box_iou  # noqa: E402

# COCO 面积阈值（px²，640 输入空间）：small < 32²，medium < 96²，其余 large。
# 其它 imgsz 时在 main() 里按 (imgsz/640)² 缩放，保证物理尺寸分档一致。
SMALL = 32 ** 2
MEDIUM = 96 ** 2


class _SizeAwareMixin:
    """在标准 val 之上，额外记录每个预测匹配到的 GT 面积，用于 per-size AP。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tp_, self.cf_, self.pc_, self.ma_ = [], [], [], []
        self.gt_cls_, self.gt_area_ = [], []

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            self.seen += 1
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)

            gt_cls = pbatch["cls"].cpu().numpy()
            gb = pbatch["bboxes"]
            gt_area = ((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])).cpu().numpy()
            self.gt_cls_.append(gt_cls)
            self.gt_area_.append(gt_area)

            pc = predn["cls"].cpu().numpy()
            cf = predn["conf"].cpu().numpy()
            tp = self._process_batch(predn, pbatch)["tp"]

            # 维持标准 DetMetrics 的统计（整体 mAP 仍能正常计算）
            self.metrics.update_stats(
                {
                    "tp": tp,
                    "target_cls": gt_cls,
                    "target_img": np.unique(gt_cls),
                    "conf": cf,
                    "pred_cls": pc,
                    "im_name": Path(pbatch["im_file"]).name,
                }
            )

            # 每个预测匹配到的 GT 面积（同类别、IoU>=0.5 取最高 IoU），未匹配记 -1
            ma = np.full(len(pc), -1.0)
            if len(gt_cls) and len(pc):
                iou = box_iou(predn["bboxes"], gb).cpu().numpy()  # N x M
                iou = iou * (pc[:, None] == gt_cls[None, :])
                bi = iou.argmax(axis=1)
                bv = iou[np.arange(len(pc)), bi]
                ok = bv >= 0.5
                ma[ok] = gt_area[bi[ok]]

            self.tp_.append(tp)
            self.cf_.append(cf)
            self.pc_.append(pc)
            self.ma_.append(ma)

    def size_aps(self) -> dict:
        tp = np.concatenate(self.tp_) if self.tp_ else np.zeros((0, 10), dtype=bool)
        cf = np.concatenate(self.cf_) if self.cf_ else np.zeros(0)
        pc = np.concatenate(self.pc_).astype(int) if self.pc_ else np.zeros(0, dtype=int)
        ma = np.concatenate(self.ma_) if self.ma_ else np.zeros(0)
        gc = np.concatenate(self.gt_cls_).astype(int) if self.gt_cls_ else np.zeros(0, dtype=int)
        ga = np.concatenate(self.gt_area_) if self.gt_area_ else np.zeros(0)

        out = {}
        for name, lo, hi in [("small", 0, SMALL), ("medium", SMALL, MEDIUM), ("large", MEDIUM, np.inf)]:
            tcls = gc[(ga >= lo) & (ga < hi)]
            m = (ma >= lo) & (ma < hi)
            if len(tcls) == 0 or m.sum() == 0:
                out[name] = None
                continue
            ap = ap_per_class(tp[m], cf[m], pc[m], tcls)[5]  # (nc, 10)
            out[name] = {"AP50": float(ap[:, 0].mean()), "AP": float(ap.mean())}
        return out

    def finalize_metrics(self):
        super().finalize_metrics()
        res = self.size_aps()
        print("\n=== per-size AP（640 输入空间，COCO 分档）===")
        for name in ["small", "medium", "large"]:
            r = res[name]
            if r:
                print(f"  {name:6s}  AP50={r['AP50']:.4f}  AP@[.5:.95]={r['AP']:.4f}")
            else:
                print(f"  {name:6s}  (无样本)")


class SizeAwareValidator(_SizeAwareMixin, DetectionValidator):
    """YOLO 检测模型的 per-size AP 验证器。"""


class SizeAwareRTDETRValidator(_SizeAwareMixin, RTDETRValidator):
    """RT-DETR 的 per-size AP 验证器（继承 RT-DETR 专属的 build_dataset / postprocess）。"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="VisDrone.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    a = p.parse_args()

    # 面积阈值随输入分辨率缩放：COCO 的 small<32² / medium<96² 定义在 640 输入空间，
    # 960 等其它分辨率下需 ×(imgsz/640)²，否则小目标会被错划成中目标。
    global SMALL, MEDIUM
    _scale = (a.imgsz / 640.0) ** 2
    SMALL = 32 ** 2 * _scale
    MEDIUM = 96 ** 2 * _scale

    if "rtdetr" in str(a.weights).lower():
        from ultralytics import RTDETR
        model = RTDETR(a.weights)
        validator = SizeAwareRTDETRValidator
    else:
        model = YOLO(a.weights)
        validator = SizeAwareValidator
    model.val(validator=validator, data=a.data, imgsz=a.imgsz, batch=a.batch, device=a.device)


if __name__ == "__main__":
    main()
