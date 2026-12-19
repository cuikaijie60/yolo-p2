"""
UAVDT 官方检测标注（MOT 风格 TXT）→ YOLO 格式转换。

注意：UAVDT 官方 DET 标注**不是** Pascal VOC XML，而是逗号分隔的 txt：
    <root>/
        UAV-benchmark-M/UAV-benchmark-M/<seq>/img000001.jpg   （图片，按序列分目录）
        UAV-benchmark-MOTD_v1.0/.../GT/<seq>_gt_whole.txt     （检测 GT）

每个 *_gt_whole.txt 每行 9 列（逗号分隔）：
    frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
    out_of_view, occlusion, object_category

字段语义（本镜像实测）：
    out_of_view: 1=在视野内, 2=部分出视野, 3=完全出视野  → 只保留 1
    occlusion:   1=无遮挡（本镜像还有 4=遮挡）→ 默认全部保留，--drop-occlusion 时丢弃 !=1
    object_category: 1=car, 2=truck, 3=bus（其余丢弃）

划分：优先用官方 M_attr 里的 train/test 序列列表（30/20 序列）；
找不到时回退为按序列 70/30 划分。

输出命名加序列前缀（<seq>_img000001.jpg），避免不同序列同名帧互相覆盖。
图片分辨率用 PIL 读每张真实宽高做归一化。

用法：
    python scripts/convert_uavdt.py --root <解压根目录> --out datasets/UAVDT
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

CLASS_MAP = {1: 0, 2: 1, 3: 2}  # car=0, truck=1, bus=2


def _img_size(path: Path, fallback: tuple[int, int]) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size  # (w, h)
    except Exception:
        return fallback


def _frame_number(img_path: Path) -> int:
    """img000123.jpg -> 123。"""
    digits = "".join(ch for ch in img_path.stem if ch.isdigit())
    return int(digits) if digits else -1


def _seq_of(filename: Path) -> str:
    """M0101_gt_whole.txt -> M0101（去掉可能混入的空格）。"""
    return filename.stem.split("_")[0].strip()


def parse_gt_line(line: str) -> tuple[int, int, int, int, int, int, int, int] | None:
    """返回 (frame, left, top, w, h, out_of_view, occlusion, category)。"""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 1:
        parts = line.split()
    if len(parts) < 8:
        return None
    try:
        vals = [int(float(p)) for p in parts[:8]]
        category = int(float(parts[8])) if len(parts) >= 9 else 1
    except ValueError:
        return None
    frame, target_id, left, top, w, h, out_of_view, occlusion = vals
    return frame, left, top, w, h, out_of_view, occlusion, category


def _find_official_split(root: Path) -> tuple[set[str], set[str]] | None:
    """从 M_attr 的 train/test 目录读官方序列划分，返回 (train_seqs, val_seqs)。"""
    train, val = set(), set()
    for attr in root.rglob("*_attr.txt"):
        seq = _seq_of(attr)
        if attr.parent.name.lower() == "train":
            train.add(seq)
        elif attr.parent.name.lower() in ("test", "val"):
            val.add(seq)
    if train and val:
        return train, val
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert UAVDT MOT-txt GT to YOLO format")
    ap.add_argument("--root", required=True, help="UAVDT 解压根目录（含 UAV-benchmark-M 与 UAV-benchmark-MOTD_v1.0）")
    ap.add_argument("--out", required=True, help="输出目录（默认 datasets/UAVDT）")
    ap.add_argument("--img-dir", default=None, help="图片根目录（含序列子目录）")
    ap.add_argument("--gt-dir", default=None, help="GT 目录（含 *_gt_whole.txt）")
    ap.add_argument("--train-ratio", type=float, default=0.7, help="无官方划分时，按序列划分的训练比例")
    ap.add_argument("--drop-occlusion", action="store_true", help="丢弃遮挡框（occlusion != 1）")
    args = ap.parse_args()

    root = Path(args.root)
    img_root = Path(args.img_dir) if args.img_dir else None
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    if img_root is None:
        cand = root / "UAV-benchmark-M"
        if cand.is_dir():
            # 处理 zip 嵌套：UAV-benchmark-M/UAV-benchmark-M/<seq>
            nested = cand / "UAV-benchmark-M"
            img_root = nested if nested.is_dir() else cand
        else:
            img_root = root
    if gt_dir is None:
        cand = root / "UAV-benchmark-MOTD_v1.0" / "GT"
        if not cand.is_dir():
            hits = [p.parent for p in root.rglob("*_gt_whole.txt")]
            cand = hits[0] if hits else cand
        gt_dir = cand

    gt_files = sorted(gt_dir.glob("*_gt_whole.txt")) if gt_dir.is_dir() else []
    if not gt_files:
        raise SystemExit(f"未在 {gt_dir} 找到任何 *_gt_whole.txt，请检查 --root/--gt-dir")

    # 序列划分：优先官方 M_attr，否则按序列 70/30
    official = _find_official_split(root)
    if official:
        train_seqs, val_seqs = official
        print(f"使用官方 M_attr 划分：train={len(train_seqs)} 序列，val={len(val_seqs)} 序列")
    else:
        seqs = sorted({_seq_of(p) for p in gt_files})
        n_train = max(1, int(len(seqs) * args.train_ratio))
        train_seqs, val_seqs = set(seqs[:n_train]), set(seqs[n_train:])
        print(f"无官方划分，按序列 70/30：train={len(train_seqs)}，val={len(val_seqs)}")

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"converted": 0, "skipped_box": 0, "missing_img": 0, "cls_dist": defaultdict(int)}
    cls_names = {0: "car", 1: "truck", 2: "bus"}

    for gf in gt_files:
        seq = _seq_of(gf)
        split = "train" if seq in train_seqs else ("val" if seq in val_seqs else None)
        if split is None:
            continue
        seq_img_dir = img_root / seq

        frame2img: dict[int, Path] = {}
        if seq_img_dir.is_dir():
            for im in seq_img_dir.iterdir():
                if im.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    frame2img[_frame_number(im)] = im
        if not frame2img:
            print(f"[warn] 序列 {seq} 在 {seq_img_dir} 下找不到图片，跳过")
            continue

        frame_boxes: dict[int, list[tuple[int, int, int, int, int]]] = defaultdict(list)
        for line in gf.read_text(encoding="utf-8").splitlines():
            parsed = parse_gt_line(line)
            if parsed is None:
                continue
            frame, left, top, w, h, out_of_view, occlusion, category = parsed
            if category not in CLASS_MAP:
                stats["skipped_box"] += 1
                continue
            if out_of_view != 1:  # 只保留在视野内的框
                stats["skipped_box"] += 1
                continue
            if args.drop_occlusion and occlusion != 1:
                stats["skipped_box"] += 1
                continue
            if w <= 0 or h <= 0:
                stats["skipped_box"] += 1
                continue
            cls = CLASS_MAP[category]
            stats["cls_dist"][cls_names[cls]] += 1
            frame_boxes[frame].append((cls, left, top, w, h))

        for frame, boxes in frame_boxes.items():
            img = frame2img.get(frame) or frame2img.get(frame + 1) or frame2img.get(frame - 1)
            if img is None:
                stats["missing_img"] += 1
                print(f"[warn] {seq} 帧 {frame} 找不到图片，跳过")
                continue

            W, H = _img_size(img, (1024, 540))
            lines = []
            for cls, left, top, w, h in boxes:
                cx = (left + w / 2.0) / W
                cy = (top + h / 2.0) / H
                nw, nh = w / W, h / H
                cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
                nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            # 序列前缀，避免不同序列同名帧互相覆盖
            out_name = f"{seq}_{img.name}"
            shutil.copy2(img, out / "images" / split / out_name)
            (out / "labels" / split / (f"{seq}_{img.stem}" + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""))
            stats["converted"] += 1

    print(f"\n转换完成：{stats['converted']} 张图，跳过退化/未知/出视野框 {stats['skipped_box']}，缺图 {stats['missing_img']}")
    print("类别分布：", dict(stats["cls_dist"]))
    print(f"输出：{out}/images/{{train,val}} 与 {out}/labels/{{train,val}}")
    print("下一步：确认 UAVDT.yaml 的 path 指向", out.resolve())


if __name__ == "__main__":
    main()
