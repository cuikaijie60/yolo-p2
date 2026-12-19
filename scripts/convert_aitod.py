"""
AI-TOD 官方标注（COCO-style JSON，HBB 水平框）→ YOLO 格式转换。

预期输入：官方 AI-TOD 的 annotations JSON（trainval/test 的 COCO 格式）+ 图片目录。
    若你下载的是第三方现成 YOLO 版，可跳过本脚本（直接改 AI-TOD.yaml 的 path）。

8 类映射（AI-TOD 官方）：
    airplane=0, bridge=1, storage-tank=2, ship=3,
    swimming-pool=4, vehicle=5, person=6, wind-mill=7

COCO bbox 为 [x, y, w, h]（左上角+宽高，绝对像素），转 YOLO 中心点+宽高并归一化。

用法（官方 trainval / test 分好的情况）：
    python scripts/convert_aitod.py --train-json AI-TOD/annotations/trainval.json \
        --val-json AI-TOD/annotations/test.json --img-dir AI-TOD/images --out datasets/AI-TOD
（只有一个 json 时用 --json + --ratio 自动划分）
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

AI_TOD_CLASSES = {
    "airplane": 0,
    "bridge": 1,
    "storage-tank": 2,
    "ship": 3,
    "swimming-pool": 4,
    "vehicle": 5,
    "person": 6,
    "wind-mill": 7,
}


def load_coco(json_path: Path) -> tuple[dict, dict, dict]:
    """返回 (img_id -> {file_name,width,height}, category_id -> cls, img_id -> [annots])。"""
    data = json.loads(json_path.read_text(encoding="utf-8"))

    cat2cls = {}
    for c in data["categories"]:
        name = c["name"].strip().lower().replace("_", "-")
        if name not in AI_TOD_CLASSES:
            print(f"[warn] 未知类别 {c['name']}（id={c['id']}），将跳过")
            continue
        cat2cls[c["id"]] = AI_TOD_CLASSES[name]

    images = {im["id"]: im for im in data["images"]}
    anns = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in cat2cls:
            anns[a["image_id"]].append(a)

    return images, cat2cls, anns


def convert_one(json_path: Path, img_dir: Path, out_images: Path, out_labels: Path,
                used_names: set[str]) -> None:
    images, cat2cls, anns = load_coco(json_path)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    missing = 0
    for img_id, im in images.items():
        fname = Path(im["file_name"]).name
        w, h = int(im["width"]), int(im["height"])

        src = img_dir / fname
        if not src.exists():
            # 兜底：在 img_dir 下递归找同名
            hits = list(img_dir.rglob(fname))
            src = hits[0] if hits else None
        if src is None or not src.exists():
            missing += 1
            continue

        lines = []
        for a in anns.get(img_id, []):
            x, y, bw, bh = a["bbox"]
            cx = (x + bw / 2.0) / w
            cy = (y + bh / 2.0) / h
            nw, nh = bw / w, bh / h
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
            lines.append(f"{cat2cls[a['category_id']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        shutil.copy2(src, out_images / fname)
        (out_labels / (Path(fname).stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""))
        used_names.add(fname)

    if missing:
        print(f"[warn] {json_path.name}: {missing} 张图在 {img_dir} 下未找到")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert AI-TOD COCO JSON to YOLO format")
    ap.add_argument("--train-json", type=str, default=None)
    ap.add_argument("--val-json", type=str, default=None)
    ap.add_argument("--json", type=str, default=None, help="单个 JSON 时用，配合 --ratio")
    ap.add_argument("--img-dir", required=True, help="图片目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--ratio", type=float, default=0.8, help="单 JSON 时训练占比")
    args = ap.parse_args()

    img_dir = Path(args.img_dir)
    out = Path(args.out)
    used: set[str] = set()

    if args.train_json and args.val_json:
        convert_one(Path(args.train_json), img_dir, out / "images" / "train", out / "labels" / "train", used)
        convert_one(Path(args.val_json), img_dir, out / "images" / "val", out / "labels" / "val", used)
    elif args.json:
        # 单 JSON：按图片顺序比例切分（AI-TOD 图片 800x800，类别均衡，随机切可接受）
        images, cat2cls, anns = load_coco(Path(args.json))
        ids = sorted(images)
        n_train = max(1, int(len(ids) * args.ratio))
        # 拆成两个临时子集再走 convert_one 逻辑
        _convert_split(images, cat2cls, anns, ids[:n_train], img_dir, out / "images" / "train", out / "labels" / "train", used, "train")
        _convert_split(images, cat2cls, anns, ids[n_train:], img_dir, out / "images" / "val", out / "labels" / "val", used, "val")
    else:
        raise SystemExit("请提供 --train-json/--val-json，或 --json")

    print(f"转换完成，共 {len(used)} 张图。输出：{out}/images/{{train,val}} 与 {out}/labels/{{train,val}}")
    print("下一步：把 AI-TOD.yaml 里的 path 改成", out)


def _convert_split(images, cat2cls, anns, ids, img_dir, out_images, out_labels, used, split):
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    missing = 0
    for img_id in ids:
        im = images[img_id]
        fname = Path(im["file_name"]).name
        w, h = int(im["width"]), int(im["height"])
        src = img_dir / fname
        if not src.exists():
            hits = list(img_dir.rglob(fname))
            src = hits[0] if hits else None
        if src is None or not src.exists():
            missing += 1
            continue
        lines = []
        for a in anns.get(img_id, []):
            x, y, bw, bh = a["bbox"]
            cx = (x + bw / 2.0) / w
            cy = (y + bh / 2.0) / h
            nw, nh = bw / w, bh / h
            lines.append(f"{cat2cls[a['category_id']]} {min(max(cx,0),1):.6f} {min(max(cy,0),1):.6f} {min(max(nw,0),1):.6f} {min(max(nh,0),1):.6f}")
        shutil.copy2(src, out_images / fname)
        (out_labels / (Path(fname).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        used.add(fname)
    if missing:
        print(f"[warn] {split}: {missing} 张图未找到")


if __name__ == "__main__":
    main()
