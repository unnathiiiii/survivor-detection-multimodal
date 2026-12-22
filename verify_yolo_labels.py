"""
verify_yolo_labels.py

Draws YOLO-format bounding boxes back onto sample thermal images to visually
verify that clean_thermal.py's letterbox/resize/coordinate math is correct.

Usage:
    python verify_yolo_labels.py --split train --n 12
    python verify_yolo_labels.py --split val --n 8 --seed 42

    # Highlight boxes that would/wouldn't pass a given MIN_BOX_HEIGHT_PX,
    # so you can visually judge whether a threshold makes sense:
    python verify_yolo_labels.py --split train --n 20 --min-box-height-px 80

Expects the processed dataset structure:
    data/processed/thermal/
        images/{train,val,test}/*.jpg (or .png)
        labels/{train,val,test}/*.txt   (YOLO format: class cx cy w h, normalized 0-1)
        data.yaml

Output:
    Writes annotated images to data/processed/thermal/verify_out/{split}/
    so you can flip through them and confirm boxes sit correctly on people.

Dependencies:
    pip install pillow pyyaml --break-system-packages
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed" / "thermal"


def load_class_names(data_yaml_path: Path):
    if not data_yaml_path.exists():
        return {0: "person"}
    with open(data_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names")
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {0: "person"}


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    """Convert normalized YOLO (cx, cy, w, h) -> pixel (x1, y1, x2, y2)."""
    box_w = w * img_w
    box_h = h * img_h
    x1 = (cx * img_w) - box_w / 2
    y1 = (cy * img_h) - box_h / 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    return x1, y1, x2, y2


def find_images(images_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)


def main():
    parser = argparse.ArgumentParser(description="Visually verify YOLO labels for thermal dataset.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--n", type=int, default=12, help="Number of sample images to check")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--min-box-height-px", type=float, default=None,
        help="If set, colors boxes orange if they would fall BELOW this height "
             "(in resized/output image pixels) so you can eyeball whether a given "
             "MIN_BOX_HEIGHT_PX threshold makes sense.",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    images_dir = PROCESSED / "images" / args.split
    labels_dir = PROCESSED / "labels" / args.split
    out_dir = PROCESSED / "verify_out" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.exists():
        raise SystemExit(f"Images dir not found: {images_dir}")
    if not labels_dir.exists():
        raise SystemExit(f"Labels dir not found: {labels_dir}")

    class_names = load_class_names(PROCESSED / "data.yaml")

    all_images = find_images(images_dir)
    if not all_images:
        raise SystemExit(f"No images found in {images_dir}")

    sample = random.sample(all_images, min(args.n, len(all_images)))

    missing_labels = 0
    empty_labels = 0
    total_boxes = 0
    below_threshold = 0

    for img_path in sample:
        label_path = labels_dir / (img_path.stem + ".txt")
        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size
        draw = ImageDraw.Draw(img)

        if not label_path.exists():
            missing_labels += 1
            draw.text((10, 10), "NO LABEL FILE FOUND", fill=(255, 0, 0))
            img.save(out_dir / img_path.name)
            continue

        lines = [l.strip() for l in label_path.read_text().splitlines() if l.strip()]
        if not lines:
            empty_labels += 1

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, w, h = parts
            cls_id = int(cls_id)
            cx, cy, w, h = map(float, (cx, cy, w, h))

            x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, img_w, img_h)
            box_h_px = h * img_h
            total_boxes += 1

            color = (0, 255, 0)
            if args.min_box_height_px is not None and box_h_px < args.min_box_height_px:
                color = (255, 165, 0)  # orange = would be filtered out at this threshold
                below_threshold += 1

            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            label_txt = f"{class_names.get(cls_id, cls_id)} h={box_h_px:.0f}px"
            draw.text((x1, max(0, y1 - 12)), label_txt, fill=color)

        img.save(out_dir / img_path.name)

    print(f"Checked {len(sample)} images from '{args.split}' split.")
    print(f"  Missing label files: {missing_labels}")
    print(f"  Empty label files:   {empty_labels}")
    print(f"  Total boxes drawn:   {total_boxes}")
    if args.min_box_height_px is not None:
        print(f"  Boxes below {args.min_box_height_px}px threshold: {below_threshold} (shown in orange)")
    print(f"Annotated images written to: {out_dir}")
    print("Open a few of these and confirm the boxes sit tightly around people, "
          "not offset, stretched, or on the wrong side of the frame.")


if __name__ == "__main__":
    main()
