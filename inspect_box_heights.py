"""
inspect_box_heights.py

Reads the RAW FLIR ADAS v2 coco.json files (train + val) directly -- before
clean_thermal.py's MIN_BOX_HEIGHT_PX filter is applied -- buckets every
"person" box by height in pixels, and writes annotated sample crops per
bucket so you can visually judge where a sensible threshold actually sits.

This exists because verify_yolo_labels.py can only show boxes that already
survived the filter (from data/processed/). This script shows you what's
being thrown away.

Usage:
    python inspect_box_heights.py
    python inspect_box_heights.py --per-bucket 8
    python inspect_box_heights.py --buckets 0,40,60,80,100,120,160,99999

Expects raw structure:
    data/raw/thermal/FLIR_ADAS_v2/images_thermal_train/coco.json
    data/raw/thermal/FLIR_ADAS_v2/images_thermal_train/data/*.jpg
    data/raw/thermal/FLIR_ADAS_v2/images_thermal_val/coco.json
    data/raw/thermal/FLIR_ADAS_v2/images_thermal_val/data/*.jpg

Output:
    data/processed/thermal/box_height_inspect/
        60-80/    80-100/    100-120/    120-160/    160+/   (etc.)
    Each folder gets up to --per-bucket sample images with the relevant
    box drawn on it, so you can flip through and compare "would be cut"
    vs "would be kept" at various thresholds.

Dependencies:
    pip install pillow --break-system-packages
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "thermal" / "FLIR_ADAS_v2"
OUT = ROOT / "data" / "processed" / "thermal" / "box_height_inspect"

SPLIT_DIRS = ["images_thermal_train", "images_thermal_val"]

# COCO category name to look for -- adjust if FLIR ADAS v2 labels persons differently
PERSON_CATEGORY_NAMES = {"person"}


def load_person_boxes(split_dir: Path):
    """Returns list of (image_path, [x, y, w, h]) for every person annotation."""
    coco_path = split_dir / "coco.json"
    if not coco_path.exists():
        print(f"  WARNING: no coco.json in {split_dir}, skipping")
        return []

    with open(coco_path, "r") as f:
        coco = json.load(f)

    # Find person category id(s)
    person_cat_ids = {
        c["id"] for c in coco.get("categories", [])
        if c.get("name", "").lower() in PERSON_CATEGORY_NAMES
    }
    if not person_cat_ids:
        print(f"  WARNING: no 'person' category found in {coco_path}")
        return []

    # Map image_id -> file_name
    id_to_file = {img["id"]: img["file_name"] for img in coco.get("images", [])}

    results = []
    for ann in coco.get("annotations", []):
        if ann.get("category_id") not in person_cat_ids:
            continue
        file_name = id_to_file.get(ann["image_id"])
        if not file_name:
            continue
        bbox = ann.get("bbox")  # COCO format: [x, y, w, h]
        if not bbox or len(bbox) != 4:
            continue

        # file_name in coco.json may already include "data/" prefix, or may not --
        # handle both cases against the known on-disk structure.
        img_path = split_dir / file_name
        if not img_path.exists():
            img_path = split_dir / "data" / Path(file_name).name
        if not img_path.exists():
            continue

        results.append((img_path, bbox))

    return results


def bucket_label(lo, hi):
    if hi >= 99999:
        return f"{int(lo)}+"
    return f"{int(lo)}-{int(hi)}"


def main():
    parser = argparse.ArgumentParser(description="Bucket raw person boxes by height for threshold comparison.")
    parser.add_argument("--per-bucket", type=int, default=6, help="Sample images to save per bucket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--buckets", type=str, default="0,40,60,80,100,120,160,99999",
        help="Comma-separated bucket edges in px, e.g. '0,40,60,80,100,120,160,99999'",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    edges = [float(x) for x in args.buckets.split(",")]
    bucket_ranges = list(zip(edges[:-1], edges[1:]))

    all_boxes = []
    for split in SPLIT_DIRS:
        split_dir = RAW / split
        print(f"Reading {split_dir}...")
        boxes = load_person_boxes(split_dir)
        print(f"  {len(boxes)} person boxes found")
        all_boxes.extend(boxes)

    if not all_boxes:
        raise SystemExit("No person boxes found -- check RAW path and coco.json structure.")

    # Bucket by box height
    bucketed = defaultdict(list)
    for img_path, bbox in all_boxes:
        x, y, w, h = bbox
        for lo, hi in bucket_ranges:
            if lo <= h < hi:
                bucketed[(lo, hi)].append((img_path, bbox))
                break

    print("\nBox height distribution (raw, unfiltered):")
    total = len(all_boxes)
    for lo, hi in bucket_ranges:
        count = len(bucketed[(lo, hi)])
        pct = 100 * count / total if total else 0
        print(f"  {bucket_label(lo, hi):>10} px : {count:>6}  ({pct:5.1f}%)")

    # Write sample annotated images per bucket
    OUT.mkdir(parents=True, exist_ok=True)
    for lo, hi in bucket_ranges:
        items = bucketed[(lo, hi)]
        if not items:
            continue
        sample = random.sample(items, min(args.per_bucket, len(items)))
        bucket_dir = OUT / bucket_label(lo, hi)
        bucket_dir.mkdir(parents=True, exist_ok=True)

        for i, (img_path, bbox) in enumerate(sample):
            img = Image.open(img_path).convert("RGB")
            draw = ImageDraw.Draw(img)
            x, y, w, h = bbox
            draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
            draw.text((x, max(0, y - 12)), f"h={h:.0f}px", fill=(0, 255, 0))
            img.save(bucket_dir / f"{i:02d}_{img_path.name}")

    print(f"\nSample images written to: {OUT}")
    print("Open the folders in order (e.g. 60-80, 80-100, 100-120, 120-160) and compare --")
    print("look for the point where people stop being clearly recognizable as people.")
    print("That's your real MIN_BOX_HEIGHT_PX, not an arbitrary guess.")


if __name__ == "__main__":
    main()
