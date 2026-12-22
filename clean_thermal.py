"""
clean_thermal.py
-----------------
Cleans and prepares the FLIR ADAS v2 thermal dataset for the survivor-detection
project's thermal branch (YOLOv8 person detector).

Pipeline:
  1. Load train + val coco.json (FLIR ships them pre-split; we merge and re-split
     ourselves after deduping, since dedup can remove near-identical frames
     unevenly across the original split).
  2. Keep only the "person" category.
  3. Drop boxes with height < MIN_BOX_HEIGHT_PX.
  4. Drop images left with zero valid person boxes.
  5. Dedupe near-identical consecutive frames within the same video sequence
     using average-hash (aHash) + Hamming distance threshold.
  6. Resize/letterbox images to TARGET_SIZE, remapping boxes accordingly.
  7. Convert to YOLO format (normalized cx, cy, w, h).
  8. Re-split into train/val/test by VIDEO ID (not by frame) to avoid leakage
     of near-duplicate frames from the same sequence across splits.

Usage:
    python clean_thermal.py

Requires:
    pip install pillow imagehash tqdm --break-system-packages
"""

import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image
import imagehash
from tqdm import tqdm

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
RAW_DIR = Path("data/raw/thermal")

# FLIR ships train and val as separate folders, each with its own coco.json,
# with images sitting directly alongside coco.json (no nested "data/" folder).
SPLITS_TO_MERGE = {
    "train": {
        "ANNOTATIONS_FILE": RAW_DIR / "FLIR_ADAS_v2" / "images_thermal_train" / "coco.json",
        "IMAGES_DIR": RAW_DIR / "FLIR_ADAS_v2" / "images_thermal_train" / "data",
    },
    "val": {
        "ANNOTATIONS_FILE": RAW_DIR / "FLIR_ADAS_v2" / "images_thermal_val" / "coco.json",
        "IMAGES_DIR": RAW_DIR / "FLIR_ADAS_v2" / "images_thermal_val" / "data",
    },
}

OUTPUT_DIR = Path("data/processed/thermal")
TARGET_SIZE = 640          # square, letterboxed
# NOTE: previously tuned to a lower value to include more images, but the exact
# number wasn't recoverable. 30 is a starting guess (half the original 60) --
# re-run with a couple of values and compare the printed counts before locking
# this in, since the full pipeline runs in under 2 minutes.
MIN_BOX_HEIGHT_PX = 30   # drop boxes smaller than this (pre-resize, original pixel space)
DEDUPE_HASH_SIZE = 8       # aHash grid size
DEDUPE_MAX_DISTANCE = 4    # Hamming distance <= this => treat as duplicate, skip
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_SEED = 42
PERSON_CATEGORY_NAME = "person"

FRAME_RE = re.compile(r"video-(?P<video_id>[^-]+(?:-[^-]+)*?)-frame-(?P<frame_num>\d+)-", re.IGNORECASE)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def parse_video_frame(filename: str):
    """Extract (video_id, frame_num) from FLIR filenames like
    'video-<id>-frame-<number>-<hash>.jpg'. Falls back to whole filename
    as video_id and frame_num=0 if the pattern doesn't match."""
    m = FRAME_RE.search(filename)
    if m:
        return m.group("video_id"), int(m.group("frame_num"))
    return filename, 0


def load_and_merge_coco(splits_cfg: dict):
    """Load each split's coco.json and merge into one unified structure with
    globally unique image_ids and annotation_ids. Returns:
        images: dict[image_id] -> image record (with resolved absolute path)
        anns_by_image: dict[image_id] -> list of annotation records
        categories: dict[category_id] -> category name
    """
    images = {}
    anns_by_image = defaultdict(list)
    categories = {}

    next_image_id = 0
    next_ann_id = 0

    for split_name, cfg in splits_cfg.items():
        ann_path = cfg["ANNOTATIONS_FILE"]
        img_dir = cfg["IMAGES_DIR"]

        if not ann_path.exists():
            print(f"  [WARN] Missing annotations for split '{split_name}': {ann_path} -- skipping.")
            continue

        with open(ann_path, "r") as f:
            coco = json.load(f)

        # categories should be consistent across splits; just take the union
        for cat in coco.get("categories", []):
            categories[cat["id"]] = cat["name"]

        old_to_new_image_id = {}
        for img in coco.get("images", []):
            new_id = next_image_id
            next_image_id += 1
            old_to_new_image_id[img["id"]] = new_id

            file_name = img["file_name"]
            # coco file_name is sometimes relative like "data/xxx.jpg" or just "xxx.jpg";
            # we only care about the basename since images sit directly in img_dir.
            basename = Path(file_name).name
            abs_path = img_dir / basename

            images[new_id] = {
                "id": new_id,
                "file_name": basename,
                "abs_path": abs_path,
                "width": img.get("width"),
                "height": img.get("height"),
                "split_origin": split_name,
            }

        for ann in coco.get("annotations", []):
            old_img_id = ann["image_id"]
            if old_img_id not in old_to_new_image_id:
                continue
            new_img_id = old_to_new_image_id[old_img_id]
            new_ann = {
                "id": next_ann_id,
                "image_id": new_img_id,
                "category_id": ann["category_id"],
                "bbox": ann["bbox"],  # [x, y, w, h] in absolute pixels
            }
            next_ann_id += 1
            anns_by_image[new_img_id].append(new_ann)

        print(f"  Loaded split '{split_name}': {len(coco.get('images', []))} images, "
              f"{len(coco.get('annotations', []))} annotations.")

    return images, anns_by_image, categories


def filter_person_and_box_height(images, anns_by_image, categories):
    """Keep only person-category boxes with height >= MIN_BOX_HEIGHT_PX.
    Images with person annotations where ALL boxes fall below the threshold
    (rather than having none at all) are routed to human review instead of
    being silently dropped -- they're not junk, just ambiguous/too-distant.
    Images with zero person annotations at all are dropped outright (nothing
    for a human to review).

    Returns (filtered, surviving_ids, review, review_ids):
        filtered / surviving_ids : images with >=1 valid (above-threshold) box
        review / review_ids      : images with person(s) present, but every
                                    box below threshold -- needs human review
    """
    person_cat_ids = {cid for cid, name in categories.items()
                       if name.lower() == PERSON_CATEGORY_NAME}

    if not person_cat_ids:
        raise RuntimeError(
            f"No category named '{PERSON_CATEGORY_NAME}' found in coco.json categories: {categories}"
        )

    filtered = {}
    review = {}
    for image_id, anns in anns_by_image.items():
        person_anns = [a for a in anns if a["category_id"] in person_cat_ids]
        if not person_anns:
            continue  # no person at all -- nothing to review, just drop

        kept = [a for a in person_anns if a["bbox"][3] >= MIN_BOX_HEIGHT_PX]
        if kept:
            filtered[image_id] = kept
        else:
            # person(s) present, but every box is below threshold -- route to
            # human review rather than silently discarding.
            review[image_id] = person_anns

    surviving_ids = set(filtered.keys())
    review_ids = set(review.keys())
    print(f"  Images with >=1 valid person box: {len(surviving_ids)} / {len(images)}")
    print(f"  Images routed to human review (person present, all boxes < "
          f"{MIN_BOX_HEIGHT_PX}px): {len(review_ids)}")
    return filtered, surviving_ids, review, review_ids


def dedupe_near_identical_frames(images, surviving_ids):
    """Group surviving images by video_id, sort by frame number, and drop
    frames whose aHash is within DEDUPE_MAX_DISTANCE of the last KEPT frame
    in that same video sequence."""
    by_video = defaultdict(list)
    for image_id in surviving_ids:
        rec = images[image_id]
        video_id, frame_num = parse_video_frame(rec["file_name"])
        by_video[video_id].append((frame_num, image_id))

    kept_ids = set()
    for video_id, frame_list in tqdm(by_video.items(), desc="Deduping by video"):
        frame_list.sort(key=lambda x: x[0])
        last_hash = None
        for frame_num, image_id in frame_list:
            abs_path = images[image_id]["abs_path"]
            try:
                with Image.open(abs_path) as im:
                    h = imagehash.average_hash(im, hash_size=DEDUPE_HASH_SIZE)
            except Exception as e:
                print(f"    [WARN] Could not hash {abs_path}: {e} -- keeping by default.")
                kept_ids.add(image_id)
                continue

            if last_hash is None or (h - last_hash) > DEDUPE_MAX_DISTANCE:
                kept_ids.add(image_id)
                last_hash = h
            # else: near-duplicate of the last kept frame in this video, skip it

    print(f"  Kept after dedup: {len(kept_ids)} / {len(surviving_ids)}")
    return kept_ids


def letterbox_resize(im: Image.Image, target_size: int):
    """Resize an image to fit inside a target_size x target_size square,
    preserving aspect ratio, padding with black. Returns (new_im, scale, pad_x, pad_y)."""
    orig_w, orig_h = im.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    resized = im.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def split_by_video(images, kept_ids, ratios, seed):
    """Split kept images into train/val/test by VIDEO ID so frames from the
    same sequence never leak across splits."""
    video_to_images = defaultdict(list)
    for image_id in kept_ids:
        video_id, _ = parse_video_frame(images[image_id]["file_name"])
        video_to_images[video_id].append(image_id)

    video_ids = list(video_to_images.keys())
    random.Random(seed).shuffle(video_ids)

    n = len(video_ids)
    n_train = int(n * ratios["train"])
    n_val = int(n * ratios["val"])

    train_videos = set(video_ids[:n_train])
    val_videos = set(video_ids[n_train:n_train + n_val])
    test_videos = set(video_ids[n_train + n_val:])

    split_assignment = {}
    for video_id, image_ids in video_to_images.items():
        if video_id in train_videos:
            split = "train"
        elif video_id in val_videos:
            split = "val"
        else:
            split = "test"
        for image_id in image_ids:
            split_assignment[image_id] = split

    counts = defaultdict(int)
    for split in split_assignment.values():
        counts[split] += 1
    print(f"  Split by video ({n} videos): {dict(counts)}")

    return split_assignment


def write_yolo_dataset(images, anns_by_image, kept_ids, split_assignment, output_dir, target_size):
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for image_id in tqdm(kept_ids, desc="Writing YOLO dataset"):
        rec = images[image_id]
        split = split_assignment[image_id]
        abs_path = rec["abs_path"]

        try:
            with Image.open(abs_path) as im:
                im = im.convert("RGB")
                orig_w, orig_h = im.size
                canvas, scale, pad_x, pad_y = letterbox_resize(im, target_size)
        except Exception as e:
            print(f"  [WARN] Skipping unreadable image {abs_path}: {e}")
            continue

        out_name = f"{image_id:07d}.jpg"
        canvas.save(output_dir / "images" / split / out_name, quality=95)

        label_lines = []
        for ann in anns_by_image[image_id]:
            x, y, w, h = ann["bbox"]  # absolute pixels, original image space
            # remap to letterboxed canvas
            x_new = x * scale + pad_x
            y_new = y * scale + pad_y
            w_new = w * scale
            h_new = h * scale

            cx = (x_new + w_new / 2) / target_size
            cy = (y_new + h_new / 2) / target_size
            nw = w_new / target_size
            nh = h_new / target_size

            # class 0 = person (single-class dataset)
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_path = output_dir / "labels" / split / f"{image_id:07d}.txt"
        with open(label_path, "w") as f:
            f.write("\n".join(label_lines) + ("\n" if label_lines else ""))


def write_review_images(images, review, review_ids, output_dir):
    """Copy images that need human review (person present, all boxes below
    MIN_BOX_HEIGHT_PX) into output_dir/needs_review/images, unresized/
    unmodified, plus a manifest.json recording each image's original filename
    and the (sub-threshold) box heights found, so a human reviewer has enough
    context to confirm/reject without re-deriving anything."""
    review_dir = output_dir / "needs_review"
    (review_dir / "images").mkdir(parents=True, exist_ok=True)

    manifest = {}
    for image_id in tqdm(review_ids, desc="Copying human-review images"):
        rec = images[image_id]
        abs_path = rec["abs_path"]
        if not abs_path.exists():
            print(f"  [WARN] Review image missing on disk, skipping: {abs_path}")
            continue

        out_name = f"{image_id:07d}_{rec['file_name']}"
        shutil.copy2(abs_path, review_dir / "images" / out_name)

        manifest[out_name] = {
            "original_file_name": rec["file_name"],
            "split_origin": rec["split_origin"],
            "box_heights_px": [a["bbox"][3] for a in review[image_id]],
            "min_box_height_threshold": MIN_BOX_HEIGHT_PX,
        }

    with open(review_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Wrote {len(manifest)} images to {review_dir} for human review.")


def write_data_yaml(output_dir):
    yaml_content = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
    )
    with open(output_dir / "data.yaml", "w") as f:
        f.write(yaml_content)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    random.seed(RANDOM_SEED)

    # Clear stale output from any previous run before writing fresh data.
    # Without this, re-running the script on top of an existing OUTPUT_DIR
    # accumulates files across runs (image_id restarts at 0 each run, but
    # old files from earlier runs are never deleted), inflating counts and
    # risking the same underlying frame landing in different splits across runs.
    if OUTPUT_DIR.exists():
        print(f"Clearing stale output directory: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    print("Step 1: Loading + merging coco.json files (train + val)...")
    images, anns_by_image, categories = load_and_merge_coco(SPLITS_TO_MERGE)
    print(f"  Total merged images: {len(images)}")
    print(f"  Categories found: {categories}")

    print("\nStep 2: Filtering to 'person' category + dropping small boxes...")
    anns_by_image, surviving_ids, review, review_ids = filter_person_and_box_height(
        images, anns_by_image, categories
    )

    print("\nStep 2b: Writing human-review images (person present, boxes too small)...")
    write_review_images(images, review, review_ids, OUTPUT_DIR)

    print("\nStep 3: Deduping near-identical consecutive frames per video...")
    kept_ids = dedupe_near_identical_frames(images, surviving_ids)

    print("\nStep 4: Re-splitting by video id (train/val/test)...")
    split_assignment = split_by_video(images, kept_ids, SPLIT_RATIOS, RANDOM_SEED)

    print("\nStep 5: Resizing, remapping boxes, writing YOLO dataset...")
    write_yolo_dataset(images, anns_by_image, kept_ids, split_assignment, OUTPUT_DIR, TARGET_SIZE)
    write_data_yaml(OUTPUT_DIR)

    print(f"\nDone. Processed dataset written to: {OUTPUT_DIR.resolve()}")
    print("You can now point your YOLOv8 training config at this data.yaml.")


if __name__ == "__main__":
    main()
