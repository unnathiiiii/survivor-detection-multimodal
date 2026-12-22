"""
fetch_ambient_esc50.py

Downloads ESC-50 (github.com/karolpiczak/ESC-50) and copies out only the
categories that are genuinely "background / nothing relevant happening" --
explicitly EXCLUDING anything that could blur into your existing classes:

  - machinery/siren overlap: Siren, Engine, Helicopter, Chainsaw, Train,
    Car horn, Hand saw, Airplane, Fireworks, Church bells, Vacuum cleaner,
    Washing machine
  - crumbling overlap: Glass breaking
  - human overlap: Crying baby, Coughing, Breathing, Sneezing, Laughing,
    Snoring, Clapping, Drinking sipping, Brushing teeth

KEPT categories (nature + quiet domestic/office ambience):
Rain, Sea waves, Crackling fire, Crickets, Chirping birds, Water drops,
Wind, Pouring water, Toilet flush, Thunderstorm, Mouse click,
Keyboard typing, Clock tick, Insects, Frog, Rooster, Hen, Sheep, Cow,
Dog, Pig, Cat, Crow

Run from project root (same relative-path convention as clean_audio.py):
    python fetch_ambient_esc50.py

Output:
    data\\raw\\audio\\ambient\\esc50\\<category>\\<original_filename>.wav
    data\\raw\\audio\\ambient\\esc50_manifest.csv   <- for report citation, mirrors
                                                       the Freesound manifest pattern
"""

import csv
import io
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ESC50_ZIP_URL = "https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master"

KEEP_CATEGORIES = {
    "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
    "water_drops", "wind", "pouring_water", "toilet_flush", "thunderstorm",
    "mouse_click", "keyboard_typing", "clock_tick", "insects", "frog",
    "rooster", "hen", "sheep", "cow", "dog", "pig", "cat", "crow",
}

RAW_ROOT = Path("data") / "raw" / "audio" / "ambient"
ZIP_LOCAL_PATH = Path("esc50_download.zip")


def download_esc50():
    if ZIP_LOCAL_PATH.exists():
        print(f"Found existing {ZIP_LOCAL_PATH}, skipping download.")
        return
    print(f"Downloading ESC-50 from {ESC50_ZIP_URL} ...")
    urlretrieve(ESC50_ZIP_URL, ZIP_LOCAL_PATH)
    print("Download complete.")


def sort_into_categories():
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    esc50_out = RAW_ROOT / "esc50"
    esc50_out.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    kept_count = 0
    skipped_count = 0

    with zipfile.ZipFile(ZIP_LOCAL_PATH) as zf:
        names = zf.namelist()
        meta_candidates = [n for n in names if n.endswith("meta/esc50.csv")]
        if not meta_candidates:
            raise RuntimeError(
                "Could not find meta/esc50.csv inside the downloaded zip -- "
                "ESC-50's repo layout may have changed. Check names manually."
            )
        meta_path = meta_candidates[0]
        audio_prefix = meta_path.replace("meta/esc50.csv", "audio/")

        with zf.open(meta_path) as meta_file:
            reader = csv.DictReader(io.TextIOWrapper(meta_file, encoding="utf-8"))
            for row in reader:
                category = row["category"]
                filename = row["filename"]
                if category not in KEEP_CATEGORIES:
                    skipped_count += 1
                    continue

                src_path = audio_prefix + filename
                if src_path not in names:
                    print(f"[WARN] expected audio file not found in zip: {src_path}")
                    continue

                cat_dir = esc50_out / category
                cat_dir.mkdir(parents=True, exist_ok=True)
                dest_path = cat_dir / filename

                with zf.open(src_path) as src, open(dest_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                manifest_rows.append({
                    "filename": filename,
                    "category": category,
                    "source": "ESC-50",
                    "source_url": "https://github.com/karolpiczak/ESC-50",
                    "license": "CC BY-NC 3.0 (see ESC-50 repo LICENSE for per-clip attribution)",
                })
                kept_count += 1

    manifest_path = RAW_ROOT / "esc50_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "category", "source", "source_url", "license"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nKept {kept_count} clips across {len(KEEP_CATEGORIES)} categories.")
    print(f"Skipped {skipped_count} clips (excluded categories that overlap existing classes).")
    print(f"Manifest written to {manifest_path}")
    print(f"Audio sorted under {esc50_out}")


if __name__ == "__main__":
    download_esc50()
    sort_into_categories()
    print("\nDone. Next: DEMAND download for continuous real-world ambience (separate script),")
    print("then both feed into clean_audio.py as the new 'ambient' class.")
