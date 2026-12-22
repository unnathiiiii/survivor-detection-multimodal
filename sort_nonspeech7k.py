"""
sort_nonspeech7k.py  (v2 - class-ID based)

Nonspeech7k's filenames encode class as a digit in the second-to-last
underscore-separated token, e.g.:
    11718_6_0.wav                -> class 6 -> yawn
    102208-10_3_0.wav            -> class 3 -> laughing
    1-screaming-aigei-1_4_0.wav  -> class 4 -> screaming

This is the dataset's own documented scheme (Rashid et al. 2023, Nonspeech7k
paper), not inferred from filenames -- confirmed via the paper's own example
('11718_6_0.wav' -> class 6 -> yawn).

Mapping: 0=breath, 1=cough, 2=crying, 3=laughing, 4=screaming, 5=sneezing, 6=yawn

This version first UNDOES any sorting from the earlier keyword-based attempt
(moves files back out of class subfolders to flat), then re-sorts everything
using the reliable class-ID method. Safe to run even if v1 already partially
sorted things.

Run once from project root (C:\\Users\\hp\\Desktop\\sd-fp):
    python sort_nonspeech7k.py
"""

import shutil
from pathlib import Path

RAW_ROOT = Path("data/raw/audio")
NS7K_ROOT = RAW_ROOT / "nonspeech7k"

CLASS_ID_MAP = {
    "0": "breath",
    "1": "cough",
    "2": "crying",
    "3": "laughing",
    "4": "screaming",
    "5": "sneezing",
    "6": "yawn",
}

# fallback only, in case a filename doesn't follow the standard pattern
KEYWORD_FALLBACK = {
    "breath": ["breath"],
    "cough": ["cough"],
    "crying": ["cry", "crying"],
    "laughing": ["laugh"],
    "screaming": ["scream"],
    "sneezing": ["sneeze", "sneez"],
    "yawn": ["yawn"],
}


def flatten_split(split_dir: Path):
    """Move any files sitting in class subfolders back up to split_dir root."""
    if not split_dir.exists():
        return
    moved_back = 0
    for cls in CLASS_ID_MAP.values():
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for f in cls_dir.glob("*.wav"):
            dest = split_dir / f.name
            if not dest.exists():
                shutil.move(str(f), str(dest))
                moved_back += 1
        # remove now-empty class folder
        try:
            cls_dir.rmdir()
        except OSError:
            pass  # not empty, leave it -- shouldn't happen but don't crash
    if moved_back:
        print(f"  [flatten] moved {moved_back} files back from class subfolders in {split_dir.name}/")


def classify_by_id(filename: str):
    stem = filename.rsplit(".", 1)[0]  # drop .wav
    parts = stem.split("_")
    if len(parts) >= 2:
        candidate = parts[-2]
        if candidate in CLASS_ID_MAP:
            return CLASS_ID_MAP[candidate]
    return None


def classify_by_keyword(filename: str):
    lower = filename.lower()
    for cls, keywords in KEYWORD_FALLBACK.items():
        for kw in keywords:
            if kw in lower:
                return cls
    return None


def sort_split(split_dir: Path):
    if not split_dir.exists():
        print(f"[skip] {split_dir} does not exist")
        return

    flatten_split(split_dir)

    unmatched = []
    moved_counts = {cls: 0 for cls in CLASS_ID_MAP.values()}
    used_fallback = 0

    for f in split_dir.glob("*.wav"):
        cls = classify_by_id(f.name)
        if cls is None:
            cls = classify_by_keyword(f.name)
            if cls is not None:
                used_fallback += 1
        if cls is None:
            unmatched.append(f.name)
            continue

        target_dir = split_dir / cls
        target_dir.mkdir(exist_ok=True)
        shutil.move(str(f), str(target_dir / f.name))
        moved_counts[cls] += 1

    print(f"\n{split_dir.name}/ results:")
    for cls, count in moved_counts.items():
        print(f"  {cls:12s} {count}")
    if used_fallback:
        print(f"  ({used_fallback} classified via keyword fallback, not class-ID)")
    if unmatched:
        print(f"  [WARN] {len(unmatched)} files unmatched, left in place:")
        for name in unmatched[:20]:
            print(f"    - {name}")
        if len(unmatched) > 20:
            print(f"    ... and {len(unmatched) - 20} more")
    else:
        print("  all files matched, none left over")


def main():
    if not NS7K_ROOT.exists():
        print(f"[ERROR] {NS7K_ROOT} not found. Run this from project root "
              f"(C:\\Users\\hp\\Desktop\\sd-fp).")
        return

    for split in ["train", "test"]:
        sort_split(NS7K_ROOT / split)

    print("\nDone. Re-check with:")
    print(f"  Get-ChildItem {NS7K_ROOT}\\train -Directory")
    print(f"  Get-ChildItem {NS7K_ROOT}\\test -Directory")


if __name__ == "__main__":
    main()
