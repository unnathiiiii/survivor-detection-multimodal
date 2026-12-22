"""
clean_audio.py
Builds the five-class audio dataset (human / machinery / siren / crumbling /
ambient) for the survivor-detection audio branch.

CLASSES
    human      - Nonspeech7k (breath, cough, crying, laughing, screaming,
                 sneezing, yawn) + your existing screaming/ and scream_binary/
                 Kaggle folders
    machinery  - UrbanSound8K: engine_idling, drilling, jackhammer
    siren      - UrbanSound8K: siren
    crumbling  - whatever you've pulled from Freesound (see FREESOUND_NOTES.md)
    ambient    - ESC-50 (short pre-cut background clips) + DEMAND (long
                 continuous real-world environment recordings). Added to give
                 the model an explicit "nothing relevant is happening" bucket
                 -- without it, real-world background noise (fans, distant
                 traffic, etc.) was getting misclassified as machinery with
                 high confidence during live-mic testing.

EXPECTED RAW LAYOUT (relative to project root; pathlib handles \\ or / either way)

data/raw/audio/
    screaming/                      *.wav
    scream_binary/                  *.wav
    nonspeech7k/
        train/{breath,cough,crying,laughing,screaming,sneezing,yawn}/*.wav
        test/{...same classes...}/*.wav
    urbansound8k/
        UrbanSound8K.csv
        fold1/ ... fold10/*.wav
    crumbling/                       *.wav  (flat folder, any filenames)
    ambient/
        esc50/<category>/*.wav       (short 5s pre-cut clips, 23 categories)
        demand/*.wav                 (long 5-min continuous recordings, 6 envs)

OUTPUT

data/processed/audio/
    manifest.csv                    one row per (source file, crop, augmentation variant)
    train/{class}/*.npz
    val/{class}/*.npz
    test/{class}/*.npz

Each .npz bundle contains:
    logmel   - (N_MELS, T) float32 log-mel spectrogram
    feats    - (5,) float32 engineered features
               [rms_mean, rms_std, zcr_mean, onset_mean, periodicity_score]
    label    - class name string

WHY SOURCE-LEVEL SPLITTING
Splitting is done by original source file (hashed to a bucket), not by
individual crop/augmentation variant -- exactly like the video-level split
used for the thermal branch. Otherwise two crops of the same clip could end
up in both train and val, leaking information across the split.

WHY DURATION-SCALED CROPS
A fixed CROPS_PER_FILE works fine for short pre-cut clips (ESC-50's 5s
clips, Nonspeech7k, etc.) but badly undersamples long continuous recordings
like DEMAND's 5-minute environment files -- 2 random 3-second crops from a
300-second file uses under 1% of the available audio. n_crops_for_duration()
scales the crop count up for long files (capped, so a small number of long
recordings don't dominate purely through crop count -- DEMAND is only 6
distinct real-world environments, so more crops from them is not the same
as more diversity).
"""

import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, lfilter
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RAW_ROOT = Path("data/raw/audio")
OUT_ROOT = Path("data/processed/audio")

SR = 16000
WINDOW_SEC = 3.0
WINDOW_SAMPLES = int(SR * WINDOW_SEC)
N_MELS = 64
CROPS_PER_FILE = 2          # random crops for files longer than one window
DISTANCE_VARIANTS = ["close", "medium", "far"]

# Duration-scaled crop settings (see WHY DURATION-SCALED CROPS above)
SECONDS_PER_CROP = 10       # roughly 1 crop per 10s of source audio, once scaling kicks in
MAX_CROPS_PER_FILE = 30     # cap so a handful of long recordings can't dominate by volume alone

# Classes to skip the distance-variant multiplication for. Left empty for now --
# whether "far/muffled ambient" is a meaningful augmentation (vs. just
# over-representing ambient relative to other classes) is still an open
# decision. Add "ambient" here if you decide to skip it; no other code
# changes needed.
SKIP_DISTANCE_FOR = set()

SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}

NONSPEECH7K_CLASSES = ["breath", "cough", "crying", "laughing",
                       "screaming", "sneezing", "yawn"]
MACHINERY_URBANSOUND_CLASSES = {"engine_idling", "drilling", "jackhammer"}
SIREN_URBANSOUND_CLASS = "siren"


# ---------------------------------------------------------------------------
# Step 1: build a manifest of (filepath, class) before any audio is touched
# ---------------------------------------------------------------------------
def build_source_manifest():
    rows = []

    # --- human: nonspeech7k ---
    ns7k_root = RAW_ROOT / "nonspeech7k"
    if ns7k_root.exists():
        for split_dir in ["train", "test"]:
            for cls in NONSPEECH7K_CLASSES:
                folder = ns7k_root / split_dir / cls
                if not folder.exists():
                    continue
                for f in folder.glob("*.wav"):
                    rows.append({"filepath": str(f), "label": "human",
                                 "source_tag": f"ns7k_{cls}"})
    else:
        print(f"[WARN] {ns7k_root} not found -- skipping Nonspeech7k")

    # --- human: existing scream data ---
    # Only pull the POSITIVE (scream) subfolders -- NotScreaming / non_scream
    # are negative examples and must not be labeled "human".
    scream_subfolders = {
        "screaming": "Screaming",
        "scream_binary": "Converted_Separately/scream",
    }
    for folder_name, positive_subpath in scream_subfolders.items():
        folder = RAW_ROOT / folder_name / positive_subpath
        if not folder.exists():
            print(f"[WARN] {folder} not found -- skipping")
            continue
        for f in folder.glob("*.wav"):
            rows.append({"filepath": str(f), "label": "human",
                         "source_tag": folder_name})

    # --- machinery + siren: UrbanSound8K ---
    us8k_csv = RAW_ROOT / "urbansound8k" / "UrbanSound8K.csv"
    if us8k_csv.exists():
        meta = pd.read_csv(us8k_csv)
        for _, row in meta.iterrows():
            cls = row["class"]
            if cls in MACHINERY_URBANSOUND_CLASSES:
                label = "machinery"
            elif cls == SIREN_URBANSOUND_CLASS:
                label = "siren"
            else:
                continue
            f = RAW_ROOT / "urbansound8k" / f"fold{row['fold']}" / row["slice_file_name"]
            if f.exists():
                rows.append({"filepath": str(f), "label": label,
                             "source_tag": f"us8k_{cls}"})
    else:
        print(f"[WARN] {us8k_csv} not found -- skipping UrbanSound8K "
              "(machinery + siren classes will be empty)")

    # --- crumbling: whatever's been pulled from Freesound ---
    crumbling_folder = RAW_ROOT / "crumbling"
    if crumbling_folder.exists():
        n_before = len(rows)
        for f in crumbling_folder.glob("*.mp3"):
            rows.append({"filepath": str(f), "label": "crumbling",
                         "source_tag": "freesound_crumbling"})
        if len(rows) == n_before:
            print(f"[WARN] {crumbling_folder} exists but no .mp3 files matched -- "
                  "check the glob pattern / file extensions")
    else:
        print(f"[WARN] {crumbling_folder} not found -- crumbling class will be empty. "
              "See FREESOUND_NOTES.md.")

    # --- ambient: ESC-50 (short pre-cut clips, one label-source-tag per file) ---
    esc50_root = RAW_ROOT / "ambient" / "esc50"
    if esc50_root.exists():
        n_before = len(rows)
        for cat_folder in sorted(esc50_root.iterdir()):
            if not cat_folder.is_dir():
                continue
            for f in cat_folder.glob("*.wav"):
                rows.append({"filepath": str(f), "label": "ambient",
                             "source_tag": f"esc50_{cat_folder.name}"})
        n_added = len(rows) - n_before
        if n_added == 0:
            print(f"[WARN] {esc50_root} exists but no .wav files matched -- "
                  "check folder structure / glob pattern")
        else:
            print(f"[INFO] ESC-50 ambient: {n_added} files found")
    else:
        print(f"[WARN] {esc50_root} not found -- skipping ESC-50 ambient")

    # --- ambient: DEMAND (long continuous recordings, need windowing) ---
    demand_root = RAW_ROOT / "ambient" / "demand"
    if demand_root.exists():
        n_before = len(rows)
        for f in demand_root.glob("*.wav"):
            rows.append({"filepath": str(f), "label": "ambient",
                         "source_tag": f"demand_{f.stem}"})
        n_added = len(rows) - n_before
        if n_added == 0:
            print(f"[WARN] {demand_root} exists but no .wav files matched -- "
                  "check folder structure / glob pattern")
        else:
            print(f"[INFO] DEMAND ambient: {n_added} files found")
    else:
        print(f"[WARN] {demand_root} not found -- skipping DEMAND ambient")

    manifest = pd.DataFrame(rows)
    print("\nSource file counts by class:")
    if manifest.empty:
        print("  (none -- no source files were found at all. Check that you're "
              "running this from the project root, since RAW_ROOT is a relative "
              "path: 'data/raw/audio' resolves from your current working "
              "directory, not from clean_audio.py's own location.)")
    else:
        print(manifest["label"].value_counts())
    return manifest


# ---------------------------------------------------------------------------
# Step 2: deterministic source-level split (hash filepath -> bucket)
# ---------------------------------------------------------------------------
def assign_split(filepath: str) -> str:
    h = int(hashlib.md5(filepath.encode()).hexdigest(), 16)
    bucket = (h % 1000) / 1000.0
    if bucket < SPLIT_RATIOS["train"]:
        return "train"
    elif bucket < SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# Step 3: augmentation -- distance/muffling simulation
# ---------------------------------------------------------------------------
def lowpass(signal, cutoff_hz, sr=SR, order=4):
    nyq = sr / 2
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return lfilter(b, a, signal)


def synthetic_reverb(signal, decay=0.35, length_sec=0.15, sr=SR):
    n = int(length_sec * sr)
    ir = np.exp(-decay * np.arange(n) / (sr * 0.05))
    ir /= ir.sum()
    wet = np.convolve(signal, ir, mode="full")[: len(signal)]
    return 0.7 * signal + 0.3 * wet


def apply_distance(signal, variant):
    """Simulates how a sound source at different distances/behind rubble
    would actually reach a microphone: attenuated + low-pass filtered,
    with a touch of reverb for medium/far. Applied to every class that
    isn't in SKIP_DISTANCE_FOR -- the model needs to see distant machinery
    and distant siren too, or the quiet/low-frequency band stays ambiguous."""
    if variant == "close":
        return signal
    elif variant == "medium":
        sig = lowpass(signal, cutoff_hz=2000)
        sig = synthetic_reverb(sig, decay=0.3)
        return sig * 0.6
    elif variant == "far":
        sig = lowpass(signal, cutoff_hz=800)
        sig = synthetic_reverb(sig, decay=0.15)
        return sig * 0.3
    raise ValueError(variant)


# ---------------------------------------------------------------------------
# Step 4: windowing -- random crop simulates a live sliding window catching
# a partial event (window starting mid-scream, mid-crash, etc.)
# ---------------------------------------------------------------------------
def n_crops_for_duration(duration_sec, base_crops=CROPS_PER_FILE,
                          seconds_per_crop=SECONDS_PER_CROP,
                          max_crops=MAX_CROPS_PER_FILE):
    """Scale crop count up for long source files (see WHY DURATION-SCALED
    CROPS in the module docstring). Short clips (ESC-50, Nonspeech7k, etc.)
    just get base_crops as before -- this only kicks in once a file is
    noticeably longer than a couple of windows' worth of audio."""
    if duration_sec <= WINDOW_SEC * 2:
        return base_crops
    scaled = int(duration_sec / seconds_per_crop)
    return max(base_crops, min(scaled, max_crops))


def make_windows(signal, sr=SR):
    if len(signal) < WINDOW_SAMPLES:
        pad = WINDOW_SAMPLES - len(signal)
        return [np.pad(signal, (0, pad))]

    duration_sec = len(signal) / sr
    n_crops = n_crops_for_duration(duration_sec)

    windows = []
    for _ in range(n_crops):
        max_start = len(signal) - WINDOW_SAMPLES
        start = np.random.randint(0, max_start + 1)
        windows.append(signal[start:start + WINDOW_SAMPLES])
    return windows


# ---------------------------------------------------------------------------
# Step 5: feature extraction -- log-mel spectrogram + small engineered set
# ---------------------------------------------------------------------------
def periodicity_score(signal, sr=SR):
    """Cheap periodicity proxy via autocorrelation of the RMS envelope.
    Machinery/sirens are rhythmic (high score); human vocalizations aren't."""
    frame_len = int(0.05 * sr)
    hop = frame_len // 2
    rms = librosa.feature.rms(y=signal, frame_length=frame_len, hop_length=hop)[0]
    if len(rms) < 4 or rms.std() == 0:
        return 0.0
    rms = (rms - rms.mean()) / (rms.std() + 1e-8)
    ac = np.correlate(rms, rms, mode="full")
    ac = ac[len(ac) // 2:]
    ac /= ac[0]
    # peak after the zero-lag peak = periodic structure present
    return float(np.max(ac[2:]) if len(ac) > 2 else 0.0)


def extract_features(signal, sr=SR):
    logmel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=N_MELS)
    logmel = librosa.power_to_db(logmel, ref=np.max).astype(np.float32)

    rms = librosa.feature.rms(y=signal)[0]
    zcr = librosa.feature.zero_crossing_rate(signal)[0]
    onset = librosa.onset.onset_strength(y=signal, sr=sr)

    feats = np.array([
        rms.mean(), rms.std(),
        zcr.mean(),
        onset.mean(),
        periodicity_score(signal, sr),
    ], dtype=np.float32)

    return logmel, feats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    manifest = build_source_manifest()
    if manifest.empty:
        print("[ERROR] No source audio found at all -- check RAW_ROOT and folder names.")
        return

    manifest["split"] = manifest["filepath"].apply(assign_split)

    out_rows = []
    for split in ["train", "val", "test"]:
        for label in manifest["label"].unique():
            (OUT_ROOT / split / label).mkdir(parents=True, exist_ok=True)

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Processing audio"):
        try:
            signal, sr = librosa.load(row["filepath"], sr=SR, mono=True)
        except Exception as e:
            print(f"[SKIP] {row['filepath']}: {e}")
            continue

        windows = make_windows(signal)

        variants = ["close"] if row["label"] in SKIP_DISTANCE_FOR else DISTANCE_VARIANTS

        for w_idx, window in enumerate(windows):
            for variant in variants:
                aug_signal = apply_distance(window, variant)
                logmel, feats = extract_features(aug_signal)

                out_name = (f"{Path(row['filepath']).stem}_w{w_idx}_{variant}.npz")
                out_path = OUT_ROOT / row["split"] / row["label"] / out_name
                np.savez(out_path, logmel=logmel, feats=feats, label=row["label"])

                out_rows.append({
                    "source_file": row["filepath"],
                    "source_tag": row["source_tag"],
                    "label": row["label"],
                    "split": row["split"],
                    "window_idx": w_idx,
                    "distance_variant": variant,
                    "output_path": str(out_path),
                })

    out_manifest = pd.DataFrame(out_rows)
    out_manifest.to_csv(OUT_ROOT / "manifest.csv", index=False)

    print("\nDone. Processed sample counts by class/split:")
    print(out_manifest.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\nWritten to: {OUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
