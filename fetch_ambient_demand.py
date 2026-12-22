"""
fetch_ambient_demand.py

Downloads 6 representative environments from the DEMAND dataset
(zenodo.org/records/1227121) -- real, continuous, multi-minute recordings
of background noise, covering domestic/office/nature/transport settings.
Unlike ESC-50 (short pre-cut clips), these are long recordings that need
windowing -- same pattern as your Freesound crumbling clips.

Picked environments (16kHz versions, to keep download size reasonable):
    DKITCHEN  - domestic kitchen
    OOFFICE   - office
    NPARK     - nature / park
    PSTATION  - public transit station
    STRAFFIC  - street traffic
    TCAR      - inside a car

License: CC BY-SA 3.0 (Thiemann, Ito, Vincent -- IRISA-CNRS / U. Tokyo / Inria).
Cite: J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multichannel
Acoustic Noise Database (DEMAND): A database of multichannel environmental
noise recordings," ICA 2013.

Run from project root (same relative-path convention as clean_audio.py):
    python fetch_ambient_demand.py

Output:
    data\\raw\\audio\\ambient\\demand\\<ENV>.wav   (one long recording per environment,
                                                    ch01 only -- ready for clean_audio.py
                                                    to window the same way it windows
                                                    the Freesound crumbling clips)
    data\\raw\\audio\\ambient\\demand_manifest.csv
"""

import csv
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ENVIRONMENTS = {
    "DKITCHEN": "https://zenodo.org/records/1227121/files/DKITCHEN_16k.zip?download=1",
    "OOFFICE":  "https://zenodo.org/records/1227121/files/OOFFICE_16k.zip?download=1",
    "NPARK":    "https://zenodo.org/records/1227121/files/NPARK_16k.zip?download=1",
    "PSTATION": "https://zenodo.org/records/1227121/files/PSTATION_16k.zip?download=1",
    "STRAFFIC": "https://zenodo.org/records/1227121/files/STRAFFIC_16k.zip?download=1",
    "TCAR":     "https://zenodo.org/records/1227121/files/TCAR_16k.zip?download=1",
}

RAW_ROOT = Path("data") / "raw" / "audio" / "ambient" / "demand"
DOWNLOAD_TMP = Path("demand_downloads")


def download_and_extract():
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_TMP.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    for env_name, url in ENVIRONMENTS.items():
        zip_path = DOWNLOAD_TMP / f"{env_name}_16k.zip"
        dest_wav = RAW_ROOT / f"{env_name}.wav"

        if dest_wav.exists():
            print(f"[skip] {dest_wav} already exists.")
            manifest_rows.append(_manifest_row(env_name, url))
            continue

        if not zip_path.exists():
            print(f"Downloading {env_name} ...")
            urlretrieve(url, zip_path)
        else:
            print(f"Found existing {zip_path}, skipping download.")

        with zipfile.ZipFile(zip_path) as zf:
            # Don't assume the exact internal folder path -- search for ch01.wav
            # under any prefix, since the zip's internal layout isn't guaranteed
            # to match the "ENV/ch01.wav" convention some downstream repos assume.
            candidates = [n for n in zf.namelist() if n.lower().endswith("ch01.wav")]
            if not candidates:
                print(f"[WARN] no ch01.wav found in {zip_path} -- "
                      f"contents were: {zf.namelist()[:10]}")
                continue
            src_name = candidates[0]
            with zf.open(src_name) as src, open(dest_wav, "wb") as dst:
                dst.write(src.read())
            print(f"  -> extracted {src_name} to {dest_wav}")

        manifest_rows.append(_manifest_row(env_name, url))

    manifest_path = RAW_ROOT.parent / "demand_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["environment", "source_url", "channel", "license", "citation"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nManifest written to {manifest_path}")
    print(f"Audio written to {RAW_ROOT}")
    print("\nEach file is one long continuous recording (several minutes) -- "
          "these need windowing via clean_audio.py's existing long-clip logic, "
          "the same way the Freesound crumbling clips are handled. They are NOT "
          "pre-cut like the ESC-50 output.")


def _manifest_row(env_name, url):
    return {
        "environment": env_name,
        "source_url": url,
        "channel": "ch01 (of 16 -- only one used, others are correlated mic positions)",
        "license": "CC BY-SA 3.0",
        "citation": "Thiemann, Ito, Vincent, DEMAND, ICA 2013, doi:10.5281/zenodo.1227121",
    }


if __name__ == "__main__":
    download_and_extract()
