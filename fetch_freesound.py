"""
fetch_freesound.py

Sources the 'crumbling' class audio for the survivor-detection audio branch.
Searches Freesound for rubble/collapse/debris sounds, filters to CC0 / CC-BY
licensed clips, downloads previews, and logs a manifest for report citation.

Usage:
    $env:FREESOUND_API_KEY = "your_key_here"
    python fetch_freesound.py

Output:
    data/raw/audio/crumbling/<sound_id>_<safe_name>.mp3
    data/raw/audio/crumbling/manifest.csv   (id, name, license, author, url, query_used)
"""

import os
import sys
import csv
import time
import re
import requests

API_KEY = os.environ.get("FREESOUND_API_KEY")
if not API_KEY:
    print("ERROR: FREESOUND_API_KEY environment variable not set.")
    print('Run: $env:FREESOUND_API_KEY = "your_key_here"')
    sys.exit(1)

SEARCH_TERMS = [
    "rubble",
    "debris falling",
    "building collapse",
    "concrete crumbling",
    "wall collapse",
    "collapsing structure",
    "falling debris",
    "landslide",
]

# Freesound license strings as returned by the API
ACCEPTED_LICENSES = {
    "Creative Commons 0",
    "Attribution",
}

OUTPUT_DIR = os.path.join("data", "raw", "audio", "crumbling")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "manifest.csv")
MAX_RESULTS_PER_QUERY = 15  # realistic target: a few dozen distinct clips total, not hundreds

SEARCH_URL = "https://freesound.org/apiv2/search/text/"


def safe_filename(name: str) -> str:
    name = re.sub(r"[^\w\-. ]", "_", name).strip()
    return name[:60] if len(name) > 60 else name


def already_downloaded(sound_id: int) -> bool:
    if not os.path.exists(MANIFEST_PATH):
        return False
    with open(MANIFEST_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return any(row["id"] == str(sound_id) for row in reader)


def ensure_manifest():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name", "license", "author", "url", "query_used", "duration_sec"])


def append_manifest(row):
    with open(MANIFEST_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def search_sounds(query: str):
    params = {
        "query": query,
        "token": API_KEY,
        "fields": "id,name,previews,license,username,url,duration",
        "filter": 'duration:[1 TO 20]',  # skip 1hr ambient uploads etc, keep usable clip lengths
        "page_size": MAX_RESULTS_PER_QUERY,
    }
    resp = requests.get(SEARCH_URL, params=params, timeout=30)
    if resp.status_code != 200:
        print(f"  [warn] search failed for '{query}': {resp.status_code} {resp.text[:200]}")
        return []
    return resp.json().get("results", [])


def license_is_accepted(license_url: str) -> bool:
    # Freesound returns license as a URL, e.g. https://creativecommons.org/publicdomain/zero/1.0/
    # or https://creativecommons.org/licenses/by/4.0/ -- match on keywords instead of exact string.
    if "publicdomain/zero" in license_url or "/zero/" in license_url:
        return True
    if "/by/" in license_url or "licenses/by" in license_url:
        return True
    return False


def download_preview(sound: dict, query: str) -> bool:
    sound_id = sound["id"]
    if already_downloaded(sound_id):
        print(f"  [skip] {sound_id} already in manifest")
        return False

    license_url = sound.get("license", "")
    if not license_is_accepted(license_url):
        print(f"  [skip] {sound_id} license not CC0/CC-BY ({license_url})")
        return False

    previews = sound.get("previews", {})
    preview_url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
    if not preview_url:
        print(f"  [skip] {sound_id} no preview available")
        return False

    fname = f"{sound_id}_{safe_filename(sound['name'])}.mp3"
    fpath = os.path.join(OUTPUT_DIR, fname)

    r = requests.get(preview_url, timeout=30)
    if r.status_code != 200:
        print(f"  [warn] download failed for {sound_id}: {r.status_code}")
        return False

    with open(fpath, "wb") as f:
        f.write(r.content)

    append_manifest([
        sound_id,
        sound["name"],
        license_url,
        sound.get("username", ""),
        sound.get("url", ""),
        query,
        sound.get("duration", ""),
    ])
    print(f"  [ok] downloaded {sound_id} -> {fname}")
    return True


def main():
    ensure_manifest()
    total_downloaded = 0

    for term in SEARCH_TERMS:
        print(f"\nSearching: '{term}'")
        results = search_sounds(term)
        print(f"  {len(results)} results returned")
        for sound in results:
            if download_preview(sound, term):
                total_downloaded += 1
            time.sleep(0.5)  # gentle on rate limits

    print(f"\nDone. {total_downloaded} new clips downloaded this run.")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
