"""
verify_demand_audio.py

Quick sanity check for the DEMAND ambient .wav files before wiring them
into clean_audio.py. Checks:
  - file exists and isn't empty/truncated
  - sample rate matches the 16kHz DEMAND spec you targeted
  - duration is "multi-minute" (not a few seconds - would suggest a bad extract)
  - mono vs stereo (should be mono, since we only pulled ch01)
  - basic silence check (all-zero or near-zero audio = bad extract)

Run with: python verify_demand_audio.py
Requires: pip install soundfile numpy
"""

import numpy as np
import soundfile as sf
from pathlib import Path

DEMAND_DIR = Path("data/raw/audio/ambient/demand")
EXPECTED_ENVS = ["DKITCHEN", "OOFFICE", "NPARK", "PSTATION", "STRAFFIC", "TCAR"]
EXPECTED_SR = 16000

def check_file(env_name: str, path: Path):
    issues = []

    if not path.exists():
        return [f"MISSING FILE: {path}"]

    size_bytes = path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    if size_bytes < 100_000:  # <100KB is suspicious for a multi-minute recording
        issues.append(f"suspiciously small file size ({size_mb:.2f} MB)")

    try:
        data, sr = sf.read(str(path))
    except Exception as e:
        return [f"FAILED TO READ FILE: {e}"]

    duration_sec = len(data) / sr
    n_channels = 1 if data.ndim == 1 else data.shape[1]

    if sr != EXPECTED_SR:
        issues.append(f"unexpected sample rate: {sr} Hz (expected {EXPECTED_SR} Hz)")

    if duration_sec < 30:
        issues.append(f"duration too short: {duration_sec:.1f}s (expected multi-minute)")

    if n_channels != 1:
        issues.append(f"expected mono (1 channel), got {n_channels} channels")

    # crude silence check: RMS energy near zero across the whole file
    rms = np.sqrt(np.mean(data.astype(np.float64) ** 2))
    if rms < 1e-5:
        issues.append(f"file appears to be silence/near-zero (RMS={rms:.2e})")

    print(f"{env_name:12s} | {size_mb:7.2f} MB | {duration_sec/60:6.2f} min | "
          f"{sr:6d} Hz | {n_channels} ch | RMS={rms:.4f}")

    return issues


def main():
    print(f"{'ENV':12s} | {'SIZE':>10s} | {'DURATION':>9s} | {'SR':>6s} | CH | RMS\n" + "-" * 70)

    all_issues = {}
    for env in EXPECTED_ENVS:
        path = DEMAND_DIR / f"{env}.wav"
        issues = check_file(env, path)
        if issues:
            all_issues[env] = issues

    print("\n" + "=" * 70)
    if not all_issues:
        print("ALL CLEAR — all 6 files look like valid, real recordings.")
    else:
        print("ISSUES FOUND:")
        for env, issues in all_issues.items():
            print(f"\n  {env}:")
            for issue in issues:
                print(f"    - {issue}")

if __name__ == "__main__":
    main()
