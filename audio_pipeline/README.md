# Audio branch — human / machinery / siren / crumbling

## Setup (Windows / PowerShell)

```powershell
pip install -r requirements.txt --break-system-packages
```

## Data layout expected before running anything

```
data/raw/audio/
    screaming/                      (existing)
    scream_binary/                  (existing)
    nonspeech7k/
        train/{breath,cough,crying,laughing,screaming,sneezing,yawn}/*.wav
        test/{...same classes...}/*.wav
    urbansound8k/
        UrbanSound8K.csv
        fold1/ ... fold10/*.wav
    crumbling/                       *.wav  (Freesound pulls, flat folder)
```

Any class folder that doesn't exist yet is skipped with a `[WARN]` rather
than crashing the script — you can run this incrementally as you source
more data (e.g. before UrbanSound8K or crumbling clips are downloaded).

## Run order

```powershell
python clean_audio.py              # builds data/processed/audio/{train,val,test}
python train_audio_classifier.py    # trains audio_model.h5 + label_encoder.json
python realtime_infer.py            # live mic demo, loads the trained model
```

## Before the demo

1. Open `val_predictions.csv` (produced by `train_audio_classifier.py`) and
   pick real `AUTO_ACCEPT_THRESHOLD` / `AUTO_REJECT_THRESHOLD` values —
   the 0.7/0.3 defaults in `realtime_infer.py` are placeholders.
2. Walk through every row in `DEMO_TEST_SCENARIOS.md` and fill in the
   Status column — especially row 4 (distant machinery vs. muffled human),
   which is the hardest and most important case in the whole system.
3. Note the two open gaps at the bottom of that file (overlapping
   human+machinery, no explicit silence class) so you can speak to them
   directly if asked, rather than being caught off guard.

## Notes on what's NOT yet done

- Crumbling class will likely remain your thinnest class — this is expected
  and documented, not an oversight (see handoff notes / REPORT_NOTES.md).
- Synthetic overlay augmentation (human + machinery mixed in one clip) is
  designed conceptually but not implemented — see "Open gaps" in
  `DEMO_TEST_SCENARIOS.md`.
- No explicit silence/ambient class yet.
