# Thermal and Audio Detection System

Detects people in thermal images and classifies surrounding sounds using deep learning.

## Components
- **Thermal:** YOLO-based person detection, using the FLIR ADAS v2 dataset
- **Audio:** CNN on log-mel spectrograms plus 5 extra audio features, classifying
  `human`, `machinery`, `siren`, `crumbling` and `ambient`

## Audio results (test set, 11,922 clips)

Accuracy: **92.9%**, macro F1: **0.78**

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| human | 0.95 | 0.97 | 0.96 | 7605 |
| machinery | 0.93 | 0.96 | 0.94 | 2523 |
| siren | 0.91 | 0.95 | 0.93 | 822 |
| ambient | 0.76 | 0.53 | 0.62 | 924 |
| crumbling | 0.83 | 0.31 | 0.45 | 48 |

![Training curves](training_curves.png)

## Limitations
- `crumbling` has very little data (159 training clips), so most of it is missed.
- About 36% of `ambient` test clips are predicted as `human`.
- Overlapping sounds (such as a voice over machinery) are not handled yet.

## Setup
Datasets and trained model files are not included.

```bash
pip install -r audio_pipeline/requirements.txt
python audio_pipeline/clean_audio.py
python audio_pipeline/train_audio_classifier.py
python audio_pipeline/realtime_infer.py
```
