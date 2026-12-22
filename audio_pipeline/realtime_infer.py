"""
realtime_infer.py
Real-time inference over a continuous microphone stream. The model itself
never sees "continuous audio" -- it only ever sees fixed-length windows,
exactly like training. This script's job is entirely about slicing the live
stream into those windows, smoothing the resulting prediction sequence, and
routing uncertain windows to a human operator.

Pipeline per second of audio:
    live stream -> [operator noise removal, if active] -> extract latest
    3s window -> feature extraction (same function as training) -> model
    predict -> append to smoothing buffer -> confidence-weighted aggregate
    over last N predictions -> confidence routing -> log / dashboard hook

CONFIDENCE ROUTING BANDS
Thresholds tuned from val_predictions.csv (see analyze_thresholds.py):
AUTO_ACCEPT_THRESHOLD=0.99, AUTO_REJECT_THRESHOLD=0.90. Confidence is not
well-calibrated for the crumbling class (its wrong predictions are often
just as confident as its right ones), so CLASS_OVERRIDE forces operator
review for crumbling regardless of confidence, and prevents auto_reject
(silent discard) for both crumbling and human -- missing a real detection
is worse than an extra operator review for those two classes.
"""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import tensorflow as tf

from clean_audio import SR, WINDOW_SAMPLES, extract_features, N_MELS

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False
    print("[WARN] noisereduce not installed -- operator noise removal disabled. "
          "pip install noisereduce --break-system-packages")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HOP_SEC = 1.0
SMOOTHING_WINDOWS = 5          # how many recent predictions to aggregate

# Tuned from val_predictions.csv (see analyze_thresholds.py), 2026-07.
# NOTE: confidence is NOT well-calibrated on this model -- even at
# AUTO_ACCEPT_THRESHOLD=0.99, ~6% of wrong predictions still leak through as
# "confident," and crumbling is the worst offender (its incorrect predictions
# had median confidence 1.000, as high as its correct ones). So crumbling
# never gets auto-accepted or auto-rejected on confidence alone -- see
# CLASS_OVERRIDE below, applied in _smooth_and_route.
AUTO_ACCEPT_THRESHOLD = 0.99   # >= this: auto_accept
AUTO_REJECT_THRESHOLD = 0.90   # <  this: auto_reject (window discarded, no operator sees it)

# Safety override: auto_reject silently discards a window with no operator
# ever seeing it. For these classes, missing a real detection is the costly
# failure mode, so they never get silently discarded -- low confidence still
# routes to the operator instead. never_auto_accept additionally forces
# operator review even at high confidence, for classes where confidence
# isn't trustworthy yet (currently just crumbling).
CLASS_OVERRIDE = {
    "crumbling": {"never_auto_reject": True, "never_auto_accept": True},
    "human": {"never_auto_reject": True, "never_auto_accept": False},
}

MODEL_PATH = "audio_model.h5"
LABELS_PATH = "label_encoder.json"


class RealtimeAudioMonitor:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABELS_PATH) as f:
            self.idx_to_label = {int(k): v for k, v in json.load(f).items()}

        # ring buffer holding a bit more than one window so we always have
        # a fresh WINDOW_SAMPLES chunk available
        self.buffer = np.zeros(WINDOW_SAMPLES + int(SR * 2), dtype=np.float32)
        self.buffer_pos = 0

        self.noise_profile = None
        self.recent_predictions = deque(maxlen=SMOOTHING_WINDOWS)

    # -- operator control: call this while known machinery is running nearby --
    def capture_noise_profile(self, duration_sec=2.0):
        print(f"Capturing {duration_sec}s noise profile...")
        sample = sd.rec(int(duration_sec * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        self.noise_profile = sample.flatten()
        print("Noise profile captured. Ongoing subtraction is now active.")

    def clear_noise_profile(self):
        self.noise_profile = None
        print("Noise profile cleared.")

    # -- audio callback: append incoming samples to the ring buffer --
    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[stream status] {status}")
        chunk = indata[:, 0]
        n = len(chunk)
        if self.buffer_pos + n <= len(self.buffer):
            self.buffer[self.buffer_pos:self.buffer_pos + n] = chunk
            self.buffer_pos += n
        else:
            # wrap: shift buffer left, drop oldest samples
            overflow = self.buffer_pos + n - len(self.buffer)
            self.buffer[:-n] = self.buffer[n:]
            self.buffer[-n:] = chunk
            self.buffer_pos = len(self.buffer)

    def _latest_window(self):
        end = self.buffer_pos
        start = max(0, end - WINDOW_SAMPLES)
        window = self.buffer[start:end]
        if len(window) < WINDOW_SAMPLES:
            window = np.pad(window, (WINDOW_SAMPLES - len(window), 0))
        return window.copy()

    def _process_window(self, window):
        if self.noise_profile is not None and NOISEREDUCE_AVAILABLE:
            window = nr.reduce_noise(y=window, sr=SR, y_noise=self.noise_profile)

        logmel, feats = extract_features(window, sr=SR)
        logmel_in = logmel[np.newaxis, :, :, np.newaxis]
        feats_in = feats[np.newaxis, :]

        probs = self.model.predict({"logmel": logmel_in, "feats": feats_in}, verbose=0)[0]
        pred_idx = probs.argmax()
        return self.idx_to_label[pred_idx], float(probs[pred_idx]), probs

    def _smooth_and_route(self, label, confidence, probs):
        self.recent_predictions.append(probs)
        avg_probs = np.mean(self.recent_predictions, axis=0)
        smoothed_idx = avg_probs.argmax()
        smoothed_label = self.idx_to_label[smoothed_idx]
        smoothed_conf = float(avg_probs[smoothed_idx])

        if smoothed_conf >= AUTO_ACCEPT_THRESHOLD:
            decision = "auto_accept"
        elif smoothed_conf <= AUTO_REJECT_THRESHOLD:
            decision = "auto_reject"
        else:
            decision = "route_to_operator"

        override = CLASS_OVERRIDE.get(smoothed_label, {})
        if decision == "auto_reject" and override.get("never_auto_reject"):
            decision = "route_to_operator"
        if decision == "auto_accept" and override.get("never_auto_accept"):
            decision = "route_to_operator"

        return {
            "raw_label": label,
            "raw_confidence": round(confidence, 3),
            "smoothed_label": smoothed_label,
            "smoothed_confidence": round(smoothed_conf, 3),
            "decision": decision,
        }

    def run(self, duration_sec=None):
        print("Starting real-time audio monitor. Ctrl+C to stop.")
        stream = sd.InputStream(samplerate=SR, channels=1, callback=self._audio_callback)
        with stream:
            start_time = time.time()
            try:
                while duration_sec is None or (time.time() - start_time) < duration_sec:
                    time.sleep(HOP_SEC)
                    window = self._latest_window()
                    label, confidence, probs = self._process_window(window)
                    result = self._smooth_and_route(label, confidence, probs)
                    print(result)
                    # TODO: hook result into your dashboard / logging here
            except KeyboardInterrupt:
                print("Stopped.")


if __name__ == "__main__":
    monitor = RealtimeAudioMonitor()
    # Example operator flow:
    # monitor.capture_noise_profile(duration_sec=2.0)   # call when machinery is known-running
    monitor.run()
