"""
train_audio_classifier.py
Trains the audio classifier (human / machinery / siren / crumbling / ambient)
on the dataset produced by clean_audio.py. Class list is read dynamically
from the processed data, so this now trains 5 classes without any hardcoded
change -- as long as clean_audio.py has been (re)run with ambient wired in.

Architecture: a small CNN branch reads the log-mel spectrogram (spatial
patterns -- pitch/harmonic structure over time), a small dense branch reads
the 5 engineered features (energy, zero-crossing rate, onset strength,
periodicity), and the two are concatenated before the final softmax. This
lets the model use both the "shape" of the sound and the hand-picked signals
(periodicity in particular is what should help separate rhythmic machinery
from human sounds in the quiet/low-frequency band).

CLASS WEIGHTING -- effective number of samples, not naive inverse-frequency
crumbling is currently your smallest class by a wide margin (159 train
samples vs. tens of thousands for human/machinery). Naive "balanced"
weighting (sklearn's compute_class_weight) is pure inverse-frequency, which
at this ratio (~200:1) can overweight the rare class enough to destabilize
training -- the loss ends up dominated by a handful of repeated crumbling
examples, which risks the model memorizing those specific clips rather than
learning the class. Effective-number weighting (Cui et al. 2019,
"Class-Balanced Loss Based on Effective Number of Samples") accounts for
the diminishing marginal value of additional samples in a class, producing
noticeably gentler weights at extreme imbalance ratios than raw inverse
frequency, while still correcting for imbalance.

EVALUATION -- per-class precision/recall/F1 + confusion matrix, not just
accuracy. With a class this imbalanced, accuracy alone can look fine while
the model rarely predicts crumbling at all.

Output:
    audio_model.h5              trained model
    label_encoder.json          index -> class name mapping
    val_predictions.csv         per-sample val set predictions + confidence,
                                 use this with analyze_thresholds.py to tune
                                 the routing bands against real numbers
    training_curves.png         train vs. val loss/accuracy per epoch --
                                 check this for the overfitting signature
                                 (val loss rising while train loss keeps
                                 dropping), especially watch where the
                                 EarlyStopping restore point landed
    classification_report.txt   per-class precision/recall/F1 + confusion
                                 matrix on both val and test sets
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models

DATA_ROOT = Path("data/processed/audio")
N_MELS = 64
# T (time frames) depends on your librosa hop_length default at 3s/16kHz --
# this gets set dynamically from the first loaded sample below.

# Effective-number class weighting hyperparameter. beta close to 1 leans
# more heavily toward correcting imbalance; 0.999 is the value used in the
# original paper's experiments and a reasonable default here.
EFFECTIVE_NUM_BETA = 0.999


def load_split(split):
    logmels, feats, labels = [], [], []
    split_dir = DATA_ROOT / split
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for f in class_dir.glob("*.npz"):
            data = np.load(f, allow_pickle=True)
            logmels.append(data["logmel"])
            feats.append(data["feats"])
            labels.append(str(data["label"]))
    return logmels, np.array(feats), labels


def effective_number_class_weights(y_train, n_classes, beta=EFFECTIVE_NUM_BETA):
    """Class-Balanced Loss weighting (Cui et al. 2019). For each class,
    weight ~ (1 - beta) / (1 - beta^n_samples), then normalized so weights
    average to 1 across classes (keeps the overall loss scale comparable
    to unweighted training)."""
    counts = np.bincount(y_train, minlength=n_classes)
    counts = np.maximum(counts, 1)  # guard against a class with 0 samples
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.mean()  # normalize to average 1.0
    return counts, weights


def prep_logmel(logmel_list, n_mels=N_MELS):
    max_t = max(x.shape[1] for x in logmel_list)
    out = np.zeros((len(logmel_list), n_mels, max_t, 1), dtype=np.float32)
    for i, x in enumerate(logmel_list):
        t = x.shape[1]
        out[i, :, :t, 0] = x
    return out, max_t


def repad(arr, target_t, n_mels=N_MELS):
    if arr.shape[2] == target_t:
        return arr
    out = np.zeros((arr.shape[0], n_mels, target_t, 1), dtype=np.float32)
    t = min(arr.shape[2], target_t)
    out[:, :, :t, :] = arr[:, :, :t, :]
    return out


def plot_training_curves(history, out_path="training_curves.png"):
    """Saves train vs val loss and accuracy per epoch. This is the main
    tool for spotting overfitting: if val loss starts climbing while train
    loss keeps falling, that's the overfit signature -- check where that
    happens relative to the EarlyStopping restore point printed below."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy per epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved training curves to {out_path} -- check for the "
          "val-loss-rises-while-train-loss-falls overfitting signature.")


def evaluate_and_report(model, X_mel, feats, y_true, idx_to_label, split_name, report_lines):
    probs = model.predict({"logmel": X_mel, "feats": feats})
    pred_idx = probs.argmax(axis=1)

    labels_sorted = [idx_to_label[i] for i in range(len(idx_to_label))]
    y_true_named = [idx_to_label[i] for i in y_true]
    y_pred_named = [idx_to_label[i] for i in pred_idx]

    report = classification_report(y_true_named, y_pred_named, labels=labels_sorted,
                                    zero_division=0)
    cm = confusion_matrix(y_true_named, y_pred_named, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels_sorted],
                          columns=[f"pred_{l}" for l in labels_sorted])

    print(f"\n=== {split_name} classification report ===")
    print(report)
    print(f"=== {split_name} confusion matrix ===")
    print(cm_df)

    report_lines.append(f"=== {split_name} classification report ===\n{report}\n")
    report_lines.append(f"=== {split_name} confusion matrix ===\n{cm_df.to_string()}\n")

    return probs, pred_idx


def main():
    print("Loading train/val/test splits (this reads every .npz -- expect a pause)...")
    train_logmel, train_feats, train_labels = load_split("train")
    val_logmel, val_feats, val_labels = load_split("val")
    test_logmel, test_feats, test_labels = load_split("test")

    if not train_logmel:
        print("[ERROR] No training data found -- run clean_audio.py first.")
        return

    classes = sorted(set(train_labels))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_label = {i: c for c, i in label_to_idx.items()}
    print(f"Classes ({len(classes)}): {classes}")

    X_train_mel, T = prep_logmel(train_logmel)
    X_val_mel, _ = prep_logmel(val_logmel)
    X_test_mel, _ = prep_logmel(test_logmel)

    X_val_mel = repad(X_val_mel, T)
    X_test_mel = repad(X_test_mel, T)

    y_train = np.array([label_to_idx[l] for l in train_labels])
    y_val = np.array([label_to_idx[l] for l in val_labels])
    y_test = np.array([label_to_idx[l] for l in test_labels])

    counts, weights_arr = effective_number_class_weights(y_train, len(classes))
    class_weights = {i: float(w) for i, w in enumerate(weights_arr)}
    print("\nClass counts and effective-number weights:")
    for i, c in enumerate(classes):
        print(f"  {c:12s} count={counts[i]:6d}  weight={weights_arr[i]:.3f}")

    # --- model ---
    mel_input = layers.Input(shape=(N_MELS, T, 1), name="logmel")
    x = layers.Conv2D(16, 3, activation="relu", padding="same")(mel_input)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)

    feat_input = layers.Input(shape=(5,), name="feats")
    f = layers.Dense(16, activation="relu")(feat_input)

    combined = layers.Concatenate()([x, f])
    combined = layers.Dense(32, activation="relu")(combined)
    combined = layers.Dropout(0.3)(combined)
    output = layers.Dense(len(classes), activation="softmax")(combined)

    model = models.Model(inputs=[mel_input, feat_input], outputs=output)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        {"logmel": X_train_mel, "feats": train_feats}, y_train,
        validation_data=({"logmel": X_val_mel, "feats": val_feats}, y_val),
        epochs=30,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stop],
    )

    if early_stop.stopped_epoch > 0:
        best_epoch = early_stop.stopped_epoch - early_stop.patience
        print(f"\nEarlyStopping triggered at epoch {early_stop.stopped_epoch}, "
              f"restored weights from epoch {best_epoch} (best val_loss). "
              "Check training_curves.png around that point.")
    else:
        print("\nTraining ran the full 30 epochs without triggering EarlyStopping -- "
              "check training_curves.png to confirm val_loss was still improving "
              "at the end, or consider raising epochs if it looks like it hadn't "
              "plateaued yet.")

    plot_training_curves(history)

    test_loss, test_acc = model.evaluate({"logmel": X_test_mel, "feats": test_feats}, y_test)
    print(f"\nTest accuracy: {test_acc:.3f}  (see classification_report.txt for the "
          "per-class breakdown -- accuracy alone is not reliable given the "
          "class imbalance)")

    report_lines = []
    val_probs, val_pred_idx = evaluate_and_report(model, X_val_mel, val_feats, y_val,
                                                    idx_to_label, "VAL", report_lines)
    evaluate_and_report(model, X_test_mel, test_feats, y_test, idx_to_label, "TEST", report_lines)

    with open("classification_report.txt", "w") as f:
        f.writelines(report_lines)
    print("\nSaved: classification_report.txt")

    model.save("audio_model.h5")
    with open("label_encoder.json", "w") as f:
        json.dump(idx_to_label, f, indent=2)

    # save val predictions + confidence for tuning routing bands in
    # analyze_thresholds.py / realtime_infer.py
    val_confidence = val_probs.max(axis=1)
    pd.DataFrame({
        "true_label": [idx_to_label[i] for i in y_val],
        "pred_label": [idx_to_label[i] for i in val_pred_idx],
        "confidence": val_confidence,
        "correct": val_pred_idx == y_val,
    }).to_csv("val_predictions.csv", index=False)

    print("\nSaved: audio_model.h5, label_encoder.json, val_predictions.csv, "
          "training_curves.png, classification_report.txt")
    print("Next: re-run analyze_thresholds.py against the new val_predictions.csv "
          "to re-tune AUTO_ACCEPT_THRESHOLD / AUTO_REJECT_THRESHOLD / CLASS_OVERRIDE "
          "in realtime_infer.py for 5 classes.")


if __name__ == "__main__":
    main()
