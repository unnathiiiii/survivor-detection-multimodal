"""
analyze_thresholds.py

Analyzes val_predictions.csv to recommend confidence-routing thresholds
for realtime_infer.py, replacing the placeholder 0.3/0.7 values.

Usage (run from project root, same relative-path convention as clean_audio.py):
    python analyze_thresholds.py

Expects val_predictions.csv with columns:
    true_label, pred_label, confidence, correct
(adjust COLUMN NAMES below if yours differ)

Output:
    - Printed confidence stats overall and per true_label, split by correct/incorrect
    - Suggested LOW and HIGH threshold (global, and per-class)
    - Saves a plot: confidence_distributions.png
"""

import pandas as pd
import numpy as np

# ---- adjust if your column names differ ----
COL_TRUE = "true_label"
COL_PRED = "pred_label"
COL_CONF = "confidence"
COL_CORRECT = "correct"
CSV_PATH = "val_predictions.csv"
# ---------------------------------------------

def suggest_thresholds(conf_correct, conf_incorrect, label=""):
    """
    LOW threshold: below this, incorrect predictions dominate -> route to human.
    Pick the confidence percentile where incorrect preds are still common
    (e.g. 90th percentile of incorrect-conf, so 90% of wrong answers fall below it).

    HIGH threshold: above this, correct predictions dominate -> auto-accept.
    Pick the confidence percentile where correct preds are heavily concentrated
    (e.g. 25th percentile of correct-conf, so 75% of right answers clear it).
    """
    if len(conf_incorrect) == 0:
        low = float(np.percentile(conf_correct, 10))
    else:
        low = float(np.percentile(conf_incorrect, 90))

    if len(conf_correct) == 0:
        high = 0.9
    else:
        high = float(np.percentile(conf_correct, 25))

    if high < low:
        # bands collapsed / overlapping heavily -> fall back to midpoint spread
        mid = (low + high) / 2
        low, high = max(0.0, mid - 0.1), min(1.0, mid + 0.1)

    return round(low, 3), round(high, 3)


def main():
    df = pd.read_csv(CSV_PATH)
    df[COL_CORRECT] = df[COL_CORRECT].astype(bool)

    print("=" * 60)
    print("OVERALL CONFIDENCE STATS")
    print("=" * 60)
    correct_conf = df.loc[df[COL_CORRECT], COL_CONF]
    incorrect_conf = df.loc[~df[COL_CORRECT], COL_CONF]

    print(f"Correct   preds: n={len(correct_conf):5d}  "
          f"mean={correct_conf.mean():.3f}  median={correct_conf.median():.3f}  "
          f"p10={np.percentile(correct_conf,10):.3f}  p25={np.percentile(correct_conf,25):.3f}")
    print(f"Incorrect preds: n={len(incorrect_conf):5d}  "
          f"mean={incorrect_conf.mean():.3f}  median={incorrect_conf.median():.3f}  "
          f"p75={np.percentile(incorrect_conf,75):.3f}  p90={np.percentile(incorrect_conf,90):.3f}")

    global_low, global_high = suggest_thresholds(correct_conf, incorrect_conf)
    print(f"\n>>> SUGGESTED GLOBAL THRESHOLDS: LOW={global_low}  HIGH={global_high}")
    print("    (below LOW -> route to human; above HIGH -> auto-accept; between -> flag/review)")

    print("\n" + "=" * 60)
    print("PER-CLASS BREAKDOWN (true_label)")
    print("=" * 60)
    per_class = {}
    for label, group in df.groupby(COL_TRUE):
        c_conf = group.loc[group[COL_CORRECT], COL_CONF]
        i_conf = group.loc[~group[COL_CORRECT], COL_CONF]
        low, high = suggest_thresholds(c_conf, i_conf, label)
        per_class[label] = (low, high)
        n = len(group)
        acc = group[COL_CORRECT].mean()
        print(f"\n{label}  (n={n}, acc={acc:.3f})")
        print(f"  correct   conf: mean={c_conf.mean():.3f} median={c_conf.median():.3f}"
              f" p10={ (np.percentile(c_conf,10) if len(c_conf) else float('nan')):.3f}" if len(c_conf) else "  correct   conf: none")
        if len(i_conf):
            print(f"  incorrect conf: mean={i_conf.mean():.3f} median={i_conf.median():.3f}"
                  f" p90={np.percentile(i_conf,90):.3f}")
        else:
            print("  incorrect conf: none (0 misclassifications in val)")
        print(f"  -> suggested LOW={low}  HIGH={high}")

    print("\n" + "=" * 60)
    print("THRESHOLD TRADE-OFF SWEEP (global, all classes combined)")
    print("=" * 60)
    print("For each candidate HIGH threshold: what % of WRONG answers still")
    print("get auto-accepted (leak-through), and what % of RIGHT answers")
    print("clear the bar (retained).")
    print(f"{'HIGH':>6} | {'% incorrect leaking through (bad)':>34} | {'% correct auto-accepted (good)':>32}")
    for t in [0.80, 0.85, 0.90, 0.95, 0.964, 0.97, 0.98, 0.989, 0.995, 0.999]:
        leak = (incorrect_conf >= t).mean() * 100
        retained = (correct_conf >= t).mean() * 100
        print(f"{t:>6.3f} | {leak:>33.1f}% | {retained:>31.1f}%")

    print("\nSame sweep for LOW threshold: what % of RIGHT answers get needlessly")
    print("routed to a human (wasted review), and what % of WRONG answers get")
    print("correctly caught (good) by falling below it.")
    print(f"{'LOW':>6} | {'% correct needlessly routed (bad)':>34} | {'% incorrect caught (good)':>32}")
    for t in [0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.964]:
        wasted = (correct_conf < t).mean() * 100
        caught = (incorrect_conf < t).mean() * 100
        print(f"{t:>6.3f} | {wasted:>33.1f}% | {caught:>31.1f}%")

    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    print("The naive percentile thresholds below assume confidence cleanly separates")
    print("correct from incorrect. Check the leak-through sweep above first -- if wrong")
    print("answers still clear your HIGH threshold at a meaningful rate, the model's")
    print("confidence is not well-calibrated for full auto-accept at that class, and")
    print("you likely want a lower HIGH (accept more manual review) rather than trusting")
    print("the raw percentile number.")
    print("\nIf per-class thresholds vary a lot (especially crumbling, which has")
    print("only 24 val samples and may give noisy percentiles), prefer the GLOBAL")
    print("thresholds for the first live-mic pass, then revisit per-class once you")
    print("have more real-world confidence data from step 2 (live-mic test).")
    print(f"\nGlobal (naive percentile): LOW={global_low}, HIGH={global_high}")
    for label, (low, high) in per_class.items():
        print(f"{label:12s}: LOW={low}, HIGH={high}")

    # plot
    try:
        import matplotlib.pyplot as plt
        classes = df[COL_TRUE].unique()
        fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 4), sharey=True)
        if len(classes) == 1:
            axes = [axes]
        for ax, cls in zip(axes, classes):
            sub = df[df[COL_TRUE] == cls]
            ax.hist(sub.loc[sub[COL_CORRECT], COL_CONF], bins=15, alpha=0.6, label="correct", color="tab:green")
            ax.hist(sub.loc[~sub[COL_CORRECT], COL_CONF], bins=15, alpha=0.6, label="incorrect", color="tab:red")
            ax.axvline(global_low, color="gray", linestyle="--", linewidth=1)
            ax.axvline(global_high, color="gray", linestyle="--", linewidth=1)
            ax.set_title(cls)
            ax.set_xlabel("confidence")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("count")
        plt.tight_layout()
        plt.savefig("confidence_distributions.png", dpi=150)
        print("\nSaved plot: confidence_distributions.png")
    except ImportError:
        print("\n(matplotlib not installed -- skipping plot; `pip install matplotlib` to enable)")


if __name__ == "__main__":
    main()
