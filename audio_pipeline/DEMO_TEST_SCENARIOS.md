# Audio branch — demo/test scenario matrix

Purpose: walk through every realistic use case before the demo, not just
overall test-set accuracy. Overall accuracy hides exactly the failure modes
that matter most in a survivor-detection context (e.g. missing a real human
because it got smoothed away, or false-triggering on machinery every time).

Fill in the **Status** column as you actually run each scenario. Add new rows
if testing surfaces a scenario not listed here.

## How to test each row
Play/record the described sound at the mic (or feed a `.wav` through
`realtime_infer.py`'s window pipeline directly), and check:
1. Does `raw_label` match the expected class?
2. Does `smoothed_label` stabilize (not flicker between two classes)?
3. Does `decision` land in the right band (auto_accept / auto_reject /
   route_to_operator)?

| # | Scenario | Expected result | Known gap / risk | Patch / fix already designed | Status |
|---|----------|------------------|-------------------|-------------------------------|--------|
| 1 | Clean, close human scream | `human`, high confidence, auto_accept | None expected — closest to training data | — | |
| 2 | Muffled/distant human voice (through wall or rubble) | `human`, moderate-to-high confidence | Domain mismatch: original human clips (Nonspeech7k, scream data) are all clean close-mic recordings | Distance/muffling augmentation in `clean_audio.py` (lowpass + gain reduction + reverb, 3 levels) applied to human class specifically to close this gap | |
| 3 | Close machinery (drilling/jackhammer/engine idling) | `machinery`, high confidence, auto_reject (i.e. correctly identified as not human) | None expected — UrbanSound8K gives strong close-range coverage | — | |
| 4 | **Distant/quiet machinery hum** | `machinery`, not misread as `human` | This is the hardest case in the whole system: quiet + low-frequency machinery can resemble muffled human on raw amplitude/frequency alone | Distance augmentation applied to machinery too (not just human) + periodicity engineered feature (machinery is rhythmic, human vocalizations aren't) — this is the single most important test row | |
| 5 | Siren, close and moving away | `siren`, auto_reject | Distinctive periodic pitch-sweep should make this one of the easier classes | Periodicity feature + distance augmentation covers moving-away case | |
| 6 | Crumbling / structural collapse sound | `crumbling` | Smallest class by far — no large ready-made source dataset exists, sourced manually via Freesound | Augmentation multiplies whatever base clips exist across 3 distance variants; if accuracy on this class is still poor at demo time, say so directly rather than overstating it — this is a documented, known limitation, not a bug | |
| 7 | Human + machinery simultaneously (e.g. drilling near a trapped survivor) | Model should lean `human` if voice is audible at all, or at minimum route to operator rather than confidently auto_reject | Training data has no simultaneous overlaid examples of this — each class was trained on isolated clips | Not yet solved — see "Open gap" note below | |
| 8 | Ambient silence / background room noise only | Low confidence across all classes, ideally auto_reject or route_to_operator, never a confident false human/machinery label | Model has no explicit "nothing" class | Not yet solved — see "Open gap" note below | |
| 9 | Sudden loud transient (single bang, not sustained) | Should not be auto-classified as sustained machinery; borderline crumbling vs. one-off noise | Onset-strength feature should catch the transient shape, but only one example class (crumbling) currently represents "sudden" events | Onset-strength feature in engineered feature set targets exactly this; monitor row 6 alongside this one | |
| 10 | Recording where the window boundary cuts a scream in half (starts or ends mid-event) | Still classified `human`, not degraded to a different class | Real sliding windows constantly catch partial events; original source clips are all complete events | Random-crop augmentation in `clean_audio.py` (2 crops per file, random start point) trains the model on partial events directly | |
| 11 | Operator has flagged a known nearby machinery source (noise-profile capture active) | Human sounds under that machinery become easier to detect after subtraction | Noise-profile subtraction assumes a *continuous* stream to subtract from — doesn't help with isolated pre-recorded clips | `capture_noise_profile()` in `realtime_infer.py`; confirm this is tested against a live/streaming setup, not static files | |
| 12 | Prediction flickers between two classes across consecutive 1-second windows | Smoothed output should stabilize to one label within ~`SMOOTHING_WINDOWS` seconds | Single-window jitter is expected and is exactly what smoothing exists to fix | Confidence-weighted average over last 5 windows in `_smooth_and_route()` | |
| 13 | Borderline confidence case (neither confidently human nor confidently machinery) | Routed to `route_to_operator`, not silently auto-accepted or auto-rejected | Thresholds (0.3/0.7) are currently placeholders, not tuned to real data | Re-run thresholds against `val_predictions.csv` after training completes — do this before the demo, not with the placeholder values | |

## Open gaps not yet designed around (flag honestly at demo time)

- **Row 7 (overlapping human + machinery):** no training data currently represents two classes co-occurring in the same clip. If this matters for the demo, the cheapest fix is synthetic mixing — overlay a human clip and a machinery clip at varying volume ratios during augmentation, similar to how UrbanSound8K researchers have built multi-label variants of their own dataset. Not implemented yet; flag as future work if asked.
- **Row 8 (no explicit "nothing/silence" class):** the model currently has to pick one of four classes even on pure silence, which risks a confident wrong answer on empty audio. Cheapest fix: add a 5th class trained on ambient/room-tone/silence clips (easy to source — just record empty rooms), so "nothing interesting is happening" becomes a real prediction option rather than an artifact of low confidence on the other four.

## Threshold tuning reminder

Before the demo, replace `AUTO_ACCEPT_THRESHOLD` / `AUTO_REJECT_THRESHOLD` in
`realtime_infer.py` with real values derived from `val_predictions.csv`
(sort by confidence, look at where `correct` starts/stops being reliable) —
the 0.7/0.3 defaults are placeholders from the original dashboard design
discussion, not measured numbers.
