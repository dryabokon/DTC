# KIN experiments journal

Protocol: skill `kin-experiments`. One entry per version: hypothesis (written before the run), version and commit, shake run,
table, decision. F1 = to the end of the ground-truth track (as the Benchmark tab); mean / sd / worst over 32 runs per video
(4 start frames x 8 clicks). Dev = `small/` (3 videos). Holdouts are spent (used once, 2026-11-27).

Decision rule (fixed 2026-11-27): accepted if on every dev video the worst case is not lower by more than 0.02 and the spread
is not higher, and the mean is higher on most videos.

---

## E1 - KIN1: blobs + motion profiles, hand-made choice (2026-11-27)

- Hypothesis: on small objects among look-alikes, the motion profile (speed + turn) of all candidate tracks picks the target
  better than appearance (NANO / VIT / NCCM).
- Version: `KIN1` (hand rules: speed + turn distance to the target's profile, abstain on ties). Commit 621a3ba.
- Result: synth 0.99 (NANO / VIT / NCCM 0.07 on crossings: they jump at the first crossing, bench 0016). Real held-out ITC
  videos after the fixes (HUD crop, peaks near the target kept, overlay filter, no-profile fallback): pooled F1 0.34 over 27
  videos (`runs/kin_eval/truncated.log`); the target is among the candidates in 83 % of frames but held in 26 % -> the choice
  is the bottleneck.
- Shake (runs/kin_eval/robust_kin1.json, pre-`dtc shake`):

| video | mean | sd | worst | best | by start +0/10/20/30 |
|---|---|---|---|---|---|
| small_01 | 0.808 | 0.023 | 0.767 | 0.889 | 0.80 / 0.80 / 0.81 / 0.83 |
| small_02 | 0.650 | 0.190 | 0.349 | 0.886 | 0.81 / 0.53 / 0.80 / 0.47 |
| small_03 | 0.928 | 0.020 | 0.874 | 0.946 | 0.91 / 0.94 / 0.93 / 0.94 |

- Decision: baseline. small_02 is unstable by start frame (one early decision rules hundreds of frames).

## E2 - KIN2: learned choice of the target (2026-11-27)

- Hypothesis: a classifier on candidate-vs-target features (brightness / size ratio, speed / turn / straightness difference,
  position continuity) chooses better than the hand rules (oracle check: top-1 at decision moments 0.86-0.90).
- Version: `KIN2` = KIN1 + `models/kin_select.joblib` (trained on synth + dev-small + train-other; reference aged 0-6 s;
  probation 2 s after a pick; signal loss needs a lost frame correlation). Thresholds from a dev sweep. Commit 621a3ba.
- Holdouts (one run): small targets pooled F1 0.607 -> 0.680 (better on 4 of 5); other targets 0.256 -> 0.309.
- Shake (runs/kin_eval/robust_kin2.json):

| video | mean | sd | worst | best | by start +0/10/20/30 |
|---|---|---|---|---|---|
| small_01 | 0.836 | 0.023 | 0.777 | 0.890 | 0.85 / 0.83 / 0.84 / 0.82 |
| small_02 | 0.654 | 0.150 | 0.368 | 0.876 | 0.50 / 0.62 / 0.72 / 0.78 |
| small_03 | 0.716 | 0.122 | 0.551 | 0.954 | 0.73 / 0.65 / 0.83 / 0.66 |

- Decision vs KIN1: NOT accepted by the rule (small_03: worst 0.551 vs 0.874, sd 0.122 vs 0.020). Better on small_01, equal on
  small_02. Both kept; next hypotheses below.

## E3 - KIN3: KIN1 whose motion profile is not starved (2026-11-27)

- Diagnosis (KIN1, small_02, exact click, laptop): GT has no box 208-258 (flash, camera re-pointed); after it a look-alike of
  the same brightness flies near the target. Re-acquisition uses the target's motion profile only if it was learnt (24
  clean frames), but it learnt in 11-26 of ~200 frames: the target track missed (34-74), a weak partner < 10 px made it a
  "crossing" (16-74), probation after a pick (48-110). Only start +0 had a profile (frame 193); the others fell back to
  brightness + place = a coin flip (F1 by start 0.875 / 0.495 / 0.856 / 0.391).
- Hypothesis: learning the profile also when (a) the target missed 1-2 frames, (b) the only partners closer than CLOSE_PX are
  weaker than 0.6 x the target, (c) 24 frames after a pick instead of 48 (switching probation unchanged), gives a profile
  before frame 208 on every start, so on small_02 the worst F1 rises above 0.349 and the sd falls below 0.190, while
  small_01 / small_03 stay within the rule.
- Version: `KIN3` = KIN1 + those three learning conditions (hand rules, no selector).

## Next (not run yet)

- E4: abstain rule - the true candidate missing for one frame must not let its rival win the margin (start +30, frame 392).

- E3: box size from the measured blob, not from the click (the click size sets the search radius; 80 % clicks were best on
  all three videos for KIN2).
- E4: selector trained also on short references (4-24 points): the first seconds after a click.
- E5: anchor reference = the target at the click, besides the last 2 s (a wrong pick must not repaint the profile).
- E6: keep 2-3 hypotheses in the first seconds when look-alikes are near (delayed commitment).
