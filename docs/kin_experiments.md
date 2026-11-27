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
- Version: `KIN3` = KIN1 + those three learning conditions (hand rules, no selector). Commit b83220d. Profile now ready
  before frame 208 on all 4 exact-click starts (118-183).
- Shake runs/shake/0003 (KIN1 + KIN3 together, laptop; the random click now seeded by crc32, commit 3c693bb):

| video | KIN1 mean / sd / worst | KIN3 mean / sd / worst | KIN1 by start +0/10/20/30 | KIN3 by start |
|---|---|---|---|---|
| small_01 | 0.811 / 0.027 / 0.767 | 0.807 / 0.027 / 0.741 | 0.82 / 0.79 / 0.81 / 0.83 | 0.81 / 0.80 / 0.80 / 0.82 |
| small_02 | 0.648 / 0.199 / 0.349 | 0.677 / 0.156 / 0.412 | 0.81 / 0.49 / 0.85 / 0.45 | 0.72 / 0.47 / 0.73 / 0.80 |
| small_03 | 0.931 / 0.016 / 0.887 | 0.934 / 0.024 / 0.849 | 0.92 / 0.93 / 0.94 / 0.94 | 0.93 / 0.94 / 0.94 / 0.93 |

- Decision: NOT accepted (worst lower by 0.026 on small_01 and 0.038 on small_03, sd higher on small_03). small_02 improved
  (mean +0.03, worst +0.06, sd -0.04, start +30 0.45 -> 0.80) but start +10 stays ~0.47 and +0/+20 dropped: a ready
  profile is not enough - after the gap the look-alike moves like the target. KIN3 small_02 by click: size 80 % 0.50,
  120 % 0.77, every shifted click = exact (position is absorbed by the blob, the box size is not) -> E5 below.

## E4 - KIN4: search radii from the measured blob, not from the click size (2026-11-27)

- Why: every search radius of KIN1 scales with the click box (focus zone for weak peaks NEAR_R x size, the reach after a
  loss 3 x size). The hit test is by centre distance, so the box itself hardly matters, but the radii do: KIN1 shake 0003 by
  click size 80 % / exact / 120 %: small_02 0.643 / 0.654 / 0.677, small_03 0.899 / 0.938 / 0.927 (KIN3 small_02 0.50 / 0.69 / 0.77).
  The GT side / blob diameter ratio differs per video (small_01 2.0, small_02 1.3, small_03 3.1), so GT is no reference.
- Hypothesis: radius scale S = clip(2.5 x blob diameter at the click, 12, 24) px, the same for every click size, removes the
  dependence on the click size: the size-80 % / 120 % columns equal the exact one, sd falls on every dev video, worst on
  small_02 rises above 0.349 and on small_03 stays >= 0.867 (rule).
- Version: `KIN4` = KIN1 + `size_from_blob` (KIN3 not accepted, so the base is KIN1). Baseline = KIN1 in runs/shake/0003 (not re-run). Commit 473cc26.
  S measured: small_01 12.0-12.9, small_02 19.3-20.5, small_03 12.0-13.5 px (exact clicks: 12, 10, 14).
- Shake runs/shake/0005 (KIN4 only; same clicks as 0003):

| video | KIN1 mean / sd / worst | KIN4 mean / sd / worst | KIN1 by start +0/10/20/30 | KIN4 by start |
|---|---|---|---|---|
| small_01 | 0.811 / 0.027 / 0.767 | 0.824 / 0.045 / 0.767 | 0.82 / 0.79 / 0.81 / 0.83 | 0.82 / 0.77 / 0.82 / 0.89 |
| small_02 | 0.648 / 0.199 / 0.349 | 0.611 / 0.122 / 0.431 | 0.81 / 0.49 / 0.85 / 0.45 | 0.75 / 0.43 / 0.57 / 0.69 |
| small_03 | 0.931 / 0.016 / 0.887 | 0.886 / 0.009 / 0.877 | 0.92 / 0.93 / 0.94 / 0.94 | 0.88 / 0.90 / 0.88 / 0.89 |

- Decision: NOT accepted (sd higher on small_01; mean lower on small_02 and small_03). What worked: KIN4 is fully
  click-invariant (all 8 click columns equal on every video) - the remaining spread is the start frame alone. What did not:
  the level of S. small_03 got S 12-13 < its click 14 (like the 80 % clicks of KIN1, 0.899) and lost 0.045; small_02 got
  S ~20 (2 x its click) and lost the +20 start. The scale 2.5 x diameter is wrong for both: the radius should not follow
  the blob diameter this way. Possible next: S fixed in px, or S from the click but clipped to a floor.

## E5 - KIN5: the choice also compares brightness and blob size (2026-11-27)

- Why: feature check (oracle reference, 23 real videos, boosting, out-of-video): top-1 at decision moments with motion only
  0.73, brightness + size only 0.85, all 0.88 (look-alike near: 0.78 / 0.79 / 0.83); without position 0.84. KIN1 chooses
  by motion only (speed + turn). Only 5 decision moments after a >= 1 s gap in the data: that case cannot be judged there.
- Hypothesis: adding (log brightness ratio / 0.35)^2 + (log blob-size ratio / 0.35)^2 vs the target to KIN1's profile
  distance raises the mean on most dev videos with worst / sd within the rule (small_02 worst above 0.349).
- Version: `KIN5` = KIN1 + `look` (reference: brightness amp_ref as before, blob diameter measured at the click, both
  updated while the profile learns). Baseline = KIN1 in runs/shake/0003 (not re-run). Commit 3ce9bd6.
- Shake runs/shake/0007 (KIN5 only; same clicks as 0003):

| video | KIN1 mean / sd / worst | KIN5 mean / sd / worst | KIN1 by start +0/10/20/30 | KIN5 by start |
|---|---|---|---|---|
| small_01 | 0.811 / 0.027 / 0.767 | 0.843 / 0.023 / 0.786 | 0.82 / 0.79 / 0.81 / 0.83 | 0.86 / 0.85 / 0.81 / 0.84 |
| small_02 | 0.648 / 0.199 / 0.349 | 0.685 / 0.190 / 0.408 | 0.81 / 0.49 / 0.84 / 0.45 | 0.83 / 0.51 / 0.87 / 0.54 |
| small_03 | 0.931 / 0.016 / 0.887 | 0.788 / 0.031 / 0.658 | 0.92 / 0.93 / 0.94 / 0.94 | 0.79 / 0.79 / 0.79 / 0.78 |

- Decision: NOT accepted (small_03 worst -0.229, sd up). small_01 and small_02 better on mean, sd and worst. The small_03
  loss is the same at every start (0.79): systematic, not luck - likely the launch target changes brightness / size as it
  flies away, and a fixed-tolerance look term penalises the target itself (to check before a KIN6).
- Side check (2026-11-27): a classifier trained on small_02 alone, tested on small_01 / small_03: top-1 0.64 / 0.69 vs
  0.57 / 0.75 when trained on 23 other videos; 14-16 decision moments per video (+-0.12): with three characteristic
  videos the choice cannot be learnt from data - they are the exam, not the training set.

## Next (not run yet; numbers are given when a version is made)

- Diagnose KIN3 small_02 start +10 (0.47 with a ready profile): what makes the look-alike win after the gap.
- Abstain rule: the true candidate missing for one frame must not let its rival win the margin (KIN1 start +30, frame 392).
- KIN2 selector trained also on short references (4-24 points): the first seconds after a click.
- Anchor reference = the target at the click, besides the last 2 s (a wrong pick must not repaint the profile).
- Keep 2-3 hypotheses in the first seconds when look-alikes are near (delayed commitment).

## E6 - KIN6: the target track owns its blob (2026-11-27)

- New measurement first: the gap benchmark `src/exp_gaps.py` (hundreds of forced re-acquisitions with exact truth: a click on
  the ground truth 3 s / 7 s before a gap point, a snow gap of 0.5 / 1 / 2 s and / or a camera shift of 40 px, 4 s scored after
  it). KIN1, runs/gaps/0001 (829 trials, 598 with the box on the target just before the gap): back on the target 0.774, on
  something else 0.077, no box 0.149; target alone 0.951, a look-alike within 120 px 0.530. The gap length and the shift
  hardly matter (0.75-0.79). The surprise: KIN1 is on the target before the gap in only 0.75 of the trials (small_02: 0.12).
- Diagnosis (runs/kin_eval/tools/hold.py: a click every 24 frames, 168 frames, no gap): every loss, 26 of 26 on the three dev
  videos, is "another track took the target's blob while a companion track was near": a second peak on the blob or a weak
  neighbour becomes a track, the pair is "a crossing" (both velocities frozen), the newcomer wins the blob in the assignment,
  the target track coasts and, with its inflated gate, jumps up to 80 px. KIN2-KIN5 changed the choice; the loss is in the
  association layer. Also: the target fades for 2-4 frames (small_02: 7 episodes, small_03: 4), then a weak peak near it is taken.
- Hypothesis: if the target track takes its blob before the other tracks (nearest in its gate and at least 0.4 x as bright as
  it was, else it coasts), a partner freezes a velocity only if it is confirmed and at least 0.6 x as strong, and no track
  reaches further than 12 px + 4 px per missed frame, then the box is on the target before the gap in > 0.90 of the gap
  trials (KIN1 0.75), "back" in the gap benchmark does not fall, and in the shake the mean rises on most dev videos with
  worst / sd within the rule (small_02 worst above 0.349).
- Version: `KIN6` = KIN1 + `target_first`, `freeze_ratio` 0.6, `reach_px` 12 (choice logic untouched). Baseline = KIN1 in
  runs/shake/0003 and runs/gaps/0001 (not re-run). A fourth idea, merging peaks closer than 8 px, was dropped before the run:
  on small_03 it moved the box from the body to the brighter plume (hold test 16 of 20 held vs 20 of 20 without it).
