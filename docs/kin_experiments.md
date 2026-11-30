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
- Gap benchmark runs/gaps/0002 (KIN6, the same 829 trials as KIN1 in 0001):

| | on target before the gap | back | wrong | none | hit share |
|---|---|---|---|---|---|
| KIN1 all (n 598) | 0.75 | 0.774 | 0.077 | 0.149 | 0.658 |
| KIN6 all (n 755) | 0.91 | 0.829 | 0.093 | 0.078 | 0.710 |
| KIN1 look-alike near | 0.58 | 0.530 | 0.163 | 0.307 | 0.424 |
| KIN6 look-alike near | 0.84 | 0.699 | 0.182 | 0.119 | 0.570 |
| KIN1 small_01 / small_02 / small_03 | 0.84 / 0.12 / 0.77 | 0.832 / 0.625 / 0.693 | | | |
| KIN6 small_01 / small_02 / small_03 | 0.94 / 0.45 / 0.96 | 0.811 / 0.968 / 0.838 | | | |

  (back / wrong / none over the trials that were on the target before the gap, so KIN6 is scored on 157 harder trials more.)
- Shake: see the table in E8 (KIN6, KIN7 and KIN8 were run together).

## E7 - KIN7: the target track does not take a blob that belongs to another track (2026-11-27)

- Diagnosis (KIN6, small_02, exact click, start +0: F1 0.502 vs KIN1 0.875): KIN6 holds frames 1-207 without a miss (KIN1: five
  breaks), but on the camera jerk at 208 (the picture jumps ~100 px, one black frame; the target is visible again from 216,
  the labels have no box 208-258) its target track, having the first pick, takes the HUD glyph "2143 m" 8 px away, which an
  old track was sitting on, and stays there: W 259-455. KIN1 lost the target at 214 and re-acquired it at 267.
- Hypothesis: if the first pick skips a blob that fits (place + brightness) a track of >= 12 frames better than it fits the
  target, the target is declared lost on the jerk instead of moving to the glyph; small_02 in the shake is not below KIN6
  on any start, the other two videos unchanged.
- Version: `KIN7` = KIN6 + `yield_owned`.

## E8 - KIN8: alibi - what was seen next to the target is not the target (2026-11-27)

- Diagnosis (KIN7, small_02): the target is now lost on the jerk (frame 228), and the CHOICE takes a glyph (W 259-455 on three
  of four starts). Why a static glyph passes the motion profile: the glyphs are closer than CLOSE_PX to each other, so their
  tracks are "a crossing" for ever, their velocities are frozen and never sampled again - a track that hopped from the
  target to a glyph still "moves" at the 1.4 px / frame it had (the target's profile: 1.8 +- 0.9). The 1 s overlay test of
  the detector does not see the glyphs: clouds move under thin text.
- Hypothesis: three exclusions that need no score - (a) a track seen together with the clicked target, 20 px away, for 12
  frames is another object (until the two come within CLOSE_PX); (b) a pixel that is a peak for 16 frames while the target
  is tracked elsewhere is a fixed place (HUD), remembered for good; the target itself takes a blob there only if it is
  0.7 x as bright as the target was; (c) a track without a velocity sample in the last 48 frames has no motion to compare
  - learnt only until the first loss (the click is the truth; a wrong pick must not give the real target an alibi). Expected:
  small_02 in the shake: worst above 0.6 (KIN1 0.349) and sd below 0.1 (KIN1 0.199); small_01 / small_03 as KIN6.
- Version: `KIN8` = KIN7 + `alibi`.

## E6-E8 results (2026-11-27, laptop x86)

- Shake runs/shake/0009 (KIN6, KIN7, KIN8; the same clicks as KIN1 in 0003; commit bb345cf), mean / sd / worst:

| video | KIN1 | KIN6 | KIN7 | KIN8 |
|---|---|---|---|---|
| small_01 | 0.811 / 0.027 / 0.767 | 0.849 / 0.016 / 0.816 | 0.877 / 0.032 / 0.833 | 0.853 / 0.029 / 0.826 |
| small_02 | 0.648 / 0.199 / 0.349 | 0.498 / 0.009 / 0.486 | 0.542 / 0.120 / 0.425 | 0.757 / 0.128 / 0.471 |
| small_03 | 0.931 / 0.016 / 0.887 | 0.961 / 0.003 / 0.952 | 0.943 / 0.016 / 0.916 | 0.943 / 0.016 / 0.916 |

| by start +0/10/20/30 | KIN1 | KIN6 | KIN7 | KIN8 |
|---|---|---|---|---|
| small_01 | 0.82 / 0.79 / 0.81 / 0.83 | 0.85 / 0.86 / 0.84 / 0.85 | 0.87 / 0.84 / 0.90 / 0.90 | 0.87 / 0.84 / 0.86 / 0.85 |
| small_02 | 0.81 / 0.49 / 0.85 / 0.45 | 0.50 / 0.51 / 0.50 / 0.49 | 0.65 / 0.48 / 0.45 / 0.59 | 0.64 / 0.81 / 0.72 / 0.86 |
| small_03 | 0.92 / 0.93 / 0.94 / 0.94 | 0.96 / 0.96 / 0.96 / 0.96 | 0.95 / 0.95 / 0.93 / 0.93 | 0.95 / 0.95 / 0.93 / 0.93 |

- Gap benchmark (829 trials each; KIN1 runs/gaps/0001, KIN6 0002, KIN8 0003):

| | on target before the gap | back | wrong | none | hit share |
|---|---|---|---|---|---|
| KIN1 | 0.75 | 0.774 | 0.077 | 0.149 | 0.658 |
| KIN6 | 0.91 | 0.829 | 0.093 | 0.078 | 0.710 |
| KIN8 | 0.86 | 0.817 | 0.099 | 0.084 | 0.699 |
| look-alike near: KIN1 / KIN6 / KIN8 | 0.58 / 0.84 / 0.80 | 0.530 / 0.699 / 0.677 | 0.163 / 0.182 / 0.193 | 0.307 / 0.119 / 0.130 | 0.424 / 0.570 / 0.551 |
| alone: KIN1 / KIN6 / KIN8 | 0.94 / 1.00 / 0.94 | 0.951 / 0.965 / 0.966 | | | |

- Decisions by the rule (vs KIN1):
  - KIN6: ACCEPTED by the letter (worst higher and sd lower on all three, mean higher on two) - but its small_02 mean fell
    0.648 -> 0.498: it sits on the HUD glyph after the jerk on every start. Stable, and stably wrong there. E6 hypothesis: on
    target before the gap 0.91 > 0.90 - confirmed; "back" did not fall - confirmed; shake mean on most videos - confirmed.
  - KIN7: not accepted (small_01 sd 0.032 > 0.027; small_02 mean lower). E7 hypothesis half true: the target is lost on the
    jerk instead of moving to the glyph, but then the choice takes a glyph.
  - KIN8: mean and worst higher on all three videos (small_02 mean +0.109, worst +0.122, sd 0.128 < 0.199); by the letter
    NOT accepted: small_01 sd 0.029 vs 0.027 (its worst case there, 0.826, is above KIN1's mean). E8 hypothesis: small_02
    worst > 0.6 - NOT reached (0.471), sd < 0.1 - NOT reached (0.128). The user decides which of KIN6 / KIN8 is the new best.
- What the numbers do not show: KIN7 / KIN8 gain over KIN6 on ONE real event (the jerk of small_02); on the gap benchmark,
  which has no HUD under the target, they are slightly below KIN6 (the yield rule costs small_03: on target before the gap
  0.96 -> 0.84). The gap benchmark confirms the association change (KIN6), not the alibi.
- What is left (by frames): small_01 930-1060 - a debris cloud, then an object as bright as the target merges with it and
  separates (gap trials at g 791-1031: 46 of 120 back; elsewhere 276 of 276); small_03 690-760 - a part separates from the
  target, 840-853 the target fades for 14 frames next to two brighter dots (g 696-744: 6 of 36 back); small_02 after the jerk
  - 52 frames without a box while the target is visible, and during probation the choice leaves the right track for a new
  one for 18-55 frames (`_maybe_switch`: the target's own motion does not fit its profile). With the look-alike near, "back"
  is still 0.68-0.70.

## E9 - KIN9: one blob per target - the frame shrunk by the click size (2026-11-28)

- Why (diagnosis first, laptop x86): on the wide set (17 videos of `videos/full_truncated`, bench 0024) KIN8 0.597 vs NCCM 0.802.
  Cause 1 was the HUD: 13.4 % of all target frames KIN8 sat on the range scale; on the copies without HUD
  (`videos/full_truncated_clean`, `src/exp_hud_clean.py`; bench 0025, exact click) KIN8 0.727, NCCM 0.829. Cause 2: the videos
  where KIN8 is still far behind (05, 10, 15, 16) have targets of 25-46 px; the detector has a peak inside the GT box in
  99-100 % of the frames, but 2-5 of them (2+ in 63-97 % of the frames; median 1 on the 10-14 px targets of 17, 20, 21, 24):
  several tracks on one object. Layer: detector scale -> association. (`runs/kin_eval/tools/det_on_target.py`, `bench_crops.py`)
- Hypothesis: if a target clicked with a side of >= 16 px is tracked on a frame shrunk so that this side is 12 px (one blob),
  KIN9 gains >= 0.2 F1 on each of 05, 10, 15, 16 and >= 0.05 on the 17 clean videos, and equals KIN8 where the click is
  smaller than 16 px (small_01-03: the same code path, k = 1).
- Version: KIN9 = KIN8 + `one_blob_px` 12 (`ONE_BLOB_FROM` 16); everything else, incl. every pixel constant, as KIN8 but in
  the shrunk frame's pixels. The scale is fixed at the click (a target that grows later is not followed - known limit).
- Check: bench, exact click, 17 clean videos (KIN8 = run 0025, not re-run) + small/ (KIN8 = run 0021).
- Result (bench 0026, exact click, 17 clean videos, laptop x86; KIN8 = 0025): KIN9 F1 0.634 vs KIN8 0.727 - REJECTED.
  Better: 16 0.736 -> 0.837, 11 0.734 -> 0.901. Worse: 00 0.863 -> 0.430, 05 0.204 -> 0.004, 08 0.785 -> 0.690,
  10 0.345 -> 0.259, 13 0.556 -> 0.340, 15 0.714 -> 0.581, 21 0.956 -> 0.746. Unchanged (click < 16 px, k = 1): 03, 04, 06, 07,
  09, 17, 20, 24. Hypothesis NOT confirmed: of 05, 10, 15, 16 only 16 gained (+0.10, not +0.2).
- Why it is not enough (not diagnosed by frames): the scale is fixed at the click while the targets change size (21 shrinks
  15 -> 10 px and becomes ~7 px in the shrunk frame; 00 38 -> 20; 05 grows 30 -> 75 and is dark), and all pixel constants now
  act on a coarser grid. The small/ check was not run: `videos/small` is not in the store any more (2026-11-28).
- KIN9 stays in the code as a rejected version; KIN8 is still the best of the line.

## Decision data set and what it changed (2026-11-28)

- `src/exp_kin_decisions.py` -> `runs/kin_decisions/0001` (KIN8, 17 clean videos, 2576 events, 17118 candidate rows; report.html).
  Out-of-video: per-candidate ROC AUC 0.87 is position (0.88 alone; profile = motion + look 0.60; near negatives 0.68).
  Acquire top-1 0.55 (oracle reference 0.68), switch 0.18 of the good ones at 5 % bad (oracle 0.67), hold: 0.31 of the wrong
  tracks caught at 5 % false alarms. The followed track is off the target in 17 % of the followed events: 44 % of those begin
  with a wrong pick after a loss (21 runs, 2 s each = the probation), 43 % with a drift of the same track (72 short runs),
  13 % with a switch (`runs/kin_eval/tools/dec_offruns.py`).
- Refuted offline (`dec_accum.py`): averaging a candidate's score over 0.5-4 s does not help (acquire 0.55 -> 0.53-0.55,
  switch 0.17 -> 0.21): the errors are correlated in time. No version was made for it.
- The lever is the reference (own 0.18 vs true 0.67 on the switch decision), i.e. something that keeps KIN on the right object.

## E10 - KIN10: NCCM, and KIN8's box while NCCM shows none (2026-11-28)

- Why: on the clean set NCCM is precise but silent (precision 0.912, recall 0.759), KIN8 hits on 8 % of the target frames where
  NCCM does not (both hit 58 %, only NCCM 18 %, neither 16 %). The two do not interact in this rule, so its score follows
  exactly from run 0025 (`runs/kin_eval/tools/bench_combine.py`): F1 0.847 (precision 0.873, recall 0.822), mean over videos
  0.853 vs NCCM 0.804; the opposite order (KIN8 first) 0.785; per-frame oracle 0.895.
- Hypothesis: KIN10 scores F1 0.847 +- 0.005 on the 17 clean videos, exact click (a check of the implementation; the gain
  itself is already known), i.e. +0.018 over NCCM pooled and +0.05 as the mean over videos.
- Version: `src/utils_tracker_combo.py`, model KIN10 (both trackers run on every frame: time = NCCM + KIN8).

## E11 - KIN11: KIN10 + NCCM keeps KIN8 on the same object (2026-11-28)

- Hypothesis: if, while NCCM has followed the target for >= 12 frames, KIN8's target is moved to its track inside NCCM's box
  whenever KIN8 follows something else or nothing, then at the moment NCCM goes silent KIN8 is on the target more often, and
  KIN11 gains >= 0.01 F1 over KIN10 pooled with no video losing more than 0.02.
- Layer: the reference / hold of KIN (not its features). Risk: NCCM itself is wrong in 9 % of its boxes and then drags KIN along.

## E10, E11 results (bench 0027, 17 clean videos, exact click, laptop x86; NCCM and KIN8 = bench 0025)

| | NCCM | KIN8 | KIN10 | KIN11 |
|---|---|---|---|---|
| F1 pooled | 0.829 | 0.727 | 0.847 | 0.846 |

- KIN10: ACCEPTED as the first version above NCCM - 0.847, exactly the value computed offline. Never more than 0.004 below
  NCCM on a video; gains on 04 (0.374 -> 0.479), 13 (0.553 -> 0.621), 20 (0.624 -> 0.920), 24 (0.659 -> 0.868), 21 (0.803 -> 0.855).
  Price: two trackers per frame. The user decides whether it becomes "the best"; no default is changed.
- KIN11: REJECTED (rule fixed before the run: no video may lose more than 0.02). Equal to KIN10 pooled, but 04 +0.077 and
  13 +0.045 against 20 -0.280, 05 -0.035, 08 -0.023, 15 -0.017: where NCCM follows a wrong object it drags KIN8 there,
  and KIN8 was the one that was right (20). The teacher must be trusted only when it is right - that is the hold decision again.
- Next lever measured, not built: 63-64 % of the frames NCCM and KIN8 lose begin at an interference (broken frame, camera
  jerk, flash) or within 1.5 s after it, while 9 % of the target frames lie inside one (`runs/kin_eval/tools/shake_find.py`).
  `src/exp_steady.py` cuts the label gaps confirmed by such an image event (19 of the 29 gaps of the 17 videos; the other
  10 are "target not visible", they stay) -> `videos/full_truncated_clean_steady` (27 videos, 44 cuts, 2349 frames).

## E12 - the shakes cut out (2026-11-28, the user's idea; bench 0028 on `videos/full_truncated_clean_steady`, exact click, laptop x86)

- Hypothesis: without the shake frames (19 label gaps confirmed by an image event in the 17 videos, 6-133 frames each) the
  trackers lose the target less: F1 up by >= 0.03 for NCCM and KIN10.
- Result: NOT confirmed. Pooled F1 with the shakes -> cut out: NCCM 0.829 -> 0.826, KIN8 0.727 -> 0.722, KIN10 0.847 -> 0.848.
- Why: the frames of a shake are not what loses the target - the break is. Of the trackers that were on the target just
  before a shake, the target is kept for the next 2 s by NCCM in 6 of 13 with the shake and 7 of 11 with it cut out, KIN8 4 of
  13 and 4 of 11, KIN10 8 of 15 and 9 of 14: after the cut the scene still jumps and the target has to be found again. A shake
  detector that only freezes the tracker would change little; the value is in re-acquisition after a known break
  (the acquire decision: top-1 0.55 in the decision data set). 19 shakes is a small sample.
- By-product, the noise of the benchmark itself: 07, 13, 16 have no cut, only a re-encode (crf 12), and still moved - KIN8
  13 0.556 -> 0.727, 16 0.736 -> 0.494; NCCM 07 0.861 -> 0.813. Mean |change| per video 0.02-0.14. One click on one video does
  not carry a conclusion; pooled over 17 videos the three models moved by 0.001-0.005. KIN10 > NCCM held on both sets
  (+0.018 and +0.022).

## E13 - KIN12: after a break of the image NCCM searches the whole frame at once (2026-11-28)

- Diagnosis (bench 0028, `runs/kin_eval/tools/break_after.py`, `break_ceiling.py`, `reacq_trace.py`): after the 19 cuts the
  trackers that were on the target are mostly NOT on a wrong object - they are silent for 10-80 frames and then find the
  right one (NCCM back after 11-58 frames, never in 06 and 20; KIN8 after 17-90). So "wait before picking" (the first idea)
  would lose more. In 08 NCCM's search sees the target from its first frame (NCC 0.94, lead 0.16-0.24) and the position gate
  ("not faster than 120 px/s from where it was") refuses it for 13 frames; before that NANO sits 4 frames on the old place.
  In 03 the gate is not the cause (the lead is < 0.10 in noise for 30 frames).
- Ceiling: with an instant re-acquisition after every cut F1 would be NCCM 0.826 -> 0.856, KIN8 0.722 -> 0.741, KIN10
  0.848 -> 0.864. That is all the shakes hold for KIN10: +0.016.
- Hypothesis: a break detector in the pipeline (correlation with the previous frame < 0.5 or a scene shift > 20 px, as
  `exp_steady.image_events`) that tells NCCM "the old place means nothing" - no position gate for 2 s, NANO stopped at once
  when the whole-frame search sees the target elsewhere - brings KIN10 a part of that ceiling: KIN12 >= KIN10 + 0.005
  pooled on `full_truncated_clean_steady` and not lower on `full_truncated_clean`.
- Rule fixed before the run: accepted if pooled F1 is higher by >= 0.005 on the steady set AND not lower by more than 0.003
  on the clean set (with the shakes: there the detector fires on every broken frame - the false-alarm test).
- Result (bench 0029 steady, 0030 clean; exact click, laptop x86): REJECTED. Pooled F1 KIN10 -> KIN12: steady 0.848 -> 0.818,
  clean 0.847 -> 0.828 (NCCM 0.826 / 0.829). Steady: better on 17 (0.885 -> 0.997), 11 (0.750 -> 0.831), 13 (0.794 -> 0.844),
  08 (0.962 -> 0.995: back on the target 2 frames after the cut instead of 17); worse on 16 (0.985 -> 0.493), 05 (0.945 -> 0.712),
  15 (0.991 -> 0.895), 00 (0.975 -> 0.929); 9 videos unchanged. Clean: 05 +0.211, 03 +0.081 against 10 -0.354, 00 -0.117, 13 -0.114.
- Why: the gain is where it was expected (the position gate after a real break), the loss is the detector's false alarms: the
  image "breaks" 29 times in 16 (no cut there) and 34 times in 03, and every alarm opens 2 s in which NCCM may take any
  look-alike in the whole frame. The position gate is what protects NCCM among look-alikes; a break signal may lift it only
  when the signal is reliable. Not explained: a single replay of 16 (`break_try.py`) gave 654 hits of 689 where the bench
  gave 334 - the video is unstable between runs (as in E12), so per-video numbers here are weak; the pooled loss on both sets is not.
- What stays: the ceiling of the whole "shake" topic is +0.016 for KIN10 and a first honest try gave -0.02 / -0.03. Closed
  unless a reliable break signal comes from outside (the video link's own "signal lost" flag).

## E14 - KIN13 / KIN14: the one track twice as bright as every other is the target (2026-11-28)

- Diagnosis (bench 0027, `runs/kin_eval/tools/bench_line.py`): 04 alone holds 30 % of KIN10's wrong frames (then 13: 11 %, 11: 9 %,
  03: 8 %). In 04 the camera slews - the target moves ~50 px per frame from frame 48 - both trackers drop it and stay silent for
  hundreds of frames (NCCM shows no box on 1235 of 1615 target frames, KIN8 on 683) while the target is the only bright dot
  on a clear sky. Its labels also lag the blob on some frames (52, 240).
- Measured on the decision data set (`runs/kin_decisions/0001`, KIN8's tracks as candidates): the target is the brightest
  candidate in 79 % of the lost events where it is a candidate (87 % while tracking); "one candidate >= 2 x brighter than every
  other" fires in 70 of 304 lost events and is the target in 70 of 70 (>= 1.3 x: 93 of 100); while tracking 1055 of 1056.
  The learned score is right in 55 % of the lost events. Earlier feature work compared candidates with a REFERENCE
  (brightness now vs then) and missed the rank inside the frame.
- Hypothesis: KIN13 = KIN8 + this rule (a dominant track for 3 frames is picked when lost and switched to when another is
  followed; on only if the tracked target was the brightest in >= 80 % of >= 24 trusted frames, so a click on a dim object
  among brighter ones never triggers it). Expected on the 17 clean videos: KIN13 > KIN8 (0.727) by >= 0.02, mostly 04, 10, 05, 13;
  KIN14 (NCCM's box, KIN13's while NCCM shows none) > KIN10 (0.847) by >= 0.01.
- Rule fixed before the run: KIN13 accepted if pooled >= KIN8 + 0.02; KIN14 accepted if pooled >= KIN10 + 0.01. Per-video numbers
  are reported, not decided on (one click on a video is noise, E12).
- Result (bench 0031, 17 clean videos, exact click, laptop x86; baselines 0025 / 0027): BOTH ACCEPTED by the rule.

| pooled | NCCM | KIN8 | KIN13 | KIN10 | KIN14 |
|---|---|---|---|---|---|
| F1 | 0.829 | 0.727 | 0.769 | 0.847 | 0.864 |
| precision | 0.912 | 0.802 | 0.837 | 0.873 | 0.886 |
| recall | 0.759 | 0.664 | 0.711 | 0.822 | 0.842 |

  KIN13 vs KIN8: 04 0.248 -> 0.604, 11 0.734 -> 0.846, 20 0.910 -> 0.959, 03 / 06 / 21 +0.01-0.02, 00 0.863 -> 0.843; the other 10
  videos equal to 3 digits (the rule did not fire - so the difference is not run-to-run noise). KIN14 vs KIN10: 04 0.479 -> 0.636,
  20 0.920 -> 0.968, 06 0.877 -> 0.908; worst loss 0.003 (03, 09). Precision went up with recall. Time per frame 15.6 / 22.4 ms.
- What it does not touch: 05, 10 (KIN's 2-5 peaks on a large target, 0.20 / 0.35), 13 (0.62), 15. The gain is mostly one video (04),
  i.e. one kind of scene: a fast camera slew over a clear sky. The user decides whether KIN14 becomes "the best".
- Correction to the diagnosis above: "70 of 70" was a counting error (events where the brightest candidate led by 2 x but
  was not the target were dropped). Right: the rule fires in 85 lost events and is on the target in 70 (0.82; the 15 wrong are
  events where the target is not among the candidates at all); while tracking 1055 of 1098 (0.96). Bench 0031 stands.

## E15 - KIN15 / KIN16: brightness compared between objects, not tracks (2026-11-28)

- Diagnosis (`runs/kin_eval/tools/kin_peek.py`, KIN13 on 04, frames 100-650 where KIN14 still shows nothing on ~500 frames): the
  target is 14-30 px there and carries 2-4 tracks at once, all within 10 px of the truth and equally bright (E9's several
  peaks). None is twice as bright as every other, and they are too short-lived for MIN_OBS (hits 3-10).
- Measured on the decision data set: tracks within 24 px of the brightest counted as one object, lead 2 x - lost events:
  fires 134 (was 85), on the target 112 (was 70), precision 0.84 (0.82); while tracking 1389 fires, 1310 on the target.
- Hypothesis: KIN15 = KIN13 with dom_r 24 px (tracks of >= 3 hits take part, the same place must dominate 6 frames, the pick
  is the longest-lived track of the group) gains on 04 and on the large targets (05, 10); KIN16 = NCCM + KIN15.
- Rule fixed before the run: KIN15 accepted if pooled >= KIN13 (0.769) + 0.01; KIN16 accepted if pooled >= KIN14 (0.864) + 0.005.
- Added before the run (same hypothesis, found on the first try on 04: 827 hits vs KIN13's 819): the switch "the target was the
  brightest in 80 % of the trusted frames" keeps the rule off in 04 - at the click the clouds are brighter than the target
  (statistic 38 %), on the clear sky later it is 2-4 x brighter than anything. KIN15 replaces the statistic by "the dominant
  object is 0.4-2.5 x as bright as the target last was while tracked" (a click on a dim object among bright ones still never
  triggers it: the bright one is too bright).
- Result (bench 0032, 17 clean videos, exact click, laptop x86): BOTH REJECTED by the rule, by a hair. Pooled F1 KIN13 0.769 ->
  KIN15 0.777 (needed 0.779; precision 0.837 -> 0.832, recall 0.711 -> 0.729); KIN14 0.864 -> KIN16 0.867 (needed 0.869; precision
  0.886 -> 0.883, recall 0.842 -> 0.852). KIN16 up: 04 0.636 -> 0.675, 13 0.621 -> 0.666, 15 0.900 -> 0.925, 03 +0.011; down: 20
  0.968 -> 0.912, 07 0.889 -> 0.859, 06 0.908 -> 0.889, 08 0.938 -> 0.923. 05 and 10 did not move at all - the several peaks on
  a large target are not what keeps KIN off them (hypothesis wrong there).
- Why uneven: the looser rule (3-hit tracks, the brightness-like-ours gate in place of the click statistic) fires more often -
  recall up, precision down; where KIN13 was already right (20, 07, 08) the extra picks are wrong ones. +0.003 pooled is inside
  the noise. KIN14 stays the best. KIN15 / KIN16 stay in the code.

## E14 on the second set (bench 0033, `full_truncated_clean_steady`, exact click, laptop x86) - the gain does NOT repeat

- Pooled F1: KIN8 0.722 -> KIN13 0.740, KIN10 0.848 -> KIN14 0.849 (clean set: 0.727 -> 0.769 and 0.847 -> 0.864).
- KIN14 vs KIN10 per video: 06 0.820 -> 0.914, 20 0.870 -> 0.732, 15 -0.009, 03 -0.008; the other 13 equal to 3 digits. 04 - the
  video that carried the whole gain on the clean set (0.479 -> 0.636) - did not move at all here (0.389 -> 0.389): with the four
  shakes cut out the run takes another path and the rule never switches on.
- So KIN14's +0.017 is one video on one set. It never loses pooled, but "KIN14 > KIN10" is not established; the honest
  ranking is KIN14 ~ KIN10 > NCCM (0.849 / 0.848 / 0.826 here, 0.864 / 0.847 / 0.829 on clean). The acceptance in E14 was by the
  rule on one set - from now on a version is accepted only if the gain shows on BOTH sets.

## The steady2 set (2026-11-28, the user's cuts) and KIN14 on it (bench 0036, exact click, laptop x86)

- The user looked at marked copies of every automatic cut and rejected the automatic rule: at most one cut per video, only a
  long loss of the labels that really is a shake. `videos/full_truncated_clean_steady2` = 21 videos: cuts in 06 (653-719), 08
  (188-220), 23 (1068-1145); 04, 12, 18, 22, 25, 26 dropped; the rest copied byte for byte (`src/configs/steady2.json`,
  `python src/exp_steady.py --plan ...`). Benchmark set: 16 videos (the 17 of `hits` without 04).
- KIN14 on steady2: pooled F1 0.886 (precision 0.898, recall 0.875). On the same 16 videos of the clean set (0031): 0.885 -
  the cuts give +0.001: 08 0.938 -> 0.962, 06 0.908 -> 0.914, the other 14 are the same files and the same numbers to 3 digits
  (no re-encode noise any more). The step from 0.864 to 0.885 is 04 leaving the set, not the cuts.
- Same 16 videos, clean set, earlier runs: KIN10 0.882, NCCM 0.861, KIN13 0.785, KIN8 0.774. Weakest for KIN14: 13 (0.62), 05 (0.78),
  03 (0.81), 11 (0.83).

## E16 - the videos played backwards: does the tracker age, or are the late frames hard? (2026-11-28, the user's idea; bench 0038, exact click, laptop x86)

- Observation (KIN14, 0031, 16 videos): new losses per 1000 held frames by fifth of the clip 1.0 / 6.1 / 5.4 / 13.6 / 24.1 - the rate
  itself grows, not only the accumulated misses. Two readings: the reference of the click ages, or the late frames are hard.
- Test, not a version: `videos/full_truncated_clean_rev` (the 16 videos and labels reversed, `runs/kin_eval/tools/reverse_set.py`),
  KIN14 on it. Pooled F1 0.779 against 0.885 forward (precision 0.794, recall 0.766).
- By fifth of the ORIGINAL video, new losses per 1000 held frames: forward 1.0 / 6.1 / 5.4 / 13.6 / 24.1, reversed 10.8 / 19.8 / 44.7 /
  25.1 / 15.9. The original last fifth costs 15.9 with a tracker fresh from the click (24.1 with an aged one; a fresh tracker on the
  original first fifth: 1.0). "Loss starts" include flicker of an already wrong tracker - an upper bound.
- Per video (misses along the original video, 10 parts): in 03 06 09 11 15 17 20 21 the reversed tracker misses in the same zone as
  the forward one (original parts 5-9) and then works cleanly on the original beginning although it is old by then - no ageing.
  In 10, 16, 24 (and 00 in part) a click on the late frames is lost within 2-30 % of the clip and never comes back (F1 0.92 -> 0.23,
  0.97 -> 0.55, 0.87 -> 0.39, 0.98 -> 0.71); 05 and 13 are lost once in the middle and stay lost in both directions.
- Target size from the labels does not explain the hard zone: last / first fifth median 1.04, grew in 4, shrank in 3 of 16.
- Decision: "the tracker ages" is rejected as the main cause; tuning on reversed videos is not started. What is left: (1) what is
  on the frames of the hard zone, (2) a loss is not undone - 5 of 16 reversed videos never return to the target.

## E17 - where KIN14's F1 is lost, and the backward check as a sign of a wrong box (2026-11-28; runs 0031 forward, 0038 / 0039 reversed, laptop x86)

- Split of the missed target frames (`runs/kin_eval/tools/loss_split.py`; near = box centre within 1.5 target sizes but no hit, far =
  box on another place, none = no box), forward / reversed: near 26 % / 31 %, far 37 % / 36 %, none 36 % / 32 %. No class dominates.
  Whose box on the near + far frames: NCCM 76 % / 79 %, KIN13 the rest. F1 if one class became hits, forward: far 0.932, near 0.918,
  none 0.910 (from 0.885); reversed: 0.866 / 0.854 / 0.825 (from 0.779).
- Episodes of >= 1 s, forward: 23 on 16 videos (none 11, far 8, near 4; median 27-77 frames, longest 140); 417 missed frames (23 %)
  are flicker shorter than 1 s. Reversed: 37 episodes, 767 frames of flicker. A cause named from 23 episodes of three kinds is thin.
- The sign (`fb_check.py`): a fresh NANO from KIN14's box at t, run 24 frames backwards, compared with KIN14's own box at t-24
  (error in target sizes; no ground truth in the sign). Both directions, 57 far stretches: at 5 % alarms on steady hits (threshold
  0.32) it catches 71 % of the moments in the first second of a far stretch and 82.5 % of the stretches - the preset bar (>= 70 % at
  <= 5 %) is met by the letter. What the letter hides: it fires on 49 % of the moments in the first second after a correct RETURN
  to the target (it sees a change of object, not a wrong object), it is blind deeper than 2 s into a far stretch (median error
  0.25), and 5 % of ~1060 checks on good frames = ~53 false alarms against ~19 caught stretches forward.
- Decision: no version on this sign as it is. Open: the near class (flicker, mostly NCCM's box beside a small target); the click
  on a hard frame (reversed 10 / 16 / 24: lost within 30 % of the clip, F1 0.92 -> 0.23, 0.97 -> 0.55, 0.87 -> 0.39).

## E18 - a heavy off-the-shelf tracker as it is: SAMURAI (SAM 2.1, no training) (2026-11-29; tasks of bench 0031, 16 clean videos, exact click, laptop RTX 3080)
- Why: KIN tuning stalled at 0.885 and NCCM + KIN13 both miss the target on 10.1 % of the frames; the field machine has a GPU.
- Tool `runs/kin_eval/tools/ext_samurai.py` (own venv `runs/ext/venv_sam`, torch 2.5.1; frames decoded on demand - SAM 2's loader
  holds the clip as 12.6 MB a frame and two parallel runs took all the RAM).
- Pooled F1: SAMURAI base_plus 0.870 (P 0.863, R 0.877, 6.5 fps), large 0.772 (4.3 fps), KIN14 0.885.
- base_plus wins on 03 (+0.18), 13 (+0.20), 05, 15, 17; loses on 24 (-0.41), 06, 16, 11, 21. large: at the click it segments a
  neighbour object, not the 10 px target (09: 0.055, 15: 0.000, 24: 0.478) - a bigger model is not safer on tiny targets.
- Oracle pair KIN14 + base_plus: F1 0.953; frames with the target that neither hits: 4.4 % (NCCM + KIN13: 10.1 %).
- Decision: not real time on the laptop, the pair needs a judge anyway -> dropped from the plan; the detector line (E19) goes first.

## E19 - a target detector trained on our labels, and the pair KIN14 + detector (2026-11-29, laptop RTX 3080)
- Hypothesis: a detector that knows the target confirms / corrects KIN14's box and lifts F1 above 0.90 on videos it has not seen.
- Detector: YOLOv8n with the P2 level, imgsz 1152, one class; input B = grey frame t, 128 + 2 (t - (t-1)), 128 + 2 (t - (t-2))
  (frame dynamics of arXiv 2505.04917, Anti-UAV 2025); A = the plain frame. Data: every 3rd labelled frame of the 21 clean videos
  + "no target" frames, 8744 images (`det_data.py`), folds by video; 15 epochs = 65 min (`det_train.py`).
- Fold 0 (held out 00, 06, 13, 20), benchmark hit rule, the detector's most confident box as the answer (no click, no memory),
  `det_eval.py`: B 0.871 (target found on 84 % of its frames, 0.11 boxes off the target a frame; found on 68 % of the frames where
  neither KIN14 nor SAMURAI hits), A 0.747 (video 20, target 10 px: found on 35 % against 67 %). KIN14 on these 4 videos 0.902.
  The mAP50 of the training log (0.55) hides this: IoU 0.5 on a 10 px box breaks at a 2-3 px shift.
- Pair, offline from the saved boxes (`det_combine.py`): JUDGE (KIN14's box while a detection lies on it; else a detection with
  conf >= 0.5 elsewhere) 0.934 (00 0.979, 06 0.911, 13 0.622 -> 0.824, 20 0.966); "detector leads from the click, KIN14 while it is
  silent" 0.935. Gate x 1.5-3, conf 0.35-0.5: 0.933-0.943; conf 0.7 for the switch: 0.913.
- Not proven: 4 videos of 16, the rules were chosen on the same 4; no speed of the pair in the app.
- Next: a new model name in the app (KIN14 + detector judge), bench on 00 06 13 20 only (the other videos are in the training data).
  Three more fold trainings (3 h 20 min) were proposed and refused by the user as a waste of time - build first.

## E20 - KIN17: KIN14 + the target detector as a judge, in the app (2026-11-29, laptop RTX 3080)
- Hypothesis: the rule JUDGE of E19 run live (`utils_tracker_combo` KIN17 + `utils_detector_target`) repeats the offline number:
  F1 0.934 against KIN14 0.902 on the 4 videos the detector has not seen (00, 06, 13, 20), exact click. The judge only chooses the
  box to show; KIN14 inside is not told.
- Weights are not in git: `runs/det/train/B_f0_n/weights/best.pt` (or `DTC_TARGET_DET`).
- Result, 4 unseen videos (bench 0040, KIN14 beside KIN17): 0.902 -> 0.934 (P 0.914 -> 0.934, R 0.889 -> 0.935), as predicted offline.
  193 of the 198 frames won are video 13 (0.621 -> 0.823); 00 / 06 / 20: 0, 5, 3 boxes changed.
- The 16 reference videos (bench 0041, KIN17 alone; KIN14 from 0031): 0.885 -> 0.906. This is a CEILING, not a score: the detector was
  trained on 12 of the 16, and on those 12 the gain is only 0.879 -> 0.894 (05 +0.056, 15 +0.049, 24 +0.070, 08 / 10 +0.015; 03, 07, 11,
  16, 17, 21: 0.000 +- 0.002 although the detector has seen them).
- Speed, KIN17 alone, laptop RTX 3080: median 48 ms = 21 fps (videos are 24 fps); KIN14 12-22 ms on most videos: the detector adds ~30 ms.
- Excluded videos, never seen by the detector (`runs/kin_eval/tools/bench_files.py`, stopped by the user's question on video 25): 04 0.636 ->
  0.577 (the judge takes another object right after the click and at 1370-1396), 12 0.900 -> 0.919, 18 0.650 -> 0.861, 22 0.773 -> 0.769.
- Decision: KIN17 is NOT accepted - at best +0.021 on the reference set and below real time. It stays in the code. No more fold
  trainings for this rule: their honest number cannot exceed 0.906. The user's verdict on the day: no gain, no real time.
- Reference table in one run (bench 0042: NANO, KIN14, KIN17 side by side; 0043 = 0042 + NCCM copied from 0025 by
  `runs/kin_eval/tools/merge_runs.py`, nothing recomputed), 16 videos, exact click, laptop: NANO 0.744 (P 0.968, R 0.604), NCCM 0.861,
  KIN14 0.885, KIN17 0.906 (ceiling). The steps: re-acquisition +0.117, KIN13 beside NCCM +0.024 (videos 20 and 24), the detector <= +0.021.
- Rule from now on: a costly line starts only with an offline ceiling >= +0.04 on the 16 videos and real time, counted from saved data.
  Next: a table of KIN14's 23 long loss episodes (what happened, what would fix it) before any new version.
