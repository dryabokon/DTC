---
name: kin-experiments
description: The protocol for trying ideas on the small-object tracker (KIN1, KIN2, ...) - one hypothesis per version, a new model name per version, smoke test, shake benchmark (dtc shake) on the dev videos against the current best, the gap benchmark (src/exp_gaps.py, hundreds of forced re-acquisitions), a decision rule fixed in advance, and the experiments journal docs/kin_experiments.md. Use before changing KIN's logic or when the user asks to test a hypothesis, compare versions or check stability against the click.
---

# KIN experiments

Why a protocol: in one day we lost a working version (rewritten in place), sat an hour on a run that printed nothing
(buffered output), and called 0.37 a regression when it was the worst of 32 clicks. Every step below closes one of those.

**0. Diagnose before a version.** Find by frames why the best version fails (which start, which frame, what it picked
and why) before writing a hypothesis: five versions (E1-E5) guessed a cause and each won on one video and lost on another.
Name the LAYER first (detector -> association of blobs to tracks -> choice of the target): E1-E5 changed the choice, while
26 of 26 KIN1 losses without a gap were in the association (another track took the target's blob; found in E6 with
`hold.py` + `trace.py`). Look at the frames too (`frames.py`): the "gap" of small_02 turned out to be a camera jerk past HUD text.

**1. Hypothesis, one sentence, with the expected effect** - "training the selector on short references halves the spread by
start frame on small_02". Write it into `docs/kin_experiments.md` BEFORE running (next free number E<n>).

**2. A new version = a new model name.** Commit the current state, then add `KIN<n>` to `utils_tracker_kin.KIN_MODELS` with
its flags; every flag has a default in `LEARN_DEFAULTS` that keeps KIN1 / KIN2 as they were (KIN3-KIN5 are built this way)
- never change what an existing name does. After the change check that KIN1 gives the same F1 as before on one start. The old versions
must stay runnable; the Benchmark tab and `dtc shake` list them all.

**3. Smoke first** (30-60 s): `dtc shake --smoke --models KIN<n>` - one exact click per video. It catches a broken
setup before a 15-minute run.

**4. Shake on the DEV videos only**: `dtc shake --models KIN<n> --seqs small/` (3 x 4 starts x 8 clicks, ~10 min with 14
processes). Do NOT re-run an unchanged baseline: compare with its saved `runs/shake/NNNN/summary.json` (clicks are the same
in every run since 3c693bb; KIN1 = runs/shake/0003). Ask the user before re-running one. Add `full_truncated/113(933)...` / `24` (dev-small) when the change targets losses.
Never the holdouts (`exp_kin_train.HOLDOUT_1/2`): they were used once (2026-11-27) and are spent; a new exam needs new
labelled videos. Results: `runs/shake/NNNN/` (index.html: Overview / By start / By click).

**4a. The Benchmark tab has the short shake** (checkbox "shake the click", `dtc bench run --shake`; skill `sot-bench`): 4 starts
x 3 box sizes = 12 clicks, F1 mean / sd / worst, the clip of the typical click and 12 Gantt rows - use it to LOOK at a version
(where each click loses the target). The decision rule stays on `dtc shake` (32 clicks, saved baselines): the numbers are not
interchangeable - the benchmark starts at the first frame with the target >= min size (8 px), `dtc shake` at the first
labelled frame (small_01 KIN1: 0.829 vs 0.811; small_02 / small_03 agree to 3 digits).

**4b. Gap benchmark** when the change touches holding or re-acquisition: `python -u src/exp_gaps.py --out runs/gaps/NNNN
--models KIN<n>` (`--smoke` first). 829 trials on `small/`: click 3 s / 7 s before a point, snow gap 0.5-2 s and / or a 40 px
frame shift, 4 s scored, exact truth. Read: "on target before the gap" (holding), then back / wrong / none among those,
split by "look-alike near". ONE model per run (~8 min with 14 processes; several models at once crawl at ~1 trial / s).
Saved: KIN1 `runs/gaps/0001/trials_KIN1.jsonl`, KIN6 `0002`, KIN8 `0003` - do not re-run them. The stand shows what shake
cannot (3 videos = a handful of real events), but it has no HUD-under-the-target case: a gain seen only in shake on one
video rests on one event - say so.

**4c. Wide set = the dev set now** (user, 2026-11-28: no train / test split yet; `videos/small` is no longer in the store, so
`dtc shake --seqs small/` and the gap stand cannot be re-run - their saved numbers stay as history). Run the 17 videos of the
`hits` preset WITHOUT HUD, exact click: `dtc local start --ui_port 8519` (never the user's 8509), then `dtc bench run --local
--models KIN<n> --seqs full_truncated_clean/00,full_truncated_clean/03,... --objects 3 --min-size 8 --no-shake`, `dtc local stop`
(~6 min per model). Baselines, do not re-run: `runs/bench_x86/0025` KIN8 0.727, NCCM 0.829; `0026` KIN9 0.634 (rejected).
The exact click is enough on 17 videos: with the 12-click shake (run 0024, 2 h 50 min) the winner changed on 1 video of 17 and
the gap between models moved 0.215 -> 0.181; spread between videos (sd 0.15-0.27) is 2-3 x the spread between clicks (0.09).
One click on ONE video is noise up to +-0.05 (max seen 0.23) - compare the set, not a video. NCCM is the model to beat.
`full_truncated` itself has the HUD (range scale, numbers, labels): KIN sat on it in 13 % of all target frames. The clean
copy is made by `python src/exp_hud_clean.py` (report with source | clean | erased sheets in `runs/hud_clean/<folder>/`).

**4d. Offline first, a run second.** Three cheap checks that replaced versions on 2026-11-28:
- a rule that only chooses WHOSE box to show (two models side by side) is scored exactly from one bench run of both:
  `runs/kin_eval/tools/bench_combine.py <run> NCCM KIN8` (KIN10 was predicted 0.847 and measured 0.847);
- a rule about a decision (hold / switch / acquire) is first tried on the decision data set: `python src/exp_kin_decisions.py
  collect`, then `report <dir>` (page through the skill `report`) and `runs/kin_eval/tools/dec_accum.py`, `dec_offruns.py`
  ("average the score over time" was refuted this way, no version made);
- a cause is first counted: `shake_find.py` (losses that begin at an interference), `det_on_target.py`, `bench_losses.py`.
The loop is run without asking for each step (user, 2026-11-28): hypothesis into the journal -> new model name -> commit ->
bench on the 17 clean videos -> table against the saved baselines -> decision by the rule -> journal -> next hypothesis.
Baselines: 0025 NCCM 0.829 / KIN8 0.727, 0027 KIN10 0.847 (accepted: NCCM's box, KIN8's while NCCM shows none) / KIN11 0.846
(rejected), 0031 KIN13 0.769 / KIN14 0.864 (accepted: the one track 2 x brighter than every other is the target; KIN14 = NCCM's
box, KIN13's while NCCM shows none; but on the steady set, 0033, KIN14 0.849 = KIN10 0.848: the gain was one video (04) on one
set - accept a version only when the gain shows on BOTH sets, clean and steady), 0032 KIN15 0.777 / KIN16 0.867 (rejected), 0029 / 0030 KIN12 0.818 steady / 0.828 clean (rejected: a break detector lifting NCCM's position gate - false
alarms cost more than the gate; the whole shake topic holds at most +0.016 for KIN10), 0028 the same three on `full_truncated_clean_steady` (shakes cut out by `src/exp_steady.py`): 0.826 / 0.722 / 0.848.
Benchmark noise: a mere re-encode moved single videos by up to 0.24 (KIN8) while the pooled F1 moved 0.001-0.005 - a pooled
difference under ~0.01 is nothing, and a per-video difference needs the same frames (paired) or several clicks.

**Main set since 2026-11-28 (user): `videos/full_truncated_clean`, 21 videos** - 04, 12, 18, 22, 25, 26 ("not relevant") were moved to
`runs/excluded_videos/full_truncated_clean/`. The preset `hits` = all 21 (user). Saved baselines are on 16 videos: 00 03 05 06 07 08 09 10 11 13 15 16 17 20 21 24, exact click (01 02 14 19 23 have no numbers yet). Baselines on
these 16 (from 0025 / 0027 / 0031): NCCM 0.861, KIN8 0.774, KIN13 0.785, KIN10 0.882, KIN14 0.885. steady2 below is kept but is not the
main set: its cuts gave +0.001 (KIN14 0.886, bench 0036).

**Time, said BEFORE the start**: the 12-click shake of the whole main set (`--preset hits --shake`, 21 videos, 252 tasks) is estimated
by the app at ~8 h 55 min on the laptop - the user refused it (2026-11-28, run 0037 cancelled). Name the estimate before starting
anything over ~30 min and offer the short variant (exact click on the set, or shake on a few videos, ~25 min per video).

**4f. Reversed set (diagnosis, not a version)**: `videos/full_truncated_clean_rev` = the 16 benchmark videos played backwards with
their labels, built by `runs/kin_eval/tools/reverse_set.py full_truncated_clean 00 03 ...` (same encoder as exp_steady). Question it
answers: the rate of NEW losses grows ~10 x from the first fifth of a clip to the last (KIN14, runs 0031 / 0036: 2 -> 23-27 loss
starts per 1000 held frames) - is it the tracker ageing since the click, or the late frames being hard? Reversed, the late frames
come right after the click.
Answer (bench 0038, journal E16): the late frames are hard, the tracker does not age - reversed, 8 of 16 videos miss in the same zone of
the original video (parts 5-9 of 10) and then run cleanly on the original beginning; 5 of 16 lose the target and never return (pooled
F1 0.779 vs 0.885 forward). Target size does not explain the zone. Per-video map of misses along the original video: the snippet in E16's
analysis (frames.csv of both runs, reversed one flipped). Do not tune on reversed videos; open: what is in the hard zone, undoing a loss.
Loss split of KIN14 (journal E17, `runs/kin_eval/tools/loss_split.py <run> [<run with KIN13>]`): near / far / none are about a third each in
both directions, 23 episodes >= 1 s on the 16 forward videos, 23 % of the misses are flicker < 1 s - no single lever, do not pick videos by eye.
Backward check as a sign of a wrong box (`fb_check.py <run> <out.jsonl>`): 82.5 % of far stretches at 5 % alarms on hits, but 49 % alarms right
after a correct return and blind to a box that has sat on the wrong object > 2 s - it sees a change of object. No version made on it.
Before reading a 'forward = reversed' pattern as hard frames, rule out the labels (most rows are src=track); the user vouched for them here.

**4e. The second set: `videos/full_truncated_clean_steady2`** (user, 2026-11-28; replaces the automatic `..._steady`). 21 videos, the
cuts and the dropped videos chosen by the user by eye: `src/configs/steady2.json`, built by `python src/exp_steady.py --plan
src/configs/steady2.json` (untouched videos are copied byte for byte). Benchmark on it: the 16 videos 00 03 05 06 07 08 09 10 11
13 15 16 17 20 21 24 (04 is out). Changing a data set: marked check copies first (`runs/kin_eval/tools/steady_marked.py` -> `runs/steady/
<set>/marked`), then a per-video table of the verdicts, build after the user confirms. A fast answer = ONE model (the best), ~12 min;
the full comparison (5 models, ~1 h) only when asked. A version is accepted only when its gain shows on both sets.
Break tools: `break_after.py`, `break_ceiling.py` (what instant re-acquisition after the cuts would give), `reacq_trace.py` (why NCCM is
silent), `bench_line.py` (one video as a line per model), `kin_peek.py` (KIN from the inside around the target).

**4g. Heavy off-the-shelf tracker (screening, not a model of the app)**: `runs/kin_eval/tools/ext_samurai.py <bench run> <checkpoint> <out>
[seq ...]` with `runs/ext/venv_sam` (setup: `runs/ext/setup_sam.sh`) - SAMURAI on the tasks of a bench run, same click and hit rule.
ONE run at a time (8 GB card, 31 GB RAM). Git Bash turns an argument `/08` into a path - write `clean/08`. Result (E18): base_plus
0.870 at 6.5 fps, large 0.772 (takes a neighbour object at the click on 10 px targets); not real time -> dropped.

**4h. The target detector and the pair (E19)** - all in `runs/kin_eval/tools/`, data and weights in `runs/det/`:
`det_data.py` (images A = frame, B = frame + 2 frame differences; folds by video) -> `det_train.py <A|B> <fold> <epochs>` (65 min for 15
epochs, YOLOv8n-P2, 6.1 GB) -> `det_eval.py <A|B> <best.pt> <fold>` (held-out videos, benchmark hit rule, writes eval.jsonl) ->
`det_combine.py <eval.jsonl>` (rules with KIN14 from saved boxes, seconds). Read the detector by the benchmark hit rule, not by mAP50
(10 px boxes: 0.55 mAP50 was 84 % of targets found). B beats A (0.871 / 0.747): keep the differences. A detector's numbers count only
on videos outside its training fold. Do not propose a training whose answer is already known or does not change the next step
(user, 2026-11-29: "слишком много обучаешь, трата времени") - the agreed thing is built first, measured finer after.

**4i. KIN17 = KIN14 + the detector as a judge (E20, 2026-11-29) - NOT accepted.** `src/utils_detector_target.py` (weights not in git:
`runs/det/train/B_f0_n/weights/best.pt` or `DTC_TARGET_DET`) + `utils_tracker_combo` flag `judge`. Reference table, 16 videos, exact click,
laptop, run 0042 (0043 = the same + NCCM): NANO 0.744, NCCM 0.861, KIN14 0.885, KIN17 0.906 - a CEILING (the detector was trained on 12 of
the 16; on those 12 only 0.879 -> 0.894, on the 4 unseen 0.902 -> 0.934, almost all of it video 13). Alone KIN17 runs 48 ms = 21 fps
(videos: 24 fps), KIN14 ~16 ms. The user's verdict: a day lost, no gain, no real time. Lessons, apply them:
- BEFORE a costly line (training, a new component) fix the stop rule: an offline ceiling on the 16 reference videos of at least +0.04 AND
  real time (24 fps on the laptop), counted in <= 1 h from saved data. +0.03 on 4 videos was not worth a day.
- The user compares on the 16 reference videos, one table, all models, visible in Runs. Give that table; a number on a subset is not an answer.
- A learned part makes the reference number dishonest on its training videos: say so before training, plan the folds or new labelled videos.
- Say the run time and what is on the GPU before starting; stop a run the moment it stops answering the user's question.
Tools: `merge_runs.py <base run> <donor run> <model> [after]` - a new run folder = a copy of the base run + one model of another finished run
(same tasks, nothing recomputed, visible in Runs; timings of the donor are from another run - do not compare them);
`bench_files.py <out.jsonl> <models> <video.mp4> ...` - the benchmark's task and hit rule on files outside the store (check the lengths first:
excluded 25 / 26 are 11.5 k / 7.7 k frames). Excluded videos, partial: 04 0.636 -> 0.577 (the judge takes another object right after the click),
12 0.900 -> 0.919, 18 0.650 -> 0.861, 22 0.773 -> 0.769.

**5. Decide by the rule fixed in advance**: the new version is accepted if, on every dev video, its WORST case is not lower by
more than 0.02 and its spread (sd) is not higher, and its mean is higher on the majority of videos. A higher mean alone
does not count - one click's number is luck. Report "by the letter" honestly and add what the letter hides: KIN6 passed
with small_02 mean 0.648 -> 0.498 (stably wrong, sd 0.009); KIN8 failed on sd 0.029 vs 0.027 with mean and worst higher
on all three. The user picks the new best - do not change it or the defaults yourself.

**6. Journal**: fill the entry - version, commit, shake run, the table (mean / sd / worst per video per model), decision, one
line why. Rejected versions stay in the code and in the journal (we learn what does not work).

**7. Long runs**: run in the background, unbuffered (`-u` / PYTHONUNBUFFERED) into a log, and a Monitor on that log that
reports progress AND `Traceback|Error` AND the end. Do NOT build the monitor on `tail -F`: an `exit` inside the read loop ends
the loop, not `tail`, so the monitor and a `tail.exe` stay alive after the run (2026-11-27, twice). Poll instead, and stop:
`n=0; while :; do c=$(grep -c 'F1 ' LOG); [ $c -ge $((n+16)) ] && { n=$c; echo "done $c"; }; grep -m1 -E 'Traceback|Error' LOG && break;
grep -q DONE LOG && { echo DONE; break; }; sleep 20; done`. After the run: no monitor of it left, `Get-Process tail` empty.

**Data reality**: only the 3 `small/` videos are characteristic (the user's judgement; the ITC full videos are not). They are
the exam, not training data: a classifier trained on one of them is noise on the others (14-16 decision moments per video).
Prefer few-parameter rules and a reference taken from the target itself at the click. Classifier numbers do not transfer:
AUC over all windows is inflated by easy far clutter; what matters is top-1 at decision moments (0.88 with an oracle
reference), and one wrong decision costs hundreds of frames (0.9 per decision ^ 5 decisions ~ 0.6 per video).

**What the wide set showed (2026-11-28)**: the 3 small videos were crops of 17, 20, 21 - exactly the videos where KIN8 beats
NCCM; eight hand-tuned versions fitted three videos. Measure a guess before telling it: of three causes named from frames
for 05 / 10 / 15 / 16, the detector measurement (`det_on_target.py`) refuted two. Known causes, in the order found: HUD (fixed
by the clean copy, not by the tracker); 2-5 detector peaks on a target of 25-46 px (KIN9's fixed shrink did not fix it: the
targets change size); 81 % of the lost frames start without a gap or jerk (holding, not the choice).
Features (`feat_top1.py`, KIN8's tracks as candidates, oracle reference, leave-one-video-out, ~10 candidates, chance 0.25) -
top-1 with the reference 1 s / 3 s before: motion 0.57 / 0.52, profile (motion + brightness + size) 0.78 / 0.75, patch NCC
alone 0.77 / 0.70, profile + patch 0.86 / 0.79, + position 0.90 / 0.81; with a look-alike near at best 0.73 / 0.57. No feature
set makes a one-shot choice reliable: prefer holding frame to frame and evidence summed over time to a better one-shot rule.

**Fast iteration** (when only the choice logic changes, not the detector / tracker): a cache of the candidates (tracks and
their per-frame features) replayed with the new choice logic takes seconds instead of minutes - build it before a series of
selector-only hypotheses. Detector / tracker changes always need the full shake.

**Tools**: local, not in git: `runs/kin_eval/tools/` (diag_kin.py per-start segments and target switches, cands.py
candidate distances per frame, why.py why the profile does not learn, frames.py contact sheet with GT, hard.py top-1 by
feature set at decision moments; hold.py click every N frames and classify the first loss, accepts flag overrides like
`KIN6:reach_px=0`; trace.py per-frame state, distance to GT, nearest tracks; tgt.py follow the target track; who.py life of
given track ids; polarity.py target fades; scene_look.py look-alikes from the gap stand's scene cache). Args in their headers.
For a bench run (they read its frames.csv / results.json): bench_losses.py (misses by class hit / near / far / none and loss
episodes), bench_stuck.py (box on a fixed place of the image = HUD), bench_timeline.py (runs of hit / miss of one video),
bench_crops.py (zoomed frames, GT green, box red), det_on_target.py (does the detector see the target, how many peaks on it),
feat_top1.py (top-1 by feature set at decision moments; `collect` ~11 min for 17 videos, `report` seconds).
`src/exp_gaps.py` (gap benchmark), `src/exp_shake.py` (shake), `src/exp_kin_eval.py` (one video, which object the box was on, events),
`src/exp_kin_train.py` (selector training, by-rule split), `src/exp_kin_profiles.py` + `exp_kin_classify.py` (profiles,
separability), skill `synth-small` (synthetic videos, data sets).
