---
name: kin-experiments
description: The protocol for trying ideas on the small-object tracker (KIN1, KIN2, ...) - one hypothesis per version, a new model name per version, smoke test, shake benchmark (dtc shake) on the dev videos against the current best, a decision rule fixed in advance, and the experiments journal docs/kin_experiments.md. Use before changing KIN's logic or when the user asks to test a hypothesis, compare versions or check stability against the click.
---

# KIN experiments

Why a protocol: in one day we lost a working version (rewritten in place), sat an hour on a run that printed nothing
(buffered output), and called 0.37 a regression when it was the worst of 32 clicks. Every step below closes one of those.

**0. Diagnose before a version.** Find by frames why the best version fails (which start, which frame, what it picked
and why) before writing a hypothesis: five versions (E1-E5) guessed a cause and each won on one video and lost on another.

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
in every run since 3c693bb; KIN1 = runs/shake/0003). Ask the user before re-running one. Add `full_truncated/113(933)...` / `launch_8` (dev-small) when the change targets losses.
Never the holdouts (`exp_kin_train.HOLDOUT_1/2`): they were used once (2026-11-27) and are spent; a new exam needs new
labelled videos. Results: `runs/shake/NNNN/` (index.html: Overview / By start / By click).

**5. Decide by the rule fixed in advance**: the new version is accepted if, on every dev video, its WORST case is not lower by
more than 0.02 and its spread (sd) is not higher, and its mean is higher on the majority of videos. A higher mean alone
does not count - one click's number is luck.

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

**Fast iteration** (when only the choice logic changes, not the detector / tracker): a cache of the candidates (tracks and
their per-frame features) replayed with the new choice logic takes seconds instead of minutes - build it before a series of
selector-only hypotheses. Detector / tracker changes always need the full shake.

**Tools**: local, not in git: `runs/kin_eval/tools/` (diag_kin.py per-start segments and target switches, cands.py
candidate distances per frame, why.py why the profile does not learn, frames.py contact sheet with GT, hard.py top-1 by
feature set at decision moments). `src/exp_shake.py` (shake), `src/exp_kin_eval.py` (one video, which object the box was on, events),
`src/exp_kin_train.py` (selector training, by-rule split), `src/exp_kin_profiles.py` + `exp_kin_classify.py` (profiles,
separability), skill `synth-small` (synthetic videos, data sets).
