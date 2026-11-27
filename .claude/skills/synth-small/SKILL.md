---
name: synth-small
description: Synthetic small-object videos for DTC (bright ~10 px blob over a grey cloudy sky, signal-loss noise, look-alike false candidates, crossings) with exact ground truth and per-object positions; the KIN tracker (blobs + motion profiles), the per-object failure analysis, candidate profiles + the target/not-target classifier, and the held-out check on the 27 ITC videos (videos/full_truncated). Use when making / changing synthetic test videos, or when working on tracking small objects among look-alikes (disambiguation, re-acquisition after a loss).
---

# Synthetic small objects + KIN

**Generator**: `python src/exp_synth_small.py [--only 1..4] [--seconds 20 5 20]` (x86 venv) -> `videos/synth/` (not in git):
| scene | target | false candidates |
|---|---|---|
| `synth_small_01_circles` | circles + drift | 3: static, drifter, blinker |
| `synth_small_02_eight` | figure eight | 6: + crosser, dim blob, streaker |
| `synth_small_03_erratic` | changing orbit | 10 |
| `synth_small_04_crossings` | circles | look-alikes fly THROUGH the target every ~2.5 s; at the return after the noise: crossers, a ghost parked at the last-seen place, a twin flying beside it for 2 s |
640x480, 24 fps, 45 s; frames 480..599 = snow (signal loss, GT `absent`). Per video: `.gt.jsonl` (exact boxes, src `manual`),
`.objects.jsonl` (every blob per frame, id 0 = target), scene 4 also `.events.json` (crossing frames + kinds).
Scenes 1-3 are bit-identical on re-render (scene 4 has its own rng): keep it so when adding scenes - append, use a new rng.
Measured on videos/small/*: GT box median 10-13 px, core ~6-8 px with a dark halo; synth matches that.

**Which object was the box on**: `python src/exp_kin_eval.py synth/synth_small_04_crossings [--model KIN|NANO|NCCM] [--quiet]`
- same hit / fp / fn rule as the benchmark (`bench_worker.frame_state`), plus segments `a..b=<id>:<kind>` and each event's outcome.
  Seconds per video, no app needed; the benchmark (`dtc bench run --local --models KIN,... --seqs ...`) stays the reference.
  Cyrillic sequence names (small_02): run python with `PYTHONUTF8=1`.

**KIN1 ... KIN8** (`src/utils_tracker_kin.py`, benchmark-only, all in the Benchmark list; `KIN` = alias of KIN2; KIN1 is the
accepted best, KIN3-KIN5 = KIN1 + one change each in the choice, KIN6-KIN8 = KIN1 + changes in the association layer
(target track owns its blob / yields to an established track / alibi), see `docs/kin_experiments.md` and skill `kin-experiments`): KIN1 picks the
target by hand rules (speed + turn profile), KIN2 by the learned selector `models/kin_select.joblib` (`src/exp_kin_train.py`:
trained on synth + dev-small + train-other, holdouts never read; reference profile aged 0-6 s). Common: DoG blob detector (threshold relative to the
target's own strength), Kalman + Hungarian over ALL blobs (velocities frozen while two tracks cross), target picked by its
speed / turn-rate profile after a loss, abstains while ambiguous. ~6-8 ms / 640x480 frame on x86 CPU. Read its docstring.

**Profiles of every candidate track + the page**:
`python src/exp_kin_profiles.py <seq> ...` -> `runs/profiles/profiles.json` (per track: trajectory, speed / turn / straightness /
accel / brightness / size per frame, crops, true label; per video: AUC of each feature target vs the rest over 1 s windows), then
`python src/exp_kin_report.py [--bench runs/bench_x86/NNNN]` -> `runs/profiles/index.html` (opens from disk) + `artifact.html`.
The page is built with the `report` skill (`D:\source\digits\skills-for-agents\skills\report`: light/dark, verdict, KPIs, tables,
`tabs` - added 2026-11-27); check it with its `shot` command in both themes (a tab: `file_url(...) + '#tab-v3'`).

**Held-out check on real videos**: `videos/full_truncated/` (27 ITC videos, see skill `add-dataset`). Freeze KIN, run it once
(`exp_kin_eval.py` on every `full_truncated/<stem>` - stricter: scores to the end of the video; then `dtc bench run --local
--models KIN --objects 1 --seqs <ids>`; list the ids with `utils_bench.sequences()`, ids starting with `full_truncated/`).
Only 7 of 27 targets are <= 15 px; many are 20-80 px (out of KIN's design: a point blob, fixed box size).
Run 0019 = KIN frozen as of bench 0018 on the UNcropped full/: F1 ~0 everywhere (HUD).

**Is a candidate the target - classifier**: `python src/exp_kin_classify.py profiles.json profiles_full.json` (profiles from
`exp_kin_profiles.py synth/ small/` and `... full_truncated/ --out profiles_full.json`). Sample = 1 s window of a track,
label = on the target; ABS features (video-normalised) and REL (vs the ground-truth target's last 2 s: an oracle profile);
leave-one-video-out (small_* skipped: they are crops of full videos); AUC + top-1 / margin at decision moments (other
candidates near the target). -> `runs/profiles/classify.json`.

**Lessons (cost time)**
- Dev videos that were cropped hide what the originals have: the HUD broke KIN on every ITC original (0019).
- A detector that keeps only the N strongest peaks must always keep the ones near the target's predicted place.
- KIN lost before it learnt a profile scored every candidate 0 and abstained to the end of the video: keep a fallback
  (brightness + place).
- NANO / VIT / NCCM all jump at the first crossing (frame 41 of scene 4: runs/bench_x86/0016) - appearance cannot separate 10 px blobs.
- Synthetic success is partly by construction (crossers straight, target curved): ALWAYS check `videos/small/*` too.
- Real video is compressed: MAD noise of the DoG ~0.1, so a k x noise threshold lets hundreds of artefacts through; count-based
  "garbage frame" rules then fire on normal frames. Real camera shake: target accel p50 2.2 px/frame^2 (synth ~0.2).
- Real-video F1 jumps 0.4 <-> 0.8 between neighbouring parameters (one wrong decision flips a long stretch): don't tune on 3 videos.
- For parameter sweeps cache the decoded frames once and set module constants (`Track.Q` / `Track.R` are computed at import).
