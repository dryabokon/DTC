---
name: sot-bench
description: Run and read the DTC click-to-track (SOT) benchmark on the Raspberry Pi - presets, models, sequences, precision/recall/F1/fps, the recall/precision Gantt charts and hit/miss clips in the Runs tab, re-rendering clips, pulling runs to the laptop. Use when comparing trackers or showing tracking quality.
---

# SOT benchmark

**Where**: web UI tab **Benchmark** (configure, readiness + time estimate, Run, progress with time left, Cancel) and
**Runs** (`runs/bench/NNNN/` on the Pi). Same from the laptop:
```
dtc bench run --preset quick|standard|full [--models NANO,VIT] [--seqs campus,antiuav_val/<seq>] [--objects 3|0] [--min-size 8] [--shake|--no-shake]
dtc bench list | pull [NNNN|all] | cancel        # pull copies the run (with clips) to runs/bench/NNNN on the laptop
```
Live video holds while a benchmark runs (fair timings) and resumes by itself. Only one benchmark at a time.

**Method** (also in `bench_worker.py`):
- Each object (the N smallest per video that are fully visible, >= min size px, for 50 frames) is tracked from its first
  full view to the end of its track, initialised once with its ground-truth box — as the app tracks (model + loss rules).
- Per frame: **hit** = box on the target (IoU >= 0.5, or centre within half the target size + 2 px — fair to tiny drones);
  **false positive** = a box not on the target; **miss** = the target without a box on it.
- precision = hit / (hit + fp), recall = hit / (hit + miss), F1; fps = 1000 / median ms of one update on the Pi.
- MOT ground truth (PETS, VisDrone) = one task per track ID; jumping to a neighbour counts as fp + miss.
- **Shake** (checkbox "shake the click" / `--shake`; off by default, on in the preset `hits`): every object is run 12 times -
  started +0 / +10 / +20 / +30 frames, click box 100 / 80 / 120 % - 12 x the time. The run adds F1 mean / sd / worst over
  those clicks (one click's F1 is luck), a table "F1 by click" (by start frame, by box size) and 12 Gantt rows per object.
  The clip shows the TYPICAL click (F1 the closest to the mean; marked in the Gantt, named in the clip's caption), not
  the best or the worst. A shifted click is not tried (it changed nothing in `dtc shake`); `dtc shake` stays the full
  32-click version for KIN experiments. A run without shake = the exact click = the column "exact click".
  When is it worth 12 x the time: with few videos or to judge ONE video (a single click is off by 0.05 on average there).
  On the 17 `hits` videos it changed little (run 0024, 2 h 50 min: winner different on 1 video, gap 0.215 -> 0.181) - compare
  models there with `--no-shake` (~6 min per model on the laptop).
- **HUD**: `videos/full_truncated` carries the HUD, `videos/full_truncated_clean` is the same set without it (same frames and
  ground truth; made by `python src/exp_hud_clean.py`). A tracker of small bright blobs sticks to glyphs (KIN8 0.577 with HUD,
  0.727 without; NCCM 0.815 / 0.829, exact click, laptop x86) - say which of the two folders a number is from.

**Reading a run**: models table (precision, recall, F1, fps), F1 by video, then the player: one video at a time, top to
bottom (user, 2026-11-28: not side by side) - the clip `video/<seq>__<model>.mp4` (left half recall boxes, right half precision
boxes), under it the recall Gantt (turquoise hit / red miss) over the precision Gantt (green hit / orange false positive; white
tick = the tracker dropped its box), all at the card's width, a playhead line at the clip's frame.
Typical picture: precision ~0.97+, recall limited by losses the tracker never recovers from (no re-detection yet).

**Facts worth knowing**
- Pi ms/frame: NANO ~12, VIT ~16, SIAMBAN ~45, SIAMFC ~400 (minutes per task — keep it out unless asked).
- `drone_ir` (videos/antiuav/IR): the camera pans in jerks (~40 px/frame at frames ~34/46/64) — every tracker loses it; not a
  fair showcase. Good showcase: run 0012 on `antiuav_val/*` (NANO F1 0.915 @ 81 fps).
- Sim recordings (`sim/*`) have 1–3 px targets: need `--min-size 2`.
- Re-make clips of a run without re-running: `dtc pi run "cd ~/sources/DTC/src && . ~/venv/p311_dtc/bin/activate && python bench_render.py ../runs/bench/NNNN"`.
- Runs older than results `version: 2` used other metrics; the UI says so — re-run to compare.
