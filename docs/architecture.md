# DTC architecture

What the parts are, how a frame and a result move between them, and where the boundaries are. Settings, commands and
methods are documented in the code; this page links to them instead of repeating them (see also `AGENTS.md`, `README.md`).

## Two sides

```
 laptop (Windows / Ubuntu)                                  target: Raspberry Pi 5 (ARM, CPU) or this x86 PC (CUDA if present)
 ─────────────────────────                                  ──────────────────────────────────────────────────────────────────
 dtc.py  ── harness/pi_app.py ── infrastructure/pi.py ─SSH─▶ git checkout of the last commit (dtc pi sync)
        └─ harness/local_app.py ──────── local process ────▶ the working tree as it is, in the x86 venv
 harness/suites.py, bench.py, shake.py, datasets.py          src/main.py  (one app process, web UI on :8509)
 runs/<suite>[_x86]/NNNN  ◀── pulled artifacts, metrics ──   runs/sessions, runs/bench[_x86], runs/labels
 browser ─────────────────────── HTTP :8509 ───────────────▶ Flask (src/utils_UI_Flask.py)
```

- **The app** (`src/`) is the product: it runs on the target, reads a video source and serves the web UI.
- **The harness** (`dtc.py`, `harness/`, `infrastructure/pi.py`) runs on the laptop and only drives the app: start / stop,
  HTTP calls, logs, copying run folders back. It never imports the app's pipeline; it talks to it over SSH and HTTP
  (Pi) or a local child process and HTTP (x86) through the same interface (`pi_app.Pi` / `local_app.Local`).
- Code reaches the Pi only through git (`dtc pi sync`); the laptop target runs uncommitted code.

## The app process (`src/main.py`)

```
                  ┌──────────── main thread: Experimentor.run_experiment (src/utils_experiment_ops.py) ───────────┐
 source ─▶ Grabber ─▶ grab_and_process ─▶ Pipeliner (src/utils_DTC_pipeline.py)                                    │
 (file, camera,  │                         ├─ SOT active?  sot_step → Tracker_SOT / Live trackers → one box         │
  RTSP, csi://)  │                         └─ otherwise    detector (YOLO) → MOT tracker (DeepSORT / YOLO / BoxMOT)  │
                 │                                         → matching, lifetimes, optional classifier                │
                 │                       ─▶ drawn frame ─▶ WebApp.set_image ─▶ /video_feed (MJPEG) ─▶ browser       │
                 │                       ─▶ per-frame rows ─▶ df_track.csv, video ─▶ runs/sessions/NNNN/ (on close) │
                 └──────────────────────────────────────────────────────────────────────────────────────────────────┘
   Flask thread (daemon): routes of the Live / Benchmark / Runs / Label tabs; puts requests into the main thread's
   queues (click, model, source switch, key) - the main thread applies them between frames.
   bench_worker.py: a separate process per benchmark run.
```

| component | file(s) | job |
|---|---|---|
| entry point | `src/main.py` | builds the config, resolves `--source`, runs the Experimentor, always writes the report on exit |
| config | `src/configs/config_common.py`, `config_pipe00.py` | every setting, each also a CLI flag; presets per source kind |
| sources | `src/utils_sources.py` | the video store `videos/`, aliases, ground-truth sidecars (`.gt.jsonl` / `.gt.txt`), what `--source` accepts |
| grabbers | `src/utils_grabber_av.py` (PyAV: files, URLs, V4L2 / DirectShow), `utils_grabber_csi.py` (picamera2), `tools/` `tools_grabber` (offline / other) | latest frame, paced to the source fps, re-open on errors, downscale wide frames, pause |
| run loop | `src/utils_experiment_ops.py` (`Experimentor`) | one frame at a time; source switching; holds while a benchmark runs or nobody watches; output folder and report |
| pipeline | `src/utils_DTC_pipeline.py` (`Pipeliner`) | detection + MOT tracking + drawing, or click-to-track (SOT) instead |
| click-to-track | `src/utils_tracker_sot.py` (`Tracker_SOT`, `SOT_MODELS`), `utils_tracker_cand.py` (NCCF, CAND: Live only) | one object from a click / box, the app's loss rules |
| research trackers | `src/utils_tracker_reacq.py` (NCCM, NCCS), `utils_tracker_kin.py` (KIN*), `utils_tracker_combo.py`, `utils_detector_target.py` | benchmark-only models, same interface as `Tracker_SOT` |
| web UI | `src/utils_UI_Flask.py`, `templates/index.html`, `static/bench.js`, `static/label.js` | routes, MJPEG stream, tabs |
| labeling | `src/utils_label.py` | Label tab session: decodes a video once into a frame cache, operator key frames + tracker → `<video>.gt.jsonl` |
| benchmark | `src/utils_bench.py` (plan, start, read), `bench_worker.py` (executor), `bench_render.py` (clips) | one-pass SOT evaluation on videos with ground truth |
| platform | `src/utils_platform.py` | the only place for Pi / Windows / Linux run-time differences |
| shared library | `tools/` (submodule, pinned) | DL wrappers (YOLO, DeepSORT, SiamFC, SiamBAN), drawing, IO, heartbeat, profiler |
| experiments | `src/exp_*.py` | one-off research scripts (KIN, gaps, shake, HUD removal); not imported by the app |

### Threads and processes

- **Main thread** owns the grabber, the pipeline and the tracker state. Nothing else touches them: the Flask thread
  only leaves requests (`update_ROI`, `request_sot_model`, `request_source`, key presses) behind a lock, and the main
  thread takes them at the next frame. This keeps tracker code single-threaded.
- **Flask thread** (daemon, so a crash never leaves the port taken) serves the page, the MJPEG stream and the JSON APIs.
  The Label tab runs its own session (`utils_label`) from these routes: it reads frames by number from its cache and
  does not use the Live grabber.
- **bench_worker.py** is a detached child process (`utils_bench.start`). The UI and `dtc bench` only start it, read its
  `progress.json` and cancel it (SIGTERM: on Linux / the Pi partial results are kept; on Windows it is TerminateProcess, no partial results). While it runs, Live processing holds, so its timings are fair.
- The grabber may decode in its own thread (PyAV) and hands over only the latest frame.

## Data

| what | where | written by | read by |
|---|---|---|---|
| videos (all sources alike) | `videos/**` (not in git; on the Pi via `dtc data push`) | the user, `harness/datasets.py`, uploads, sim | `utils_sources`: Live, Label, Benchmark, `--source` |
| ground truth | `<video>.gt.jsonl` (one object), `<video>.gt.txt` (MOT), `<video>.label.json` | Label tab, dataset import | benchmark, Live overlay |
| tracker weights | `models/` (in git), target detector `runs/det/...` (not in git) | training elsewhere (DTC_Training) | `Tracker_SOT`, `utils_detector_target` |
| Live session | `runs/sessions/NNNN/`: `df_track.csv`, config, timings, video | `Experimentor.construct_report` | the user |
| benchmark run | `runs/bench/NNNN/` (Pi), `runs/bench_x86/NNNN/` (x86): `config.json`, `progress.json`, `frames.csv`, `results.json`, `report.md`, `video/` | `bench_worker.py`, `bench_render.py` | Runs tab, `dtc bench pull` |
| label frame cache | `runs/labels/<name>/frames/` | `utils_label` | Label tab |
| test runs | `runs/<suite>/NNNN/` (laptop; `_x86` for local): `manifest.json`, `metrics.json`, `report.md`, `log.txt` | `harness/suites.py`, `harness/runs.py` | the next run of the suite (metrics compared per platform) |
| secrets | `.env` (Pi address, host key, user, password, `GH_PAT`) | the user | `infrastructure/pi.py`, never committed |

## Boundaries and rules that keep them

- **App ↔ harness:** the harness uses only the app's CLI, HTTP API (`/status`, `/bench/*`, `/mouse_click`, ...) and run
  folders. A change to a route or a run-folder file is a change to the harness's contract: `harness/suites.py` tests it.
- **Live ↔ benchmark:** a benchmark model is the app's tracker with the app's loss rules (`utils_bench.make_tracker`),
  run in another process on the same decoded frames; research models (NCCM, KIN*, ...) live only in the benchmark list.
  A new algorithm version is a new model name next to the old one, never an in-place change.
- **Platform:** `utils_platform.py` at run time, the launchers (`start_me.*`) and build scripts (`infrastructure/build_me_*`)
  at start-up; nowhere else in `src/`.
- **Pi trust:** every SSH connection must present `PI_HOSTKEY` (`infrastructure/pi.py`), whatever network it was found on.
- **Data stays out of git:** `videos/`, `runs/`, `datasets/_downloads/` are ignored; `tools/` is a pinned submodule.

## Key dependencies

OpenCV (NanoTrack / VitTrack via ONNX, MIL, drawing), PyAV (decoding), Ultralytics YOLO + torch (detector; CUDA on x86),
DeepSORT / SiamFC / SiamBAN wrappers from `tools/DL`, ONNX Runtime (SBAN_* models), Flask, pandas / NumPy / SciPy,
picamera2 on the Pi (system package: the ARM venv is built with `--system-site-packages`). Pinned per platform in
`infrastructure/requirements_arm.txt` and `requirements_x86.txt`.
