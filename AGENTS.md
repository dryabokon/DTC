# Agent instructions

Operational rules for any coding agent (Claude Code, Codex, ...) working in this repository. Keep this file short and
current: point to the docs instead of copying them, and fix a rule here the moment it goes stale. Longer, task-shaped
know-how lives in `.claude/skills/<name>/SKILL.md` (Claude Code loads them by their description; other agents: read the
file named below before doing that task).

## What this is

DTC = detection, tracking, classification. The app (`src/main.py`) grabs a source (video file, camera, RTSP), runs YOLO
detection / DeepSORT / click-to-track (SOT) and serves a web UI on port 8509 with tabs **Live · Benchmark · Runs · Label**.
The laptop (Windows) is where code is edited and where the harness (`dtc`) drives the app. Two platforms, one code base (x86 also runs on Ubuntu: the `.sh` twins of the `.bat` files):

| | ARM: Raspberry Pi 5 (8 GB, CPU only) | x86: this laptop (Windows) or an Ubuntu PC, CUDA if present |
|---|---|---|
| venv | `~/venv/p311_dtc` ← `infrastructure/build_me_arm.sh` + `requirements_arm.txt` | `<repo>\.venv` (or `DTC_VENV` / `DTC_PYTHON`) ← `infrastructure\build_me_x86.bat` (Ubuntu: `build_me_x86.sh`) + `requirements_x86.txt` |
| launcher | none since 2026-11-19 (x86 only; `dtc pi start` has no launcher to call) | `start_me.bat` / `stop_me.bat`, Ubuntu `start_me.sh` / `stop_me.sh`, harness `dtc.sh` (detector: `yolov8n.pt`) |
| harness | `dtc pi …`, `dtc test …`, `dtc bench …` (`harness/pi_app.py`, over SSH) | `dtc local …`, `dtc test … --local`, `dtc bench … --local` (`harness/local_app.py`) |
| code | the last *commit* (git → `dtc pi sync`) | the working tree as it is |
| cameras | `/dev/videoN` (PyAV, MJPEG), `csi://N` (picamera2) | webcam indices (`camera` = `0`, DirectShow; Ubuntu: `/dev/videoN` as on the Pi) |

Run-time differences live in `src/utils_platform.py` (process checks, detached children, platform name in `/status`);
start-up differences only in the launchers. Don't add `if platform` branches elsewhere in `src/` without need.

## Where the real docs live

- `README.md` — short overview: what the app does, labeling in brief, how to run it. The details live in the files below.
- `dtc.py` docstring — every harness command.
- `src/configs/config_common.py` — every app setting; each one is also a CLI flag (`--name value`).
- `src/utils_tracker_sot.py` — click-to-track models (`SOT_MODELS`: NANO default, VIT, SIAMBAN, SIAMFC, MIL), loss rules.
- `src/utils_tracker_reacq.py` — NCCM / NCCS: NANO + re-acquisition after a loss (whole-frame NCC search); benchmark-only models.
- `src/utils_tracker_cand.py` — Live only: NCCF (NCCS on a fast search, automatic) and CAND (up to 5 numbered candidates, the operator picks: click or keys 1-5); `DROPDOWN` = the Live list.
- `src/utils_bench.py`, `src/bench_worker.py`, `src/bench_render.py` — the SOT benchmark (method in their docstrings).
- `src/utils_label.py`, `src/static/label.js` — the Label tab: one object per frame, operator + tracker -> `<video>.gt.jsonl` next to the video.
- `src/utils_sources.py` — the video store `videos/` and its rules, what `--source` accepts (aliases, store names, cameras, URLs).
- `src/exp_hud_clean.py` — a copy of a store folder without the HUD (`videos/full_truncated` -> `videos/full_truncated_clean`), method in its docstring.
- `harness/` — `pi_app.py` (Pi control), `suites.py` (tests and `LIMITS`), `bench.py`, `datasets.py`; `infrastructure/pi.py`
  (find / sync / run on the Pi).

## Layout

| path | what | in git |
|---|---|---|
| `src/` | the app (Flask UI: `utils_UI_Flask.py`, `templates/index.html`, `static/bench.js`) | yes |
| `tools/` | submodule github.com/dryabokon/tools (DL wrappers, grabbers, drawing) — pinned commit | yes (submodule) |
| `videos/` | THE video store, every video alike (ours, public datasets, uploads, sim): copy a file in (any subfolder) and it is listed everywhere; ground truth next to it: `<name>.gt.jsonl` (one object) / `<name>.gt.txt` (MOT); aliases (`campus`, ...) in `utils_sources.ALIASES`; on the Pi via `dtc data push` (tests push what they need) | no |
| `models/` | tracker weights (nanotrack, vittrack, siamban) | yes |
| `datasets/_downloads/` | archives of public datasets (`dtc data prepare` -> `videos/`) | no |
| `runs/` | `runs/<suite>/NNNN/` test runs (laptop), `runs/sessions/`, `runs/bench/NNNN/` (Pi) | no |
| `.env` | Pi address / host key / user / password, `GH_PAT` | **never** |

## Hard rules

- **Git is the only way code reaches the Pi**: edit here → commit → push → `dtc pi sync`. Never edit files on the Pi
  (pscp, sed). Tests run the last *commit* on the Pi, not uncommitted changes. See `.claude/skills/ship-change`.
- Work on a feature branch; merge to `main` only when the user says so. Don't push or merge without being asked.
- **Never replace a working algorithm in place.** A new version is a new model name next to the old one (`KIN1`, `KIN2`, ...
  in the Benchmark list), and the working state is committed BEFORE the logic changes — the user must be able to run the
  old version against the new one. (2026-11-27: KIN's choice logic was rewritten uncommitted; the bench-0018 version was lost.)
- Never print, commit or send `.env` values. SSH to the Pi only after its host key matched `PI_HOSTKEY` (the harness does it).
  `.claude/settings.json` enforces part of these rules for Claude Code (deny `.env`, ask before push / merge / reset /
  rm -rf / edits in `videos/` `runs/` `datasets/`); change it together with this list. It guards only the Bash tool, not PowerShell.
- Don't delete or overwrite data you did not create (`videos/`, user datasets, frames, runs). Copy into scratch first.
- Don't change the user's VPN, routes or the Pi's network settings; never reactivate the Pi's only link remotely.
- Don't change defaults (e.g. the default SOT model) on your own — ask. Say what a measurement really measured.
- A benchmark or full test makes the Pi's fan loud; stop what you started (`dtc pi stop`, `dtc bench cancel`) when done.
  Same on the laptop (`dtc local stop`). Numbers from the laptop are not Pi numbers: say which platform measured them.

## AI usage policy

For people and agents alike; the hard rules above still apply.

- Tools: coding agents (Claude Code, Codex) and chat assistants may read and change this repository. They work through
  this file, `.claude/settings.json` and the skills; a new tool is added here before it is used.
- Data that must not reach an AI tool or any outside service: `.env` values (Pi password, host key, `GH_PAT`) and other
  secrets; videos, frames and labels from `videos/` that are not public datasets (the ITC set, team labels) — agents may
  process them locally (scripts, tests), but not paste or upload them to a chat, web page or external API.
- Review: AI-written changes go on a feature branch and pass the testing ladder below (and CI) like any change; a person
  reads the diff, pushes and merges — the agent does not push or merge on its own. A new algorithm is a new model name
  (hard rules), so AI changes can be compared with the old version before anyone adopts them.
- Claims: an agent says what a measurement really measured and on which platform; its word that something works does not
  replace the test or the benchmark.

## Testing ladder

1. local: `python -m unittest discover -s tests/unit -t .` (some tests skip without torch / PyAV), or `dtc test unit --local`
   (the x86 venv, nothing skips) — seconds. `ruff check .` (config in `pyproject.toml`) stays clean.
2. `dtc test unit` — the same on the Pi.
3. `dtc test smoke --local` (x86, working tree, no commit needed) while iterating; `dtc test smoke` (Pi) before every push
   that touches `src/`: app start, frames, SOT models, benchmark API, pause, detection. Local runs → `runs/<suite>_x86/`.
4. `dtc test integration [--sim] [--local]`, `dtc test quality` (Pi only) — when sources, grabbers or SOT loss rules change.
5. UI changes: open the page in Chrome and look (a syntax check misses runtime errors); `node --check src/static/bench.js`.

CI (`.github/workflows/ci.yml`, GitHub Actions) runs step 1 on every push / pull request with light dependencies: tests
that need torch, onnxruntime or videos in `videos/` (not in git) skip there. Green CI does not replace steps 1-5.
A test that needs a store video must `skipUnless` that video exists (see `tests/unit/test_sources.py`).

## Conventions

- Python: long lines (~150), `# ---...---` separators between functions, docstrings say *why*; English in code and UI.
- Files on Windows are CRLF in the working tree, LF in git (autocrlf) — patch scripts must keep the file's line endings;
  `*.sh` are always LF (`.gitattributes`) and executable in git (`git update-index --chmod=+x`).
- Reply to the user in Russian (their preference); keep UI text plain, numbers over judgement, no clutter.

## Skills (`.claude/skills/`)

| skill | use it to |
|---|---|
| `pi-access` | find / reach the Pi (cable, Wi-Fi, VPN through WSL), sync, start / stop the app, logs, UI URL |
| `ship-change` | the edit → test → commit → push → sync → smoke loop |
| `sot-bench` | run the click-to-track benchmark, read precision / recall / F1 / Gantt / clips, re-render clips |
| `add-dataset` | turn frames + Anti-UAV json or MOT data into a source with ground truth; screen many sequences fast |
| `known-issues` | the gotchas that already cost time (shell quoting, pkill, VPN, clock, idle pause, ...) |
| `unreal-rtsp` | use the Unreal game Night427 (packaged build on the PC) as an RTSP source `rtsp://<PC>:8554/stream` for the Pi |
| `kin-experiments` | try an idea on KIN: diagnosis, hypothesis, new model name, smoke, `dtc shake` on dev, gap benchmark `src/exp_gaps.py`, the wide set without HUD (`full_truncated_clean`), decision rule, journal `docs/kin_experiments.md` |
| `synth-small` | synthetic small-object videos (noise gap, look-alikes, crossings) with exact GT; the KIN tracker; which object a box was on |
