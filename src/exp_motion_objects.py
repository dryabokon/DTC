"""Experiment (not in Live, not in the benchmark): every MOVING object of a video, found without a detector.

    python src/exp_motion_objects.py --source campus [--max-frames 0] [--width 960]
    -> runs/motion[_x86]/NNNN/: video.mp4 (the source with plain boxes), tracks.csv, profiles.png, report.md, config.json

Idea: the profiling of the DTC pipeline (one crop per object, utils_DTC_pipeline.create_profiles) needs YOLO + DeepSORT, so
it only sees the classes YOLO knows. Here the objects come from motion and NanoTrack follows them:
  1. motion mask   frame t vs frame t-k, k frames back warped by the camera motion (LK on corners + RANSAC similarity), so
                   a panning camera does not light up the whole frame; threshold, close, connected components -> blobs
  2. NANO per blob a blob not covered by a live track starts a NanoTrack (Tracker_SOT with its edge / empty-box loss rules)
  3. evidence      a track collects motion hits (a blob overlaps its box); no hit for quiet_s seconds -> it ended
                   (the object stopped, or NANO slid onto the background); the frames after its last hit are dropped
  4. moving?       kept only if its centre travelled >= min_move in camera-compensated coordinates AND it had enough hits:
                   a blob from noise / flicker / a shadow edge holds still under NANO and never qualifies
  5. render        second pass over the video: every kept track over its whole life (from its first frame, not from the
                   moment it qualified), one colour, no ids
Duplicates (two tracks on one object, IoU > dup_iou) keep the older one.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, os.path.join(HERE, 'configs'), os.path.join(REPO, 'tools')):
    if p not in sys.path:
        sys.path.insert(0, p)
import utils_platform
import utils_sources
import utils_tracker_sot

RUNS_DIR = os.path.join(REPO, 'runs', 'motion' if utils_platform.IS_ARM else 'motion_x86')
DEFAULTS = dict(width=960,          # processing width (boxes are scaled back to the source for the video)
                k=2,                # frame gap of the difference
                diff_th=18,         # grey levels; raised to 4 x median |diff| on noisy frames
                close_px=9,         # closing kernel at the processing width: joins the edges of one object
                min_area=40,        # px at the processing width
                max_area_rel=0.15,  # a blob bigger than this share of the frame is a lighting / registration failure
                cover=0.3,          # a blob belongs to a track if this share of it lies inside the track's box
                quiet_s=1.0,        # no motion hit for this long -> the track ended
                min_hits=5,
                min_move_px=10,     # and at least move_rel x the box size (sqrt of area)
                move_rel=0.75,      # a flapping tape / swaying branch moves less than its own size
                size_ratio=4.0,     # a blob counts for a track only if their areas differ less than this (a group box
                                    # does not swallow the people splitting off it, and stops getting hits)
                dup_iou=0.5,
                max_tracks=80,
                bg=1,               # 1: background subtraction (MOG2, whole silhouettes) while the camera stands still, else
                                    # the frame difference; 0: always the difference
                static_px=0.5,      # camera motion per frame below this (px) counts as standing still
                bg_warm_s=2.0,      # MOG2 needs this long of a still camera before its mask is used
                snap=1,             # the drawn box = the track's motion blob when one matches it (IoU >= 0.3), else NANO's box
                nested=0)           # 1: per frame: drop group boxes and part boxes (see nested)
# ----------------------------------------------------------------------------------------------------------------------
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0
# ----------------------------------------------------------------------------------------------------------------------
def covered(blob, box):
    """Share of the blob's box inside box."""
    ix = max(0.0, min(blob[2], box[2]) - max(blob[0], box[0])); iy = max(0.0, min(blob[3], box[3]) - max(blob[1], box[1]))
    a = (blob[2] - blob[0]) * (blob[3] - blob[1])
    return ix * iy / a if a > 0 else 0.0
# ----------------------------------------------------------------------------------------------------------------------
def same_size(a, b, ratio):
    aa, ab = max(1.0, (a[2] - a[0]) * (a[3] - a[1])), max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return max(aa, ab) / min(aa, ab) < ratio
# ----------------------------------------------------------------------------------------------------------------------
def camera_motion(prev, cur):
    """2x3 similarity prev -> cur from tracked corners (identity if it cannot be estimated). Moving objects are outliers."""
    I = np.float32([[1, 0, 0], [0, 1, 0]])
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=12, blockSize=7)
    if pts is None or len(pts) < 12:
        return I
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 12:
        return I
    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or inl.sum() < 10:
        return I
    return M.astype(np.float32)
# ----------------------------------------------------------------------------------------------------------------------
def compose(A, B):
    """A after B for 2x3 affines."""
    A3 = np.vstack([A, [0, 0, 1]]); B3 = np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2].astype(np.float32)
# ----------------------------------------------------------------------------------------------------------------------
def motion_blobs(cur, old, M_old_to_cur, c):
    """Boxes [x1, y1, x2, y2] of what moved between old and cur after removing the camera motion; also the mask."""
    H, W = cur.shape
    warped = cv2.warpAffine(old, M_old_to_cur, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpAffine(np.full_like(old, 255), M_old_to_cur, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    d = cv2.absdiff(cur, warped)
    d[valid == 0] = 0
    th = max(c['diff_th'], 4.0 * float(np.median(d[valid > 0])) if (valid > 0).any() else c['diff_th'])
    m = (d > th).astype(np.uint8) * 255
    return blobs_from_mask(m, c), m
# ----------------------------------------------------------------------------------------------------------------------
def blobs_from_mask(m, c):
    H, W = m.shape
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k = c['close_px']
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= c['min_area'] and w * h <= c['max_area_rel'] * W * H:
            out.append([float(x), float(y), float(x + w), float(y + h)])
    return out
# ----------------------------------------------------------------------------------------------------------------------
class Track:
    def __init__(self, tid, frame_id, box, sot):
        self.id, self.sot = tid, sot
        self.first = self.last_hit = frame_id
        self.boxes = {frame_id: list(box)}      # processing-width pixels
        self.world = {frame_id: None}           # centre in camera-compensated coordinates
        self.hits = 1
        self.alive = True
        self.end_reason = None

    def size(self):
        b = self.boxes[max(self.boxes)]
        return float(np.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1]))))

    def travelled(self):
        w = [p for f, p in sorted(self.world.items()) if f <= self.last_hit and p is not None]
        if len(w) < 2:
            return 0.0
        w = np.array(w)
        return float(np.max(np.linalg.norm(w - w[0], axis=1)))
# ----------------------------------------------------------------------------------------------------------------------
class MotionObjects:
    """Pass 1: feed frames (BGR at the processing width) to step(); tracks() gives the kept ones."""
    def __init__(self, fps, cfg=None, models_dir=None):
        self.c = {**DEFAULTS, **(cfg or {})}
        self.fps = fps
        self.models_dir = models_dir or os.path.join(REPO, 'models')
        self.grays = deque(maxlen=self.c['k'] + 1)
        self.steps = deque(maxlen=self.c['k'])  # per-frame camera motion t-1 -> t
        self.G = np.float32([[1, 0, 0], [0, 1, 0]])   # first frame -> current frame
        self.live, self.done = [], []
        self.next_id = 0
        self.frame_id = -1
        self.ms = {'motion': 0.0, 'nano': 0.0}
        self.n_blobs = 0
        self.mog, self.still, self.bg_frames = None, 0, 0

    def _new_sot(self, frame, box):
        sot = utils_tracker_sot.Tracker_SOT(model='NANO', models_dir=self.models_dir, app_rel=0)   # no embedder: one ONNX net per track is enough
        with contextlib.redirect_stdout(io.StringIO()):
            ok = sot.start(frame, box)
        return sot if ok else None

    def _world(self, box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        Ginv = cv2.invertAffineTransform(self.G)
        return (float(Ginv[0, 0] * cx + Ginv[0, 1] * cy + Ginv[0, 2]), float(Ginv[1, 0] * cx + Ginv[1, 1] * cy + Ginv[1, 2]))

    def _end(self, t, reason):
        t.alive, t.end_reason = False, reason
        t.sot = None
        self.done.append(t)

    def step(self, frame):
        self.frame_id += 1
        f, c = self.frame_id, self.c
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        t0 = time.perf_counter()
        if self.grays:
            M = camera_motion(self.grays[-1], gray)
            self.steps.append(M)
            self.G = compose(M, self.G)
        self.grays.append(gray)
        blobs = []
        if c['bg']:
            M = self.steps[-1] if self.steps else np.float32([[1, 0, 0], [0, 1, 0]])
            H, W = gray.shape
            moved = float(np.hypot(M[0, 2], M[1, 2])) + float(np.abs(M[:, :2] - np.eye(2)).max()) * max(H, W)
            self.still = self.still + 1 if moved < c['static_px'] else 0
            if self.still == 0 or self.mog is None:
                self.mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
            fg = self.mog.apply(frame)
            if self.still >= c['bg_warm_s'] * self.fps:
                blobs = blobs_from_mask(((fg > 200) * 255).astype(np.uint8), c)
                self.bg_frames += 1
        if not blobs and not (c['bg'] and self.still >= c['bg_warm_s'] * self.fps) and len(self.grays) == self.grays.maxlen:
            M_old = np.float32([[1, 0, 0], [0, 1, 0]])
            for S in self.steps:
                M_old = compose(S, M_old)
            blobs, _ = motion_blobs(gray, self.grays[0], M_old, c)
        self.n_blobs += len(blobs)
        t1 = time.perf_counter()

        for t in list(self.live):
            with contextlib.redirect_stdout(io.StringIO()):
                box, _ = t.sot.update(frame)
            if box is None:
                if not t.sot.is_active:
                    self.live.remove(t); self._end(t, t.sot.stop_reason or 'lost')
                continue
            t.boxes[f] = [float(v) for v in box]
            t.world[f] = self._world(box)
        t2 = time.perf_counter()

        nano = {t.id: t.boxes[f] for t in self.live if f in t.boxes}   # NANO's boxes of this frame (before any snap)
        snap = {}                                                       # track id -> (iou, blob): the best blob of the track
        for b in blobs:
            owners = [t for t in self.live if t.id in nano and covered(b, nano[t.id]) >= c['cover'] and same_size(b, nano[t.id], c['size_ratio'])]
            for t in owners:
                if t.last_hit != f:
                    t.hits += 1
                    t.last_hit = f
                v = iou(b, nano[t.id])
                if v >= 0.3 and v > snap.get(t.id, (0, None))[0]:
                    snap[t.id] = (v, b)
            if not owners and len(self.live) < c['max_tracks']:
                sot = self._new_sot(frame, b)
                if sot is not None:
                    t = Track(self.next_id, f, sot.box, sot)
                    t.world[f] = self._world(sot.box)
                    self.next_id += 1
                    self.live.append(t)
        if c['snap']:
            for t in self.live:
                if t.id in snap:
                    t.boxes[f] = list(snap[t.id][1])
        self.ms['nano'] += (time.perf_counter() - t2 + t2 - t1) * 1000
        self.ms['motion'] += (t1 - t0) * 1000

        quiet = max(2, int(round(c['quiet_s'] * self.fps)))
        for t in list(self.live):
            if f - t.last_hit > quiet:
                self.live.remove(t); self._end(t, 'no motion')
        self.live.sort(key=lambda t: t.first)
        for i, a in enumerate(self.live):
            for b in self.live[i + 1:]:
                if b.alive and f in a.boxes and f in b.boxes and iou(a.boxes[f], b.boxes[f]) > c['dup_iou']:
                    # two tracks met on one object (people crossing, a group): the younger ends here but keeps its past
                    a.last_hit = max(a.last_hit, b.last_hit); b.last_hit = min(b.last_hit, f - 1)
                    self.live.remove(b); self._end(b, 'duplicate')
        return blobs

    def finish(self):
        for t in list(self.live):
            self._end(t, 'end of video')
        self.live = []

    def is_moving(self, t):
        return t.hits >= self.c['min_hits'] and \
            t.travelled() >= max(self.c['min_move_px'], self.c['move_rel'] * t.size())

    def tracks(self):
        """Kept tracks: {frame: box} up to the last motion hit (the tail after it is NANO sitting on background)."""
        out = []
        for t in self.done:
            if self.is_moving(t):
                out.append({'id': t.id, 'first': t.first, 'last': t.last_hit, 'hits': t.hits, 'travelled': round(t.travelled(), 1),
                            'end': t.end_reason, 'boxes': {f: b for f, b in t.boxes.items() if f <= t.last_hit}})
        return out
# ----------------------------------------------------------------------------------------------------------------------
# run folder, evaluation, rendering
# ----------------------------------------------------------------------------------------------------------------------
def new_run_dir():
    os.makedirs(RUNS_DIR, exist_ok=True)
    k = max([int(n) for n in os.listdir(RUNS_DIR) if n.isdigit()] + [0]) + 1
    d = os.path.join(RUNS_DIR, f'{k:04d}')
    os.makedirs(d)
    return d
# ----------------------------------------------------------------------------------------------------------------------
def nested(boxes, inside=0.7):
    """Per frame: a box holding >= 2 others is a group (dropped, its members stay); a box holding exactly one other has a
    part of its object as a second track (head, legs: the part is dropped)."""
    drop = set()
    for i, b in enumerate(boxes):
        held = [j for j, c in enumerate(boxes) if j != i and covered(c, b) >= inside]
        if len(held) >= 2:
            drop.add(i)
        elif len(held) == 1:
            drop.add(held[0])
    return [b for i, b in enumerate(boxes) if i not in drop]
# ----------------------------------------------------------------------------------------------------------------------
def per_frame(tracks, scale):
    """{frame: [box in source pixels]}, nested boxes cleaned (see nested)"""
    out = {}
    for t in tracks:
        for f, b in t['boxes'].items():
            out.setdefault(f, []).append([v / scale for v in b])
    return out
# ----------------------------------------------------------------------------------------------------------------------
def evaluate(pred, gt_path, n_frames, iou_th=0.3):
    """Against MOT ground truth (all objects, moving or not): box recall / precision at IoU >= iou_th (greedy per frame),
    and objects found = ground-truth ids matched in >= 50% of their frames. Says nothing about objects the truth lacks."""
    rows = {}
    for line in open(gt_path):
        p = line.strip().split(',')
        if len(p) < 6:
            continue
        f, tid, x, y, w, h = int(float(p[0])) - 1, int(float(p[1])), *[float(v) for v in p[2:6]]
        if w > 0 and h > 0 and f < n_frames:
            rows.setdefault(f, []).append((tid, [x, y, x + w, y + h]))
    tp = n_gt = n_pred = 0
    seen, hit = {}, {}
    for f in range(n_frames):
        g, P = rows.get(f, []), list(pred.get(f, []))
        n_gt += len(g); n_pred += len(P)
        pairs = sorted(((iou(gb, pb), i, j) for i, (_, gb) in enumerate(g) for j, pb in enumerate(P)), reverse=True)
        used_g, used_p = set(), set()
        for v, i, j in pairs:
            if v < iou_th:
                break
            if i not in used_g and j not in used_p:
                used_g.add(i); used_p.add(j)
        tp += len(used_g)
        for i, (tid, _) in enumerate(g):
            seen[tid] = seen.get(tid, 0) + 1
            hit[tid] = hit.get(tid, 0) + (i in used_g)
    found = sum(1 for k in seen if hit[k] >= 0.5 * seen[k])
    return {'iou_th': iou_th, 'gt_boxes': n_gt, 'pred_boxes': n_pred, 'recall': round(tp / n_gt, 3) if n_gt else None,
            'precision': round(tp / n_pred, 3) if n_pred else None, 'gt_objects': len(seen), 'objects_found_50pct': found}
# ----------------------------------------------------------------------------------------------------------------------
def render(src, out_path, pred, n_frames, fps):
    from bench_render import Encoder
    cap = cv2.VideoCapture(src)
    W, H = int(cap.get(3)), int(cap.get(4))
    th = max(2, W // 640)
    enc = Encoder(out_path, W, H, fps)
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        for b in pred.get(f, []):
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), th)
        enc.write(img)
    enc.close(); cap.release()
# ----------------------------------------------------------------------------------------------------------------------
def profiles(src, tracks, scale, out_path, cell=96, cols=12):
    """One crop per kept track (its largest box), like the pipeline's profiles: earliest first."""
    want = {}
    for t in tracks:
        f, b = max(t['boxes'].items(), key=lambda kv: (kv[1][2] - kv[1][0]) * (kv[1][3] - kv[1][1]))
        want.setdefault(f, []).append((t['first'], [int(v / scale) for v in b]))
    crops = []
    cap = cv2.VideoCapture(src)
    f = 0
    for target in sorted(want):
        while f <= target:
            ok, img = cap.read(); f += 1
            if not ok:
                break
        if not ok:
            break
        for first, (x1, y1, x2, y2) in want[target]:
            p = img[max(0, y1):y2, max(0, x1):x2]
            if p.size:
                s = cell / max(p.shape[:2])
                p = cv2.resize(p, (max(1, int(p.shape[1] * s)), max(1, int(p.shape[0] * s))))
                c = np.full((cell, cell, 3), 240, np.uint8)
                c[:p.shape[0], :p.shape[1]] = p
                crops.append((first, c))
    cap.release()
    if not crops:
        return 0
    crops = [c for _, c in sorted(crops, key=lambda x: x[0])]
    rows = [crops[i:i + cols] for i in range(0, len(crops), cols)]
    rows[-1] += [np.full((cell, cell, 3), 240, np.uint8)] * (cols - len(rows[-1]))
    cv2.imwrite(out_path, np.vstack([np.hstack(r) for r in rows]))
    return len(crops)
# ----------------------------------------------------------------------------------------------------------------------
def run(source, max_frames=0, cfg=None, run_dir=None):
    name, src, _ = utils_sources.resolve_source(source)
    gts = utils_sources.find_gt(src)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(total, max_frames) if max_frames else total
    M = MotionObjects(fps, cfg)
    run_dir = run_dir or new_run_dir()
    W0 = int(cap.get(3)); scale = min(1.0, M.c['width'] / W0)
    print(f'[motion ] {name}: {n} of {total} frames, {W0}px -> x{scale:.2f}, run {run_dir}')
    t0 = time.time(); f = 0
    while f < n:
        ok, img = cap.read()
        if not ok:
            break
        M.step(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img)
        f += 1
        if f % 200 == 0:
            print(f'[motion ] {f}/{n}  live {len(M.live)}  ended {len(M.done)}  {f / (time.time() - t0):.1f} fps')
    cap.release()
    n = f
    M.finish()
    tracks = M.tracks()
    secs = time.time() - t0
    pred = per_frame(tracks, scale)
    if M.c['nested']:
        pred = {f: nested(v) for f, v in pred.items()}

    render(src, os.path.join(run_dir, 'video.mp4'), pred, n, fps)
    n_prof = profiles(src, tracks, scale, os.path.join(run_dir, 'profiles.png'))
    with open(os.path.join(run_dir, 'tracks.csv'), 'w', encoding='utf-8') as fo:
        fo.write('frame,track,x1,y1,x2,y2\n')
        for t in tracks:
            for fr, b in sorted(t['boxes'].items()):
                fo.write(f'{fr},{t["id"]},' + ','.join(f'{v / scale:.1f}' for v in b) + '\n')
    ends = {}
    for t in M.done:
        ends[t.end_reason] = ends.get(t.end_reason, 0) + 1
    summary = {'source': name, 'video': src, 'frames': n, 'fps': round(fps, 2), 'width_processed': int(round(W0 * scale)),
               'platform': utils_platform.PLATFORM if hasattr(utils_platform, 'PLATFORM') else ('arm' if utils_platform.IS_ARM else 'x86'),
               'seconds': round(secs, 1), 'fps_processed': round(n / secs, 2) if secs else None,
               'ms_per_frame': {k: round(v / max(1, n), 1) for k, v in M.ms.items()},
               'blobs_per_frame': round(M.n_blobs / max(1, n), 2), 'frames_background_model': M.bg_frames, 'tracks_started': M.next_id, 'tracks_kept': len(tracks),
               'track_ends': ends, 'profiles': n_prof, 'config': M.c}
    mot = [p for p, k in gts if k == 'mot']
    if mot:
        summary['vs_ground_truth'] = evaluate(pred, mot[0], n)
    with open(os.path.join(run_dir, 'config.json'), 'w', encoding='utf-8') as fo:
        json.dump(summary, fo, indent=2, ensure_ascii=False)
    with open(os.path.join(run_dir, 'report.md'), 'w', encoding='utf-8') as fo:
        fo.write(f'# Moving objects: {name}\n\n```\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n```\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'config'}, indent=2, ensure_ascii=False))
    return run_dir, summary
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', required=True, help='alias, store name, or a video file')
    ap.add_argument('--max-frames', type=int, default=0, help='0 = the whole video')
    for k, v in DEFAULTS.items():
        ap.add_argument('--' + k.replace('_', '-'), type=type(v), default=v)
    a = ap.parse_args()
    run(a.source, a.max_frames, {k: getattr(a, k) for k in DEFAULTS})
