"""KIN: click-to-track for SMALL bright objects among look-alikes (videos/small, videos/synth). Benchmark-only model.

Why not NANO + an appearance search (NCCM/NCCS): a 10 px blob has no appearance - every look-alike matches the template as
well as the target. On synth_small_04_crossings NANO, VIT and NCCM all jump to the first object that flies through the
target (frame 41) and follow it out of the frame (runs/bench_x86/0016). What tells the blobs apart is how they MOVE.

Three parts:
  detector   - every bright blob of the frame: difference of Gaussians, local maxima above K x the robust noise level.
               A frame whose noise level jumps (signal loss: snow) is no frame: nothing is tracked or shown on it.
  tracker    - ALL blobs are tracked (constant-velocity Kalman + Hungarian assignment), each with a motion profile.
               When two tracks come close (a crossing, the blobs merge) their velocities are frozen: position is still
               corrected but the direction each had before the crossing carries it through, so on the split each track
               takes the blob that continues ITS motion.
  selector   - which track is ours. While tracked: the target track. When it is lost (gone, or a signal loss): every
               new track is a hypothesis, scored by how well its speed and turn rate match the target's profile (learned
               while it was tracked); a position gate applies only while the loss is short. Nothing is shown until one
               hypothesis is clearly best (abstain rather than guess), and for a while after a pick a much better one
               may still take over.
Limits: bright blobs on a smooth background only (sky); a look-alike that moves exactly like the target cannot be told
apart (synth 'twin' until it turns). Cost ~2-4 ms per 640x480 frame on x86, no GPU.
Interface as utils_tracker_sot.Tracker_SOT for bench_worker: start, update, is_active, stop_reason, model.
"""
import collections

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# ---- detector ---------------------------------------------------------------------------------------------------------
DOG_S1, DOG_S2 = 1.2, 5.0           # blob scale band (core sigma ~1.5..3 px)
PEAK_K = 6.0                         # peak > K x robust noise of the DoG (a floor: compressed video has almost no noise)
ABS_MIN = 2.0                        # ... and above this many grey levels
LOOKALIKE = 0.4                      # a candidate is at least this x as strong as the target (the rest is clutter / artefacts)
NEAR_FRAC, NEAR_R = 0.2, 3.0         # near the target's prediction (NEAR_R x its size) a weaker peak is still taken: it may fade
NMS = 7                              # local-maximum window, px
MAX_BLOBS = 60                       # the strongest this many peaks are kept
NOISE_JUMP = 3.0                     # DoG noise above this x its running median = a broken frame ...
GAP_FRAMES = 3                       # ... and this many in a row = signal loss: the old tracks are dropped
OVERLAY_DIFF, OVERLAY_R = 1.5, 5     # a peak whose 11x11 patch changed less than this (mean grey levels) over 1 s is HUD / overlay
                                     # (text, scales, icons on the ITC videos: hundreds of peaks brighter than the target)
# ---- tracker ------------------------------------------------------------------------------------------------------------
Q_ACC = 2.0                          # process noise (px / frame^2): real video shakes (small_02: target accel p50 2.2)
R_MEAS = 1.5                         # measurement noise (px)
GATE_CHI2 = 16.0                     # 4 sigma
GATE_MIN_PX = 4.0
CLOSE_PX = 10.0                      # two predictions closer than this = a crossing: freeze velocities
MAX_MISS = 8                         # frames a track coasts before it is dropped
CONFIRM = 3
# ---- selector -----------------------------------------------------------------------------------------------------------
SHOW_MISS = 2                        # the target box is still shown this many coasting frames
TURN_K = 6                           # turn rate over this many frames
PROFILE_MIN = 24                     # frames of the target before its profile counts
MIN_OBS = 12                         # frames a hypothesis needs before it can be picked
PICK_D, PICK_MARGIN = 6.0, 4.0       # max profile distance of a pick, and its lead over the next
SPEED_TOL, TURN_TOL = 0.6, 0.02      # px / frame, rad / frame: floors under the profile's spread
SHORT_GAP = 24                       # frames: below this the position gate (reach from the last seen place) is used
PROBATION = 48                       # frames after a pick: a clearly better hypothesis may take over, the profile does not learn
SWITCH_N, SWITCH_D, SWITCH_CUR = 24, 1.0, 1.5   # any time: the same other track fits the profile better by SWITCH_D for SWITCH_N
                                                # frames in a row while ours fits worse than SWITCH_CUR -> it is ours

GAP_CORR = 0.5                       # a noise jump is a signal loss only if the frame also lost its correlation with the last one
                                     # (snow: ~0; real textured clouds that raise the noise: 0.97+, video 113(933))
# ---- learned selector (models/kin_select.joblib from src/exp_kin_train.py) ----------------------------------------------
SEL_WIN, SEL_REF = 12, 24            # points (every 2nd observation): the candidate's last ~1 s, the target's ~2 s before it
SEL_EVERY = 6                        # frames between scorings
PICK_T, PICK_M = -1.0, 0.5           # lost: pick the best candidate if its logit > PICK_T and it leads the next by PICK_M
SWITCH_M, SWITCH_N = 2.0, 2          # tracking: another candidate beats ours by SWITCH_M in SWITCH_N scorings in a row -> it is ours
DROP_T, DROP_N = -2.0, 3             # tracking: ours scores below DROP_T in DROP_N scorings in a row -> it is not the target any more
SEL_PROBATION = 48                   # frames after a pick: the target's reference is not extended (a wrong pick must not become
                                     # the profile) and a clearly better candidate takes over at the first scoring
REL_NAMES = ['d_amp', 'd_size', 'd_speed', 'd_turn', 'd_straight', 'd_pos', 'gap']

# Versions are separate models (never rewrite one in place: the benchmark must be able to run the old one next to the new).
KIN_MODELS = {'KIN1': {'label': 'KIN1: blobs + motion profiles, hand-made choice (speed + turn)', 'pi_ms': 15, 'learned': False},
              'KIN2': {'label': 'KIN2: KIN1 + learned choice of the target (models/kin_select.joblib)', 'pi_ms': 20, 'learned': True},
              # E3: on small_02 KIN1 learnt its profile in 11-26 of ~200 frames (misses, a weak partner < CLOSE_PX, probation)
              'KIN3': {'label': 'KIN3: KIN1 whose motion profile also learns through short misses and weak neighbours', 'pi_ms': 15,
                       'learned': False, 'learn_miss': 2, 'weak_close': 0.6, 'learn_after': 24},
              # E5: the click's size set every search radius (KIN3 small_02: clicks of 80 % 0.50, 120 % 0.77)
              'KIN4': {'label': 'KIN4: KIN1 whose search radii come from the measured blob, not from the click size', 'pi_ms': 15,
                       'learned': False, 'size_from_blob': True},
              # E5: motion alone ranks the target first at 0.73 of the decision moments, brightness + size alone at 0.85
              'KIN5': {'label': 'KIN5: KIN1 whose choice also compares brightness and blob size with the target', 'pi_ms': 17,
                       'learned': False, 'look': True},
              # E6: without any gap KIN1 leaves the target because ANOTHER TRACK takes the target's blob (26 of 26 losses on the dev
              # videos, runs/kin_eval/tools/hold.py): a second peak on the same blob or a weak neighbour becomes a track, the two
              # are "a crossing" (velocities frozen), the newcomer wins the blob and the target track coasts away
              'KIN6': {'label': 'KIN6: KIN1 whose target track owns its blob (first pick of a blob as bright as it was, no freeze by a weak partner)',
                       'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0},
              # E7: on the camera jerk of small_02 (frame 208) KIN6's target track, having the first pick, took a HUD glyph that an
              # old track was sitting on and stayed there for 197 frames; KIN1 lost the target there and re-acquired it
              'KIN7': {'label': 'KIN7: KIN6 whose target track does not take a blob that an established track explains better',
                       'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0, 'yield_owned': True},
              # E8: after the jerk of small_02 the choice took a HUD glyph ("2143 m"): the glyph tracks are closer than CLOSE_PX to
              # each other, so their velocities are frozen and a static glyph "moves" at the 1.4 px / frame it once had - like the target
              'KIN8': {'label': 'KIN8: KIN7 + alibi: what was seen next to the target while it was tracked is never picked as the target',
                       'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0, 'yield_owned': True,
                       'alibi': True},
              # E9: on the clean wide set (bench 0025) KIN8 lost to NCCM on targets of 25-46 px: the detector (blob core 3-6 px)
              # gives 2-5 peaks on such a target (2+ in 63-97 % of frames; 1 peak on the 10-14 px targets where KIN8 is good), so
              # several tracks live on one object and the target track hops between them or is dropped
              'KIN9': {'label': 'KIN9: KIN8 on a frame shrunk so that the clicked target is one blob (targets of 16 px and more)',
                       'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0, 'yield_owned': True,
                       'alibi': True, 'one_blob_px': 12.0},
              # E14: in the decision data set (KIN8, 17 clean videos) the target is the brightest candidate in 79 % of the lost
              # events where it is among them, and whenever ONE candidate is 2 x brighter than every other it is the target:
              # 70 of 70 lost events, 1055 of 1056 while tracking (the learned score picks right in 55 %)
              'KIN13': {'label': 'KIN13: KIN8 + the one track twice as bright as every other is the target (if the clicked target was the brightest)',
                        'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0, 'yield_owned': True,
                        'alibi': True, 'dominant': 2.0},
              # E15: on a target of 14-30 px (04, frames 100-650) 2-4 tracks sit on the one object (the detector's several peaks),
              # equally bright - none is "twice as bright as every other" and none lives to MIN_OBS. Brightness is compared
              # between OBJECTS: tracks within dom_r px of the brightest one are the same object
              'KIN15': {'label': 'KIN15: KIN13 with brightness compared between objects (tracks within 24 px of the brightest are one object)',
                        'pi_ms': 15, 'learned': False, 'target_first': True, 'freeze_ratio': 0.6, 'reach_px': 12.0, 'yield_owned': True,
                        'alibi': True, 'dominant': 2.0, 'dom_r': 24.0, 'dom_hits': CONFIRM, 'dom_n': 6, 'dom_like': (0.4, 2.5)}}
# How the target's profile learns (KIN1 / KIN2 values; a version overrides them in KIN_MODELS):
LEARN_DEFAULTS = {'learn_miss': 0,        # the target may have coasted this many frames (its velocity samples are from real updates)
                  'weak_close': 0.0,      # a partner closer than CLOSE_PX does not block learning if weaker than this x the target
                  'learn_after': PROBATION,   # frames after a pick before the profile learns again
                  'size_from_blob': False,    # search radii from the blob measured at the click (KIN4) instead of the click box
                  'look': False,              # the profile distance also counts brightness and blob size vs the target (KIN5)
                  # KIN6, the association layer (0 / False = as KIN1):
                  'dedup_px': 0.0,            # a peak this close to a stronger peak is its shoulder, not a blob of its own
                  'target_first': False,      # the target track takes its blob (nearest in the gate AND as bright as it was) before the rest
                  'freeze_ratio': 0.0,        # a partner closer than CLOSE_PX freezes a track's velocity only if it is confirmed and at
                                              # least this x as strong (0: any partner does)
                  'reach_px': 0.0,            # a track takes a blob at most reach_px + REACH_MISS x its missed frames from its prediction
                                              # (0: the Kalman gate alone, which after 8 misses reaches 80 px)
                  'yield_owned': False,       # KIN7: the first pick skips a blob that fits (place + brightness) a track of >= MIN_OBS
                                              # frames better than it fits the target
                  'alibi': False,             # KIN8: tracks seen together with the clicked target are not candidates (see Kin._alibi)
                  'dominant': 0.0,            # KIN13: a track this x brighter than every other for DOM_N frames is taken as the target
                                              # (lost: picked; tracking another: switched to) - only when the tracked target itself
                                              # was the brightest in DOM_SHARE of at least DOM_MIN trusted frames (0: never)
                  'dom_r': 0.0,               # KIN15: tracks this close to the brightest one are the same object (0: every track is one)
                  'dom_hits': MIN_OBS,        # frames a track needs to take part in the brightness comparison
                  'dom_like': None,           # KIN15: (lo, hi) - instead of the 'was the brightest' statistic the dominant object must be
                                              # lo..hi x as bright as the target last was while tracked (04: clouds are brighter than the
                                              # target at the click, the statistic is 38 % and the rule stays off on the clear sky after)
                  'dom_n': 3,                 # frames in a row the same track (KIN15: the same place) must dominate
                  'one_blob_px': 0.0}         # KIN9: a click with a side of ONE_BLOB_FROM px or more -> everything runs on the frame
                                              # shrunk so that this side is one_blob_px (0: never; smaller clicks: as KIN8, exactly)
ONE_BLOB_FROM = 16.0
DOM_MIN, DOM_SHARE = 24, 0.8
ALIBI_N, ALIBI_PX = 12, 2 * CLOSE_PX  # frames a track was seen together with the target, at least this far from it
FIXED_N = 16                         # a peak on the same pixel (+-1) for this many frames more than it was absent = a fixed place (HUD)
FIXED_AMP = 0.7                      # the target takes a blob on a fixed place only if it is this x as bright as the target was
FRESH = 48                           # frames: velocity samples older than this say nothing about how a track moves now
REACH_MISS = 4.0
LOOK_TOL = 0.35                      # KIN5: log-ratio of brightness / blob size that counts as one unit of the profile distance
BLOB_K, BLOB_MIN, BLOB_MAX = 2.5, 12.0, 24.0   # KIN4: radius scale = BLOB_K x blob diameter, clipped (dev: diameter 5-8 px)
KIN_ALIASES = {'KIN': 'KIN2'}        # the name before the split (runs 0014-0019 used it): now the latest


# ----------------------------------------------------------------------------------------------------------------------
def _straight(P):
    """Net displacement / path length of points [[f, x, y, ...]]; NaN for a path under 1 px."""
    if len(P) < 2:
        return np.nan
    path = float(np.hypot(*np.diff(P[:, 1:3], axis=0).T).sum())
    return float(np.hypot(*(P[-1, 1:3] - P[0, 1:3]))) / path if path > 1 else np.nan


def _nmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def rel_features(W, R):
    """How a candidate's last ~1 s (W) compares with the target's ~2 s before it (R). Rows [f, x, y, speed, abs_turn, amp,
    size] every 2nd observation. The same code makes the training windows (exp_kin_train.py) and scores live candidates.
    -> list in REL_NAMES order (NaN where unknown), or None if R is too short."""
    W, R = np.asarray(W, float), np.asarray(R, float)
    if len(R) < 4 or len(W) < 4:
        return None
    gap = W[0, 0] - R[-1, 0]
    dt = max(1.0, R[-1, 0] - R[0, 0])
    vx, vy = (R[-1, 1] - R[0, 1]) / dt, (R[-1, 2] - R[0, 2]) / dt
    px, py = R[-1, 1] + vx * gap, R[-1, 2] + vy * gap
    rs = _nmean(R[:, 6])
    size = max(4.0, rs if np.isfinite(rs) else 8.0)
    ws = _nmean(W[:, 6])
    return [np.log(max(1e-3, _nmean(W[:, 5])) / max(1e-3, _nmean(R[:, 5]))),
            np.log(max(0.5, ws) / size) if np.isfinite(ws) else np.nan,
            _nmean(W[:, 3]) - _nmean(R[:, 3]),
            _nmean(W[:, 4]) - _nmean(R[:, 4]),
            _straight(W) - _straight(R),
            float(np.log1p(np.hypot(W[0, 1] - px, W[0, 2] - py) / (size + 0.5 * np.hypot(vx, vy) * gap))),
            float(np.log1p(max(0.0, gap)))]


def blob_size(g, bgr, x, y):
    """Diameter (px) of the pixels above half the peak over the local background (g, bgr: float grey, its 31x31 mean)."""
    xi, yi = int(round(x)), int(round(y))
    H, W = g.shape
    if not (6 <= xi < W - 6 and 6 <= yi < H - 6):
        return np.nan
    p = g[yi - 6:yi + 7, xi - 6:xi + 7] - bgr[yi - 6:yi + 7, xi - 6:xi + 7]
    pk = p[4:9, 4:9].max()
    if pk <= 1:
        return np.nan
    return float(2 * np.sqrt((p > 0.5 * pk).sum() / np.pi))


# ----------------------------------------------------------------------------------------------------------------------
class Detector:
    def __init__(self, fps=25.0):
        self.noise_hist = collections.deque(maxlen=50)
        self.greys = collections.deque(maxlen=int(round(fps)) + 1)     # for the overlay test: the frame ~1 s ago
        self.prev_small = None

    def __call__(self, g, amp_ref=None, focus=None, focus_r=0.0):
        """[(x, y, amp)] of bright blobs at least LOOKALIKE x amp_ref strong (near `focus` NEAR_FRAC x), strongest first,
        or None for a broken frame (noise jump)."""
        g8 = g
        g = g.astype(np.float32)
        d = cv2.GaussianBlur(g, (0, 0), DOG_S1) - cv2.GaussianBlur(g, (0, 0), DOG_S2)
        s = d[::4, ::4]
        noise = 1.4826 * float(np.median(np.abs(s - np.median(s)))) + 1e-3
        ref = float(np.median(self.noise_hist)) if len(self.noise_hist) >= 5 else noise
        small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        prev, self.prev_small = self.prev_small, small
        if noise > NOISE_JUMP * ref and (prev is None or prev.shape != small.shape
                                         or np.corrcoef(prev.ravel(), small.ravel())[0, 1] < GAP_CORR):
            return None
        self.noise_hist.append(noise)
        self.greys.append(g8)
        floor = max(PEAK_K * noise, ABS_MIN)
        low = max(floor, NEAR_FRAC * amp_ref) if amp_ref else floor
        high = max(floor, LOOKALIKE * amp_ref) if amp_ref else floor
        mx = cv2.dilate(d, np.ones((NMS, NMS), np.uint8))
        ys, xs = np.nonzero((d >= mx) & (d > low))
        a = d[ys, xs]
        near = np.hypot(xs - focus[0], ys - focus[1]) <= focus_r if focus is not None else np.zeros(len(xs), bool)
        keep = (a > high) | near
        if len(self.greys) == self.greys.maxlen:       # unchanged for 1 s = overlay (never the place we expect the target)
            ch = cv2.blur(cv2.absdiff(g8, self.greys[0]).astype(np.float32), (2 * OVERLAY_R + 1, 2 * OVERLAY_R + 1))
            keep &= near | (ch[ys, xs] >= OVERLAY_DIFF)
        ys, xs, a, near = ys[keep], xs[keep], a[keep], near[keep]
        far = np.nonzero(~near)[0]                     # the strongest MAX_BLOBS elsewhere + everything near the target
        sel = np.concatenate([np.nonzero(near)[0], far[np.argsort(-a[far])[:MAX_BLOBS]]]).astype(int)
        ys, xs = ys[sel], xs[sel]
        out = []
        H, W = d.shape
        for x, y in zip(xs, ys):
            if 1 <= x < W - 1 and 1 <= y < H - 1:          # sub-pixel peak: parabola through the neighbours
                l, c, r = d[y, x - 1], d[y, x], d[y, x + 1]
                u, b = d[y - 1, x], d[y + 1, x]
                dx = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) < 0 else 0.0
                dy = 0.5 * (u - b) / (u - 2 * c + b) if (u - 2 * c + b) < 0 else 0.0
                out.append((x + float(np.clip(dx, -0.5, 0.5)), y + float(np.clip(dy, -0.5, 0.5)), float(c)))
            else:
                out.append((float(x), float(y), float(d[y, x])))
        return out


# ----------------------------------------------------------------------------------------------------------------------
class Track:
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
    Q = Q_ACC ** 2 * np.array([[.25, 0, .5, 0], [0, .25, 0, .5], [.5, 0, 1, 0], [0, .5, 0, 1]], np.float64)
    R = R_MEAS ** 2 * np.eye(2)

    def __init__(self, tid, x, y, amp, n):
        self.id, self.born = tid, n
        self.x = np.array([x, y, 0, 0], np.float64)
        self.P = np.diag([1.0, 1.0, 9.0, 9.0])
        self.hits, self.miss, self.amp, self.last_amp = 1, 0, amp, amp
        self.vel = collections.deque(maxlen=64)            # (n, vx, vy) after real updates, for the profile
        self.hist = collections.deque(maxlen=64)           # [n, x, y, speed, abs_turn, amp, size] per real update (selector)
        self.theta = collections.deque(maxlen=7)           # headings of the last updates

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def S(self):
        return self.Hm @ self.P @ self.Hm.T + self.R

    def update(self, z, amp, n, freeze_v):
        v0 = self.x[2:].copy()
        y = np.asarray(z) - self.Hm @ self.x
        S = self.S()
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.Hm) @ self.P
        if freeze_v:
            self.x[2:] = v0
        self.hits, self.miss = self.hits + 1, 0
        self.amp = 0.9 * self.amp + 0.1 * amp
        self.last_amp = amp
        if not freeze_v and self.hits > 3:
            self.vel.append((n, self.x[2], self.x[3]))

    @property
    def pos(self):
        return self.x[0], self.x[1]

    def motion(self, last=None):
        """(speed, turn rate) over the last `last` velocity samples, or None."""
        v = list(self.vel)[-last:] if last else list(self.vel)
        if len(v) < TURN_K + 2:
            return None
        V = np.array([(a, b) for _, a, b in v])
        sp = float(np.hypot(V[:, 0], V[:, 1]).mean())
        th = np.unwrap(np.arctan2(V[:, 1], V[:, 0]))
        moving = np.hypot(V[:, 0], V[:, 1]) > 0.5
        om = float(np.mean(th[TURN_K:] - th[:-TURN_K]) / TURN_K) if moving.mean() > 0.8 else 0.0
        return sp, om


# ----------------------------------------------------------------------------------------------------------------------
class Kin:
    """Same interface as utils_tracker_sot.Tracker_SOT for bench_worker: start, update, is_active, stop_reason, model."""
    def __init__(self, model='KIN', models_dir=None, fps=25.0, selector=None):
        self.model, self.fps = model, float(fps) if fps and fps > 0 else 25.0
        self.stop_reason, self.active = None, False
        self.debug = []                                   # (n, state, target id) for the analysis scripts
        learned = KIN_MODELS[KIN_ALIASES.get(model, model)]['learned'] if KIN_ALIASES.get(model, model) in KIN_MODELS else True
        self.sel = selector if selector is not None else (load_selector(models_dir) if learned else None)   # None -> hand rules
        spec = KIN_MODELS.get(KIN_ALIASES.get(model, model), {})
        self.learn = {k: spec.get(k, v) for k, v in LEARN_DEFAULTS.items()}

    @property
    def is_active(self):
        return self.active

    # ------------------------------------------------------------------------------------------------------------------
    def start(self, frame, box):
        self.det, self.tracks, self.next_id, self.n = Detector(self.fps), {}, 0, 0
        side = max(box[2] - box[0], box[3] - box[1])
        self.k = side / self.learn['one_blob_px'] if self.learn['one_blob_px'] and side >= ONE_BLOB_FROM else 1.0
        frame, box = self._shrink(frame), [v / self.k for v in box]
        self.w, self.h = max(6.0, box[2] - box[0]), max(6.0, box[3] - box[1])
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        first = self.det(g, focus=(cx, cy), focus_r=max(self.w, self.h)) or []
        mine = [b for b in first if np.hypot(b[0] - cx, b[1] - cy) <= max(self.w, self.h)]
        self.amp0 = self.amp_ref = max(b[2] for b in mine) if mine else None    # how strong the target is: look-alikes are near it
        self.size = max(self.w, self.h)                                 # the scale of every search radius
        self.size_ref, self._sizes = None, {}                           # KIN5: the target's blob diameter; this frame's per track
        if self.learn['look'] and mine:
            bx, by, _ = max(mine, key=lambda b: b[2])
            gf = g.astype(np.float32)
            d = blob_size(gf, cv2.blur(gf, (31, 31)), bx, by)
            self.size_ref = float(d) if np.isfinite(d) else None
        if self.learn['size_from_blob'] and mine:
            bx, by, _ = max(mine, key=lambda b: b[2])
            gf = g.astype(np.float32)
            d = blob_size(gf, cv2.blur(gf, (31, 31)), bx, by)
            if np.isfinite(d):
                self.size = float(np.clip(BLOB_K * d, BLOB_MIN, BLOB_MAX))
        self.det = Detector(self.fps)
        blobs = self.det(g, self.amp_ref, (cx, cy), NEAR_R * self.size) or []
        for x, y, a in blobs:
            self._new(x, y, a)
        near = [t for t in self.tracks.values() if np.hypot(t.pos[0] - cx, t.pos[1] - cy) <= max(self.w, self.h)]
        if near:
            tgt = min(near, key=lambda t: np.hypot(t.pos[0] - cx, t.pos[1] - cy))
        else:
            tgt = self._new(cx, cy, 0.0)
        tgt.hits = CONFIRM
        self.target, self.state = tgt.id, 'track'
        self.prof = collections.deque(maxlen=int(10 * self.fps))      # (speed, turn) samples of the target
        self.amp_prof = collections.deque(maxlen=int(10 * self.fps))
        self.lost_at, self.last_pos, self.last_v, self.picked_at = None, (cx, cy), (0.0, 0.0), None
        self.rival = (None, 0)                                         # (track id, frames in a row it fits better)
        self.dom_amp = None                                            # KIN15: the target's brightness while it was last tracked (trusted)
        self.lead, self.dom = (None, 0), [0, 0]                        # KIN13: (dominant track id, frames in a row), [target was the brightest, of]
        self.broken = 0                                                # broken frames in a row
        self.thist = collections.deque(maxlen=4 * SEL_REF)             # the target's history rows (reference for the selector)
        self.sel_rival, self.sel_bad = (None, 0), 0
        self.co, self.alibi = {}, set()                                # KIN8, see _alibi
        self.stat = np.zeros(g.shape, np.float32)                      # how long each pixel has been a peak
        self.fixed = np.zeros(g.shape, bool)                           # fixed places (latched)
        self.active = True
        return True

    def _new(self, x, y, a):
        t = Track(self.next_id, x, y, a, self.n)
        self.tracks[t.id], self.next_id = t, self.next_id + 1
        return t

    # ------------------------------------------------------------------------------------------------------------------
    def _associate(self, blobs):
        L = self.learn
        if L['dedup_px'] > 0 and blobs:                    # strongest first: a weaker peak next to a kept one is dropped
            kept = []
            for b in sorted(blobs, key=lambda b: -b[2]):
                if all(np.hypot(b[0] - k[0], b[1] - k[1]) >= L['dedup_px'] for k in kept):
                    kept.append(b)
            blobs = kept
        ids = list(self.tracks)
        for i in ids:
            self.tracks[i].predict()
        P = np.array([self.tracks[i].pos for i in ids]) if ids else np.zeros((0, 2))
        close = set()
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if np.hypot(*(P[a] - P[b])) < CLOSE_PX:
                    if L['freeze_ratio'] > 0:
                        ta, tb = self.tracks[ids[a]], self.tracks[ids[b]]
                        if tb.hits >= CONFIRM and tb.amp >= L['freeze_ratio'] * ta.amp:
                            close.add(ids[a])
                        if ta.hits >= CONFIRM and ta.amp >= L['freeze_ratio'] * tb.amp:
                            close.add(ids[b])
                    else:
                        close.update((ids[a], ids[b]))
        used, upd = set(), set()
        if ids and blobs:
            Z = np.array([(x, y) for x, y, _ in blobs])
            C = np.full((len(ids), len(blobs)), 1e6)
            for r, i in enumerate(ids):
                t = self.tracks[i]
                Si = np.linalg.inv(t.S())
                dz = Z - P[r]
                m2 = np.einsum('ij,jk,ik->i', dz, Si, dz)
                dist = np.hypot(dz[:, 0], dz[:, 1])
                ok = (m2 < GATE_CHI2) | (dist < GATE_MIN_PX)
                if L['reach_px'] > 0:
                    ok &= dist <= L['reach_px'] + REACH_MISS * t.miss
                C[r, ok] = m2[ok]
            tgt = self.target if self.state == 'track' else None
            if L['target_first'] and tgt in self.tracks:
                r = ids.index(tgt)
                t = self.tracks[tgt]
                amp = np.array([b[2] for b in blobs])
                cost = C[r] + (np.log(np.maximum(amp, 1e-3) / max(t.amp, 1e-3)) / LOOK_TOL) ** 2
                cost[amp < LOOKALIKE * t.amp] = 1e6        # the target fades for 2-4 frames (small_02): coast, do not take a weak peak
                if L['alibi']:                              # a glyph the target passes by is not the target
                    for c2, (x2, y2, a2) in enumerate(blobs):
                        if a2 < FIXED_AMP * t.amp and self._on_fixed(x2, y2):
                            cost[c2] = 1e6
                if L['yield_owned']:
                    for r2, i2 in enumerate(ids):
                        u = self.tracks[i2]
                        if i2 != tgt and u.hits >= MIN_OBS and u.miss == 0:
                            cost[C[r2] + (np.log(np.maximum(amp, 1e-3) / max(u.amp, 1e-3)) / LOOK_TOL) ** 2 < cost] = 1e6
                c = int(np.argmin(cost))
                if cost[c] < 1e6:
                    t.update(blobs[c][:2], blobs[c][2], self.n, freeze_v=tgt in close)
                    used.add(c)
                    upd.add(tgt)
                    C[:, c] = 1e6
                C[r, :] = 1e6
            rows, cols = linear_sum_assignment(C)
            for r, c in zip(rows, cols):
                if C[r, c] >= 1e6:
                    continue
                i = ids[r]
                self.tracks[i].update(blobs[c][:2], blobs[c][2], self.n, freeze_v=i in close)
                used.add(c)
                upd.add(i)
        for i in ids:
            if i not in upd:
                self.tracks[i].miss += 1
                if self.tracks[i].miss > MAX_MISS:
                    del self.tracks[i]
        for c, (x, y, a) in enumerate(blobs):
            if c not in used:
                self._new(x, y, a)
        return close

    # ------------------------------------------------------------------------------------------------------------------
    def _profile(self):
        """(mean speed, sd, mean turn, sd) of the target while tracked, or None."""
        if len(self.prof) < PROFILE_MIN:
            return None
        A = np.array(self.prof)
        return A[:, 0].mean(), A[:, 0].std(), A[:, 1].mean(), A[:, 1].std()

    def _distance(self, t, prof):
        """How unlike the target's profile a track moves (~chi2 with 2 dof), or None if it is too young."""
        if t.hits < MIN_OBS:
            return None
        m = t.motion(last=MIN_OBS * 2)
        if m is None:
            return None
        sp, om = m
        if prof is None:
            return 0.0
        ms, ss, mo, so = prof
        d = ((sp - ms) / max(ss, SPEED_TOL)) ** 2 + ((om - mo) / max(so, TURN_TOL)) ** 2
        if self.learn['look']:
            if self.amp_ref:
                d += (np.log(max(t.amp, 1e-3) / self.amp_ref) / LOOK_TOL) ** 2
            sz = self._size_of(t)
            if self.size_ref and np.isfinite(sz):
                d += (np.log(max(sz, 0.5) / self.size_ref) / LOOK_TOL) ** 2
        return d

    def _size_of(self, t):
        """Blob diameter under a track in this frame (cached per frame; NaN near the border or on a flat patch)."""
        if t.id not in self._sizes:
            if self._bgr is None:
                self._bgr = cv2.blur(self._g, (31, 31))
            self._sizes[t.id] = blob_size(self._g, self._bgr, *t.pos)
        return self._sizes[t.id]

    def _box(self, t):
        x, y = t.pos
        return [v * self.k for v in (x - self.w / 2, y - self.h / 2, x + self.w / 2, y + self.h / 2)]

    def _shrink(self, frame):
        """KIN9: the frame at the scale where the clicked target is one blob (the box is returned at the full scale)."""
        if self.k == 1.0:
            return frame
        return cv2.resize(frame, None, fx=1 / self.k, fy=1 / self.k, interpolation=cv2.INTER_AREA)

    def _lose(self, why):
        self.state, self.lost_at, self.target, self.stop_reason = 'lost', self.n, None, why

    # ------------------------------------------------------------------------------------------------------------------
    def update(self, frame):
        self.n += 1
        t = self.tracks.get(self.target) if self.state == 'track' else None
        focus = (t.pos[0] + t.x[2], t.pos[1] + t.x[3]) if t is not None else None
        g8 = cv2.cvtColor(self._shrink(frame), cv2.COLOR_BGR2GRAY)
        self._g = g8.astype(np.float32)
        self._sizes, self._bgr = {}, None
        blobs = self.det(g8, self.amp_ref, focus, NEAR_R * self.size)
        if blobs is None:                                  # a broken frame is skipped; several in a row = signal loss,
            self.broken += 1                               # after which the old tracks are worthless
            if self.broken >= GAP_FRAMES and self.state != 'gap':
                if self.state == 'track':
                    self.lost_at = self.n - self.broken + 1
                self.state, self.target = 'gap', None
                self.tracks = {}
            self.debug.append((self.n, 'gap' if self.state == 'gap' else 'broken', self.target))
            return None, 0.0
        self.broken = 0
        if self.state == 'gap':
            self.state = 'lost'
        self._blobs = blobs
        close = self._associate(blobs)
        if self.learn['alibi']:
            self._alibi()
        if self.sel is not None:
            self._record(close)
        if self.sel is not None and len(self.thist) >= 8:
            return self._select(close)

        if self.state == 'track':
            t = self.tracks.get(self.target)
            if t is None:
                self._lose('target track dropped')
            else:
                self.last_pos, self.last_v = t.pos, (t.x[2], t.x[3])
                trusted = self.picked_at is None or self.n - self.picked_at >= PROBATION
                if self._may_learn(t, close):
                    m = t.motion(last=TURN_K + 4)
                    if m is not None:
                        self.prof.append(m)
                    if self.amp_ref:
                        self.amp_ref = float(np.clip(0.98 * self.amp_ref + 0.02 * t.amp, 0.5 * self.amp0, 2.0 * self.amp0))
                    if self.learn['look']:
                        d = self._size_of(t)
                        if np.isfinite(d):
                            self.size_ref = d if self.size_ref is None else 0.98 * self.size_ref + 0.02 * d
                self._maybe_switch(probation=not trusted)
                if self.learn['dominant']:
                    lead = self._leader(t if trusted and t.miss == 0 else None)
                    if lead is not None and lead.id != self.target:
                        self.target, self.picked_at, self.rival = lead.id, self.n, (None, 0)
                t = self.tracks.get(self.target)
                if t is not None and t.miss <= SHOW_MISS:
                    self.debug.append((self.n, 'track', t.id))
                    return self._box(t), 1.0
                self.debug.append((self.n, 'coast', self.target))
                return None, 0.0

        # lost: score every confirmed track that could be ours
        pick = self._choose()
        if self.learn['dominant']:
            lead = self._leader(None)
            pick = pick if pick is not None else lead
        if pick is not None:
            self.target, self.state, self.picked_at = pick.id, 'track', self.n
            self.debug.append((self.n, 'pick', pick.id))
            return self._box(pick), 0.5
        self.debug.append((self.n, 'lost', None))
        return None, 0.0

    def _leader(self, target):
        """KIN13. The track that may be taken as the target because it is `dominant` x brighter than every other one for DOM_N
        frames, or None. `target` (the trusted target track, when there is one) feeds the statistic that switches the rule
        on: it applies only to a target that was the brightest thing in the frame while it was tracked."""
        L = self.learn
        R = L['dom_r']
        c = sorted((t for t in self.tracks.values() if t.miss == 0 and t.hits >= L['dom_hits'] and not self._on_fixed(*t.pos)), key=lambda t: -t.amp)
        near = lambda t, p: R > 0 and np.hypot(t.pos[0] - p[0], t.pos[1] - p[1]) <= R
        if target is not None and c:
            self.dom[0] += c[0].id == target.id or near(target, c[0].pos)
            self.dom[1] += 1
            self.dom_amp = target.amp
        rest = [t for t in c[1:] if not near(t, c[0].pos)]
        if not c or (rest and c[0].amp < L['dominant'] * rest[0].amp):
            self.lead = (None, 0)
            return None
        if R > 0:                                           # the same PLACE dominates: the brightest of the tracks on one object changes
            same = self.lead[0] is not None and near(c[0], self.lead[0])
            self.lead = (c[0].pos, self.lead[1] + 1 if same else 1)
        else:
            self.lead = (c[0].id, self.lead[1] + 1 if self.lead[0] == c[0].id else 1)
        if self.lead[1] < L['dom_n']:
            return None
        if L['dom_like']:
            if not self.dom_amp or not L['dom_like'][0] * self.dom_amp <= c[0].amp <= L['dom_like'][1] * self.dom_amp:
                return None
        elif self.dom[1] < DOM_MIN or self.dom[0] < DOM_SHARE * self.dom[1]:
            return None
        if R <= 0:
            return None if c[0].id in self.alibi else c[0]
        cur = self.tracks.get(self.target) if self.state == 'track' else None
        if cur is not None and cur.miss <= SHOW_MISS and near(cur, c[0].pos):
            return cur                                      # ours is one of the tracks on the dominant object
        grp = [t for t in c if (t is c[0] or near(t, c[0].pos)) and t.id not in self.alibi]
        return max(grp, key=lambda t: t.hits) if grp else None

    def _alibi(self):
        """Who cannot be the target. Until the first loss the target track IS the clicked object, so
          - a track updated in the same frames, ALIBI_PX away from it, is another object: it has an alibi for as long as it
            lives (a look-alike that was already in the picture). The alibi ends if the two come within CLOSE_PX (a crossing
            may swap them);
          - a pixel that stays a peak for FIXED_N frames, away from the target, is a fixed place (a HUD glyph; a real object
            does not stand still to a pixel under a moving camera). It is remembered for good: tracks come and go on a glyph,
            hop between neighbouring glyphs and are born again after a signal loss.
        Neither is a candidate after a loss. After the first loss nothing is added: a wrong pick must not give the real target
        an alibi, and a lost target that hangs still in the picture must not become a fixed place."""
        t = self.tracks.get(self.target) if self.state == 'track' and self.picked_at is None else None
        if t is None or t.miss:
            return
        H, W = self.stat.shape
        self.stat -= 0.5
        for x, y, _ in self._blobs:
            if np.hypot(x - t.pos[0], y - t.pos[1]) >= CLOSE_PX:
                xi, yi = int(round(x)), int(round(y))
                self.stat[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2] += 1.5
        np.clip(self.stat, 0, 2 * FIXED_N, out=self.stat)
        self.fixed |= self.stat >= FIXED_N
        for u in self.tracks.values():
            if u.id == t.id or u.miss:
                continue
            d = np.hypot(u.pos[0] - t.pos[0], u.pos[1] - t.pos[1])
            if d < CLOSE_PX:
                self.co[u.id] = 0
                self.alibi.discard(u.id)
            elif d >= ALIBI_PX:
                self.co[u.id] = self.co.get(u.id, 0) + 1
                if self.co[u.id] >= ALIBI_N:
                    self.alibi.add(u.id)

    def _on_fixed(self, x, y):
        xi, yi = int(round(x)), int(round(y))
        return bool(0 <= yi < self.fixed.shape[0] and 0 <= xi < self.fixed.shape[1] and self.fixed[yi, xi])

    def _may_learn(self, t, close):
        """May this frame of the target extend its motion profile? KIN1: only a clean, trusted, uncrowded update. KIN3 also
        learns through short misses and next to a clearly weaker partner (clutter, a HUD label): otherwise on real video the
        profile is rarely ready when a re-acquisition needs it."""
        L = self.learn
        if self.picked_at is not None and self.n - self.picked_at < L['learn_after']:
            return False
        if t.miss > L['learn_miss']:
            return False
        if t.id in close:
            if L['weak_close'] <= 0:
                return False
            for u in self.tracks.values():
                if u.id != t.id and np.hypot(u.pos[0] - t.pos[0], u.pos[1] - t.pos[1]) < CLOSE_PX and u.amp >= L['weak_close'] * t.amp:
                    return False
        return True

    # ---- learned selector ----------------------------------------------------------------------------------------------
    def _record(self, close):
        """Per real update: [n, x, y, speed, abs_turn, amp, size] into the track's history (as exp_kin_profiles writes them)."""
        g = self._g
        bgr = cv2.blur(g, (31, 31))
        for t in self.tracks.values():
            if t.miss or t.born == self.n:
                continue
            vx, vy = t.x[2], t.x[3]
            sp = float(np.hypot(vx, vy))
            t.theta.append(np.arctan2(vy, vx))
            if len(t.theta) == t.theta.maxlen:
                th = np.unwrap(np.array(t.theta))
                turn = 0.0 if sp < 0.5 else abs(th[-1] - th[0]) / (len(th) - 1)
            else:
                turn = np.nan
            x, y = t.pos
            t.hist.append([self.n, x, y, sp, turn, t.last_amp, blob_size(g, bgr, x, y)])
        t = self.tracks.get(self.target) if self.state == 'track' else None
        on_probation = self.picked_at is not None and self.n - self.picked_at < SEL_PROBATION
        if t is not None and t.miss == 0 and t.id not in close and t.hist and t.hist[-1][0] == self.n and not on_probation:
            self.thist.append(list(t.hist[-1]))

    def _scores(self):
        """{track id: logit 'this is the target'} for every track with ~1 s of history, against the target's reference."""
        ids, X = [], []
        for t in self.tracks.values():
            if t.miss or len(t.hist) < 2 * SEL_WIN - 2:
                continue
            W = list(t.hist)[-(2 * SEL_WIN):][::-1][::2][::-1]
            R = [r for r in self.thist if r[0] < W[0][0]][-(2 * SEL_REF):][::-1][::2][::-1]
            f = rel_features(W, R)
            if f is not None:
                ids.append(t.id)
                X.append(f)
        if not ids:
            return {}
        p = np.clip(self.sel.predict_proba(np.array(X, float))[:, 1], 1e-6, 1 - 1e-6)
        return dict(zip(ids, np.log(p / (1 - p))))

    def _select(self, close):
        """Which track is ours, by the learned score. Tracking: keep ours unless another beats it clearly and repeatedly, or
        ours stops looking like the target. Lost: pick the clear best, else show nothing."""
        S = self._scores() if self.n % SEL_EVERY == 0 else None
        if self.state == 'track':
            t = self.tracks.get(self.target)
            if t is None:
                self._lose('target track dropped')
            else:
                if S:
                    cur = S.get(t.id)
                    others = sorted(((v, i) for i, v in S.items() if i != t.id), reverse=True)
                    if cur is not None:
                        self.sel_bad = self.sel_bad + 1 if cur < DROP_T else 0
                        if others and others[0][0] > PICK_T and others[0][0] - cur > SWITCH_M:
                            k = self.sel_rival[1] + 1 if self.sel_rival[0] == others[0][1] else 1
                            self.sel_rival = (others[0][1], k)
                            if k >= SWITCH_N or (self.picked_at is not None and self.n - self.picked_at < SEL_PROBATION):
                                self.target, self.sel_rival, self.sel_bad = others[0][1], (None, 0), 0
                                self.picked_at = self.n
                                t = self.tracks[self.target]
                        else:
                            self.sel_rival = (None, 0)
                    if self.sel_bad >= DROP_N:
                        self._lose('does not look like the target any more')
                        t = None
                if t is not None:
                    self.last_pos, self.last_v = t.pos, (t.x[2], t.x[3])
                    if t.miss <= SHOW_MISS:
                        self.debug.append((self.n, 'track', t.id))
                        return self._box(t), 1.0
                    self.debug.append((self.n, 'coast', self.target))
                    return None, 0.0
        if self.state != 'track' and S:
            best = sorted(((v, i) for i, v in S.items()), reverse=True)
            if best[0][0] > PICK_T and (len(best) == 1 or best[0][0] - best[1][0] > PICK_M):
                self.target, self.state, self.sel_rival, self.sel_bad = best[0][1], 'track', (None, 0), 0
                self.picked_at = self.n
                t = self.tracks[self.target]
                self.debug.append((self.n, 'pick', t.id))
                return self._box(t), 0.5
        self.debug.append((self.n, 'lost', None))
        return None, 0.0

    def _candidates(self):
        prof = self._profile()
        gap = self.n - (self.lost_at or self.n)
        out = []
        for t in self.tracks.values():
            if t.miss > 0:
                continue
            if self.learn['alibi'] and (t.id in self.alibi or self._on_fixed(*t.pos)       # KIN8: seen next to the target / a HUD place /
                                        or not t.vel or self.n - t.vel[-1][0] > FRESH):    # velocity frozen for so long that it says nothing
                continue
            if prof is None:                                # lost before a profile was learnt: brightness + place only
                if t.hits < MIN_OBS:
                    continue
                da = np.log(max(t.amp, 1e-3) / self.amp_ref) / 0.35 if self.amp_ref else 0.0
                reach = 3 * self.size + 4.0 * gap
                dp = np.hypot(t.pos[0] - self.last_pos[0], t.pos[1] - self.last_pos[1]) / reach
                out.append((da ** 2 + 4 * dp ** 2, t))
                continue
            d = self._distance(t, prof)
            if d is None:
                continue
            if gap < SHORT_GAP and prof is not None:        # a short loss: it cannot be far from where it was heading
                px = self.last_pos[0] + self.last_v[0] * gap
                py = self.last_pos[1] + self.last_v[1] * gap
                reach = 3 * self.size + (prof[0] + 2 * prof[1]) * gap
                if np.hypot(t.pos[0] - px, t.pos[1] - py) > reach:
                    continue
            out.append((d, t))
        return sorted(out, key=lambda p: p[0])

    def _choose(self):
        c = self._candidates()
        if not c or c[0][0] > PICK_D:
            return None
        if len(c) > 1 and c[1][0] - c[0][0] < PICK_MARGIN:
            return None
        return c[0][1]

    def _maybe_switch(self, probation):
        """Ours is the track that moves like the target. A track without a score this frame (merged in a crossing, too young)
        is never replaced: that is exactly when a look-alike sits on top of it."""
        c = self._candidates()
        cur = next((d for d, t in c if t.id == self.target), None)
        if not c or cur is None:
            self.rival = (None, 0)
            return
        best_d, best = c[0]
        if best.id == self.target or best_d > PICK_D:
            self.rival = (None, 0)
            return
        if probation and cur - best_d > 2 * PICK_MARGIN:
            self.target, self.picked_at, self.rival = best.id, self.n, (None, 0)
            return
        if cur >= SWITCH_CUR and cur - best_d >= SWITCH_D:
            k = self.rival[1] + 1 if self.rival[0] == best.id else 1
            self.rival = (best.id, k)
            if k >= SWITCH_N:
                self.target, self.picked_at, self.rival = best.id, self.n, (None, 0)
        else:
            self.rival = (None, 0)


# ----------------------------------------------------------------------------------------------------------------------
_SELECTORS = {}


def load_selector(models_dir):
    """The learned 'is this the target' model (models/kin_select.joblib), or None (then the hand rules are used)."""
    import os
    d = models_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
    path = os.path.join(d, 'kin_select.joblib')
    if path not in _SELECTORS:
        try:
            import joblib
            _SELECTORS[path] = joblib.load(path) if os.path.exists(path) else None
        except Exception as e:                      # no sklearn / joblib (the Pi): hand rules
            print(f'[ KIN ] selector not loaded: {e}', flush=True)
            _SELECTORS[path] = None
    return _SELECTORS[path]
