# Profiles of ALL candidate tracks (KIN's tracker layer) with their true identity, for looking at them and choosing the
# disambiguation features from data rather than by tuning F1. Per track: trajectory, per-frame features, a few crops
# (what it looked like), a summary; per video: how well each feature separates the target from the rest (AUC).
#   truth: synth -> <video>.objects.jsonl (target / crosser / ghost / twin / static ...); real -> the GT box (target / other)
# Output: runs/profiles/profiles.json (all videos; the page reads it) + one json per video.
#
#   python src/exp_kin_profiles.py synth/synth_small_04_crossings small/small_03_launch_2 ...
import argparse
import base64
import collections
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils_tracker_kin as K

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'runs', 'profiles')
MIN_OBS = 12                         # shorter tracks are flicker, not candidates
MAX_TRACKS = 120                     # per video, the longest (the target-labelled ones always)
WIN = 24                             # frames of one window = what the disambiguator sees (~1 s)
CROP = 12                            # crop half size, px
CROP_EVERY, CROPS = 12, 6
FEATURES = ['speed', 'rel_speed', 'turn', 'abs_turn', 'straight', 'accel', 'amp', 'size']


# ----------------------------------------------------------------------------------------------------------------------
def png64(a):
    ok, b = cv2.imencode('.png', a)
    return base64.b64encode(b.tobytes()).decode()


def jpg64(a, q=80):
    ok, b = cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(b.tobytes()).decode()


def auc(pos, neg):
    """P(a random target value > a random other value); 0.5 = useless, 0 or 1 = separates (direction does not matter)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(allv)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ----------------------------------------------------------------------------------------------------------------------
def truth_fn(stem):
    """frame, x, y -> label. Synth: the object within 4 px (its kind); real: target if inside the GT box (+2 px)."""
    if os.path.exists(stem + '.objects.jsonl'):
        O = {r['frame']: r['objs'] for r in map(json.loads, open(stem + '.objects.jsonl', encoding='utf-8'))}

        def lab(f, x, y):
            best = min(O.get(f, []), key=lambda o: (o[2] - x) ** 2 + (o[3] - y) ** 2, default=None)
            if best is None or np.hypot(best[2] - x, best[3] - y) > 4:
                return 'none'
            return best[1].split('@')[0] if best[0] else 'target'
        return lab, 'synth'
    gt = {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}

    def lab(f, x, y):
        b = gt.get(f)
        if not b:
            return 'other'
        side = np.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
        return 'target' if np.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2) <= side / 2 + 2 else 'other'
    return lab, 'real'


# ----------------------------------------------------------------------------------------------------------------------
def blob_size(g, bgr, x, y):
    """Diameter (px) of the pixels above half the peak over the local background."""
    xi, yi = int(round(x)), int(round(y))
    H, W = g.shape
    if not (6 <= xi < W - 6 and 6 <= yi < H - 6):
        return None
    p = g[yi - 6:yi + 7, xi - 6:xi + 7] - bgr[yi - 6:yi + 7, xi - 6:xi + 7]
    pk = p[4:9, 4:9].max()
    if pk <= 1:
        return None
    return float(2 * np.sqrt((p > 0.5 * pk).sum() / np.pi))


# ----------------------------------------------------------------------------------------------------------------------
def profile(seq):
    stem = os.path.join(REPO, 'videos', seq)
    gt = {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}
    label, kind = truth_fn(stem)
    cap = cv2.VideoCapture(stem + '.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    s0 = min(f for f, b in gt.items() if b)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    ok, frame = cap.read()
    T = K.Kin(fps=fps)
    raw = {}                                            # track id -> amp of its last real update
    orig = K.Track.update

    def upd(self, z, amp, n, freeze_v):
        raw[self.id] = amp
        return orig(self, z, amp, n, freeze_v)
    K.Track.update = upd
    T.start(frame, [int(round(v)) for v in gt[s0]])
    obs = collections.defaultdict(list)                # id -> [f, x, y, vx, vy, amp, size, label, cam_dx, cam_dy]
    crops = collections.defaultdict(list)
    kin = []                                            # (f, target id or -1)
    prev_small, cam, bg_frame = None, (0.0, 0.0), None
    f = s0
    win = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        g8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g8, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is not None:                     # camera motion: the whole frame's shift (phase correlation)
            if win is None:
                win = cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(prev_small, small, win)
            cam = (2 * dx, 2 * dy) if resp > 0.05 else (0.0, 0.0)
        prev_small = small
        T.update(frame)
        st = T.debug[-1][1] if T.debug else ''
        kin.append((f, T.target if st in ('track', 'pick') else -1))
        if st == 'gap':
            continue
        if bg_frame is None and gt.get(f) and f > s0 + 10 * fps:
            bg_frame = frame.copy()
        g = g8.astype(np.float32)
        bgr = cv2.blur(g, (31, 31))
        for t in T.tracks.values():
            if t.miss or t.born == T.n:
                continue
            x, y = t.pos
            o = obs[t.id]
            o.append([f, x, y, t.x[2], t.x[3], raw.get(t.id, t.amp), blob_size(g, bgr, x, y), label(f, x, y), cam[0], cam[1]])
            if len(o) % CROP_EVERY == 1 and len(crops[t.id]) < 4 * CROPS:
                xi, yi = int(np.clip(round(x), 0, g8.shape[1] - 1)), int(np.clip(round(y), 0, g8.shape[0] - 1))
                c = cv2.copyMakeBorder(g8, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT)[yi:yi + 2 * CROP + 1, xi:xi + 2 * CROP + 1]
                crops[t.id].append((f, c))
    K.Track.update = orig
    if bg_frame is None:
        bg_frame = frame

    tracks = []
    for tid, o in obs.items():
        if len(o) < MIN_OBS:
            continue
        A = np.array([r[:7] + r[8:] for r in o], dtype=float)   # f x y vx vy amp size camdx camdy
        labs = [r[7] for r in o]
        main, cnt = collections.Counter(labs).most_common(1)[0]
        v = A[:, 3:5]
        sp = np.hypot(v[:, 0], v[:, 1])
        rel = np.hypot(v[:, 0] - A[:, 7], v[:, 1] - A[:, 8])
        th = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        turn = np.full(len(o), np.nan)
        turn[6:] = (th[6:] - th[:-6]) / 6
        turn[sp < 0.5] = 0.0
        acc = np.r_[np.nan, np.hypot(*np.diff(v, axis=0).T)]
        straight = np.full(len(o), np.nan)
        for i in range(WIN, len(o)):
            path = np.hypot(*np.diff(A[i - WIN:i + 1, 1:3], axis=0).T).sum()
            straight[i] = np.hypot(*(A[i, 1:3] - A[i - WIN, 1:3])) / path if path > 1 else np.nan
        F = {'speed': sp, 'rel_speed': rel, 'turn': turn, 'abs_turn': np.abs(turn), 'straight': straight, 'accel': acc,
             'amp': A[:, 5], 'size': A[:, 6]}
        summ = {k: (round(float(np.nanmedian(vv)), 4) if np.isfinite(vv).any() else None) for k, vv in F.items()}
        windows = []                                    # window means, stride WIN/2, with the window's majority label
        for i in range(WIN, len(o) + 1, WIN // 2):
            wl = collections.Counter(labs[i - WIN:i]).most_common(1)[0][0]
            windows.append((wl, {k: float(np.nanmean(vv[i - WIN:i])) if np.isfinite(vv[i - WIN:i]).any() else np.nan
                                 for k, vv in F.items()}))
        cs = crops.get(tid, [])
        pick = [cs[int(round(j))] for j in np.linspace(0, len(cs) - 1, min(CROPS, len(cs)))] if cs else []
        step = 2
        pts = [[int(A[i, 0]), round(A[i, 1], 1), round(A[i, 2], 1)] + [None if not np.isfinite(F[k][i]) else round(float(F[k][i]), 3)
                                                                    for k in FEATURES] + [labs[i]] for i in range(0, len(o), step)]
        tracks.append({'id': int(tid), 'label': main, 'purity': round(cnt / len(o), 2), 'n': len(o), 'f0': int(A[0, 0]),
                       'f1': int(A[-1, 0]), 'summary': summ, 'pts': pts,
                       'crops': [{'f': int(fc), 'png': png64(c)} for fc, c in pick], '_windows': windows})
    tgt = [t for t in tracks if t['label'] == 'target']
    rest = sorted([t for t in tracks if t['label'] != 'target'], key=lambda t: -t['n'])[:max(0, MAX_TRACKS - len(tgt))]
    tracks = tgt + rest
    W = [w for t in tracks for w in t.pop('_windows')]
    sep = {k: auc([w[k] for l, w in W if l == 'target'], [w[k] for l, w in W if l not in ('target', 'none')]) for k in FEATURES}
    kin_t = {t['id'] for t in tracks}
    segs, cur = [], None
    for fr, tid in kin:                                 # what KIN showed: [f0, f1, track id]
        tid = tid if tid in kin_t or tid == -1 else -2
        if cur and cur[2] == tid and cur[1] == fr - 1:
            cur[1] = fr
        else:
            cur = [fr, fr, tid]
            segs.append(cur)
    H, Wd = bg_frame.shape[:2]
    return {'seq': seq, 'kind': kind, 'w': Wd, 'h': H, 'fps': fps, 'frames': [s0, f], 'bg': jpg64(bg_frame),
            'auc': {k: (None if v is None else round(v, 3)) for k, v in sep.items()},
            'windows': {'target': sum(l == 'target' for l, _ in W), 'other': sum(l not in ('target', 'none') for l, _ in W)},
            'features': FEATURES, 'tracks': tracks, 'kin': segs}


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', nargs='+', help='store paths, or a folder prefix ending in / (every video with GT in it)')
    ap.add_argument('--out', default='profiles.json', help='file name in runs/profiles/')
    a = ap.parse_args()
    seqs = []
    for s in a.seq:
        if s.endswith('/'):
            seqs += sorted(os.path.relpath(g[:-len('.gt.jsonl')], os.path.join(REPO, 'videos')).replace(os.sep, '/')
                           for g in glob.glob(os.path.join(REPO, 'videos', s, '*.gt.jsonl')))
        else:
            seqs.append(s)
    os.makedirs(OUT, exist_ok=True)
    allv = []
    for s in seqs:
        p = profile(s)
        allv.append(p)
        name = os.path.basename(s)
        with open(os.path.join(OUT, name + '.json'), 'w', encoding='utf-8') as fo:
            json.dump(p, fo, separators=(',', ':'))
        labs = collections.Counter(t['label'] for t in p['tracks'])
        print(f'{s}: {len(p["tracks"])} tracks {dict(labs)}  windows {p["windows"]}  AUC ' +
              ' '.join(f'{k} {v}' for k, v in p['auc'].items()), flush=True)
    with open(os.path.join(OUT, a.out), 'w', encoding='utf-8') as fo:
        json.dump(allv, fo, separators=(',', ':'))
    print('->', os.path.join(OUT, a.out), round(os.path.getsize(os.path.join(OUT, a.out)) / 1e6, 1), 'MB')
