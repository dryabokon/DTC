# Gap benchmark: how well does a click-to-track model get the target BACK? The shake benchmark (exp_shake.py) scores whole
# runs, and a run on the dev videos is decided by 1-5 re-acquisitions: 32 runs per video are ~10 coin flips, too few to tell
# two versions apart (journal E1-E5: every version won on one video and lost on another). Here the decisions are made on
# purpose, hundreds of them, each with exact truth:
#   every STEP frames of a video with ground truth = one gap point g. A trial: the model is clicked on the ground-truth box
#   WARM frames before g, tracks the real video, then loses the picture for L frames (snow: the signal-loss frame of the
#   product), and after it the camera may have moved (the frame shifted by SHIFT px in a seeded direction). L = 0 with a
#   shift = a camera jerk without a signal loss. For HORIZON frames after the gap every frame is: on target / on something
#   else / no box.
# Scores per model (over the trials where it was on the target just before the gap - that share is reported too):
#   back      - on the target at the end of the horizon (most of its last second)
#   wrong     - on something else there (the costly outcome: hundreds of frames on a look-alike)
#   none      - no box
#   hit share - frames on target / frames with ground truth, over the horizon (how fast it came back and stayed)
# and the same paired against the first model on the trials valid for both (wins / losses).
# Limits: a snow gap is simpler than a real one (no flash, no change of the scene); the shift moves the HUD overlay too.
# The real gaps of the dev videos stay the reference; this stand is for comparing choice logic, the shake for the verdict.
#   python src/exp_gaps.py --out runs/gaps/0001 --models KIN1,KIN5 [--seqs small/] [--step 24] [--jobs 14] [--smoke]
# Writes into --out: config.json, trials.jsonl (one line per trial), summary.json. Scene cache (blobs per frame, look-alikes
# near the target): runs/gaps/cache/.
import argparse
import glob
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = 24                            # frames between gap points
WARMS = (72, 168)                    # frames of tracking before the gap (3 s: a young profile; 7 s: a settled one)
CONDS = ((12, 0), (24, 0), (48, 0), (24, 40), (48, 40), (0, 40))   # (gap frames, camera shift px)
HORIZON = 96                         # frames scored after the gap (4 s)
END_N = 24                           # the outcome = the majority state of the last this many frames
PRE_N, PRE_OK = 6, 4                 # on target before the gap = a hit in >= PRE_OK of the last PRE_N frames
EDGE = 24                            # a shifted target stays this far from the frame border
LOOK_R, LOOK_A = 120.0, 0.4          # a look-alike: another blob within LOOK_R px of the target, >= LOOK_A x as strong


# ----------------------------------------------------------------------------------------------------------------------
def load_gt(seq):
    stem = os.path.join(REPO, 'videos', seq)
    return {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}


def video_of(seq):
    stem = os.path.join(REPO, 'videos', seq)
    return [f for f in glob.glob(glob.escape(stem) + '.*') if not f.endswith(('.jsonl', '.json', '.txt'))][0]


def shift_of(seq, g, L, shift, gt, size):
    """(dx, dy) of the camera move after the gap: a seeded direction that keeps the target inside the frame, or None."""
    if not shift:
        return 0.0, 0.0
    rng = np.random.default_rng(zlib.crc32(f'{seq}|{g}|{L}|{shift}'.encode('utf-8')))
    W, H = size
    for _ in range(12):
        a = rng.uniform(0, 2 * np.pi)
        dx, dy = float(round(shift * np.cos(a))), float(round(shift * np.sin(a)))
        ok = True
        for f in range(g + L, g + L + HORIZON):
            b = gt.get(f)
            if b and not (EDGE <= (b[0] + b[2]) / 2 + dx < W - EDGE and EDGE <= (b[1] + b[3]) / 2 + dy < H - EDGE):
                ok = False
                break
        if ok:
            return dx, dy
    return None


def points(seq, step, warms):
    """[(g, warm, L, shift, dx, dy)] valid for every model: ground truth at the click, before the gap and after it."""
    import cv2
    gt = load_gt(seq)
    cap = cv2.VideoCapture(video_of(seq))
    n, size = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    first = min(f for f, b in gt.items() if b)
    out = []
    for g in range(first + min(warms), n, step):
        if sum(gt.get(f) is not None for f in range(g - PRE_N, g)) < PRE_N - 1:
            continue
        for warm in warms:
            if not gt.get(g - warm):
                continue
            for L, shift in CONDS:
                if g + L + HORIZON > n or sum(gt.get(f) is not None for f in range(g + L, g + L + HORIZON)) < 0.8 * HORIZON:
                    continue
                d = shift_of(seq, g, L, shift, gt, size)
                if d is not None:
                    out.append((g, warm, L, shift, d[0], d[1]))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def scene(seq):
    """Per frame: the blobs of KIN's detector (no target reference: every peak above the noise floor), the target's own blob
    and how many look-alikes are near it. Cached in runs/gaps/cache/. -> {frame: {'n_look': int, 'amp': float | None}}"""
    import cv2
    import utils_tracker_kin as K
    cache = os.path.join(REPO, 'runs', 'gaps', 'cache', seq.replace('/', '__') + '.scene.json')
    if os.path.exists(cache):
        return {int(k): v for k, v in json.load(open(cache, encoding='utf-8')).items()}
    gt = load_gt(seq)
    cap = cv2.VideoCapture(video_of(seq))
    det = K.Detector(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    out, f = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        blobs = det(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) or []
        b = gt.get(f)
        rec = {'n_look': 0, 'amp': None, 'blobs': [[round(x, 1), round(y, 1), round(a, 1)] for x, y, a in blobs[:40]]}
        if b and blobs:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            d = [np.hypot(x - cx, y - cy) for x, y, _ in blobs]
            i = int(np.argmin(d))
            if d[i] <= 8:
                rec['amp'] = round(blobs[i][2], 1)
                rec['n_look'] = int(sum(1 for j, (x, y, a) in enumerate(blobs) if j != i and d[j] <= LOOK_R and a >= LOOK_A * blobs[i][2]))
        out[f] = rec
        f += 1
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(out, open(cache, 'w', encoding='utf-8'))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def trial(args):
    model, seq, g, warm, L, shift, dx, dy = args
    import cv2
    import bench_worker as BW
    import utils_bench as B
    t0 = time.time()
    gt = load_gt(seq)
    cap = cv2.VideoCapture(video_of(seq))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start = g - warm
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    T = B.make_tracker(model, os.path.join(REPO, 'models'), fps)
    T.start(frame, [int(round(v)) for v in gt[start]])
    rng = np.random.default_rng(zlib.crc32(f'{seq}|{g}|snow'.encode('utf-8')))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    pre, states = [], []                                  # states after the gap: H on target, W elsewhere, N no box, - no truth
    for f in range(start + 1, g + L + HORIZON):
        ok, frame = cap.read()
        if not ok:
            break
        b_gt = gt.get(f)
        if g <= f < g + L:
            frame = rng.integers(0, 256, frame.shape, dtype=np.uint8)
            b_gt = None
        elif f >= g + L and shift:
            frame = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            b_gt = [b_gt[0] + dx, b_gt[1] + dy, b_gt[2] + dx, b_gt[3] + dy] if b_gt else None
        b = T.update(frame)[0] if T.is_active else None
        if g - PRE_N <= f < g:
            pre.append(bool(b is not None and b_gt is not None and BW.is_hit(b, b_gt)))
        elif f >= g + L:
            states.append('-' if b_gt is None else 'N' if b is None else 'H' if BW.is_hit(b, b_gt) else 'W')
    s = ''.join(states)
    known = s.replace('-', '')
    end = [c for c in s[-END_N:] if c != '-']
    out = max('HWN', key=lambda c: (end.count(c), c == 'N')) if end else 'N'
    first = next((i for i, c in enumerate(s) if c in 'HW'), None)
    return {'model': model, 'seq': seq, 'g': g, 'warm': warm, 'gap': L, 'shift': shift, 'pre_ok': sum(pre) >= PRE_OK,
            'end': out, 'hit_share': round(known.count('H') / max(1, len(known)), 3), 'wrong_share': round(known.count('W') / max(1, len(known)), 3),
            'first_box': first, 'first_right': None if first is None else s[first] == 'H', 'states': s, 'seconds': round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------------------
def stats(x):
    v = [r for r in x if r['pre_ok']]
    n = max(1, len(v))
    return {'trials': len(x), 'pre_ok': round(len(v) / max(1, len(x)), 3), 'n': len(v),
            'back': round(sum(r['end'] == 'H' for r in v) / n, 3), 'wrong': round(sum(r['end'] == 'W' for r in v) / n, 3),
            'none': round(sum(r['end'] == 'N' for r in v) / n, 3), 'hit_share': round(float(np.mean([r['hit_share'] for r in v])) if v else 0.0, 3),
            'wrong_share': round(float(np.mean([r['wrong_share'] for r in v])) if v else 0.0, 3)}


def summarize(R, models, look):
    key = lambda r: (r['seq'], r['g'], r['warm'], r['gap'], r['shift'])
    S = {}
    for m in models:
        x = [r for r in R if r['model'] == m]
        S[m] = {'all': stats(x),
                'by_seq': {s: stats([r for r in x if r['seq'] == s]) for s in sorted({r['seq'] for r in x})},
                'by_cond': {f'gap {L} shift {sh}': stats([r for r in x if (r['gap'], r['shift']) == (L, sh)]) for L, sh in CONDS},
                'by_warm': {str(w): stats([r for r in x if r['warm'] == w]) for w in sorted({r['warm'] for r in x})},
                'by_look': {k: stats([r for r in x if (look.get((r['seq'], r['g'], r['gap']), 0) > 0) == v])
                            for k, v in (('look-alike near', True), ('alone', False))}}
    base = {key(r): r for r in R if r['model'] == models[0]}
    for m in models[1:]:
        both = [(base[key(r)], r) for r in R if r['model'] == m and key(r) in base and r['pre_ok'] and base[key(r)]['pre_ok']]
        S[m]['vs_' + models[0]] = {'n': len(both), 'won': sum(b['end'] != 'H' and r['end'] == 'H' for b, r in both),
                                   'lost': sum(b['end'] == 'H' and r['end'] != 'H' for b, r in both),
                                   'by_seq': {s: [sum(b['end'] != 'H' and r['end'] == 'H' for b, r in both if r['seq'] == s),
                                                  sum(b['end'] == 'H' and r['end'] != 'H' for b, r in both if r['seq'] == s)]
                                              for s in sorted({r['seq'] for _, r in both})}}
    return S


def show(S, models):
    line = lambda name, v: (f"  {name:34s} n {v['n']:4d}  on target before {v['pre_ok']:.2f}   back {v['back']:.3f}  wrong {v['wrong']:.3f}  "
                            f"none {v['none']:.3f}   hit share {v['hit_share']:.3f}")
    for m in models:
        print(f'\n{m}')
        print(line('ALL', S[m]['all']))
        for grp in ('by_seq', 'by_cond', 'by_warm', 'by_look'):
            for k, v in S[m][grp].items():
                print(line(k.split('/')[-1][:34] if grp == 'by_seq' else ('warm ' + k if grp == 'by_warm' else k), v))
        v = S[m].get('vs_' + models[0])
        if v:
            print(f"  vs {models[0]} (same trials, n {v['n']}): won {v['won']}  lost {v['lost']}   by video [won, lost]: "
                  + '  '.join(f"{k.split('/')[-1][:8]} {w}" for k, w in v['by_seq'].items()))


# ----------------------------------------------------------------------------------------------------------------------
def main():
    import exp_shake
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='KIN1')
    ap.add_argument('--seqs', default='small/')
    ap.add_argument('--step', type=int, default=STEP)
    ap.add_argument('--warms', default=','.join(map(str, WARMS)))
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--smoke', action='store_true', help='a few trials per model x video to check the setup')
    a = ap.parse_args()
    models, seqs = a.models.split(','), exp_shake.expand(a.seqs.split(','))
    warms = [int(x) for x in a.warms.split(',')]
    P = {s: points(s, a.step, warms) for s in seqs}
    if a.smoke:
        P = {s: p[::max(1, len(p) // 6)][:6] for s, p in P.items()}
    look = {}
    for s in seqs:
        sc = scene(s)
        for g, warm, L, shift, dx, dy in P[s]:
            look[(s, g, L)] = max((sc.get(f, {}).get('n_look', 0) for f in range(g + L, g + L + 24)), default=0)
    tasks = [(m, s) + p for m in models for s in seqs for p in P[s]]
    os.makedirs(a.out, exist_ok=True)
    import subprocess
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'models'], cwd=REPO, capture_output=True, text=True).stdout.strip())
    cfg = {'id': os.path.basename(a.out.rstrip('/\\')), 'created': time.strftime('%Y-%m-%d %H:%M'), 'commit': commit + ('+dirty' if dirty else ''),
           'models': models, 'seqs': seqs, 'step': a.step, 'warms': warms, 'conds': CONDS, 'horizon': HORIZON, 'trials': len(tasks), 'smoke': a.smoke}
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f"gaps {cfg['id']}: {len(models)} models x {sum(len(p) for p in P.values())} trials ({', '.join(f'{s.split(chr(47))[-1][:8]} {len(p)}' for s, p in P.items())})"
          f" = {len(tasks)}, {a.jobs} processes, commit {cfg['commit']}", flush=True)
    R, t0 = [], time.time()
    with open(os.path.join(a.out, 'trials.jsonl'), 'w', encoding='utf-8') as fo, Pool(a.jobs) as pool:
        for r in pool.imap_unordered(trial, tasks, chunksize=4):
            R.append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
            if len(R) % 100 == 0 or len(R) == len(tasks):
                fo.flush()
                print(f'trial {len(R)}/{len(tasks)}  {time.time() - t0:.0f} s', flush=True)
    S = summarize(R, models, look)
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    show(S, models)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
