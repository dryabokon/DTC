# How stable is a tracker against the operator's click? Start it at the first ground-truth frame + 0/10/20/30 frames,
# with the ground-truth box shifted (+-20 % of its size), shrunk / grown (80 / 120 %) or randomly jittered, and score each
# run twice: as the benchmark does (to the end of the ground-truth track) and stricter (to the end of the video).
#   python src/exp_kin_robust.py small/small_01_... small/small_02_... [--model KIN] [--jobs 14]
#   -> runs/kin_eval/robust.json + a table on stdout
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFSETS = (0, 10, 20, 30)
PERTURB = ['exact', 'left 20%', 'right 20%', 'up 20%', 'down 20%', 'size 80%', 'size 120%', 'random']


def perturbed(box, kind, rng):
    x1, y1, x2, y2 = box
    w, h, cx, cy = x2 - x1, y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2
    dx = dy = 0.0
    s = 1.0
    if kind == 'left 20%':
        dx = -0.2 * w
    elif kind == 'right 20%':
        dx = 0.2 * w
    elif kind == 'up 20%':
        dy = -0.2 * h
    elif kind == 'down 20%':
        dy = 0.2 * h
    elif kind == 'size 80%':
        s = 0.8
    elif kind == 'size 120%':
        s = 1.2
    elif kind == 'random':
        dx, dy, s = rng.uniform(-0.2, 0.2) * w, rng.uniform(-0.2, 0.2) * h, rng.uniform(0.8, 1.2)
    cx, cy, w, h = cx + dx, cy + dy, w * s, h * s
    return [int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))]


def job(args):
    seq, off, kind, model = args
    import cv2
    import bench_worker as BW
    import utils_bench as B
    stem = os.path.join(REPO, 'videos', seq)
    gt = {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}
    with_box = sorted(f for f, b in gt.items() if b)
    first, last = with_box[0], with_box[-1]
    start = next(f for f in with_box if f >= first + off)
    rng = np.random.default_rng(hash((seq, off)) % 2 ** 32)
    box = perturbed(gt[start], kind, rng)
    vid = [f for f in glob.glob(glob.escape(stem) + '.*') if not f.endswith(('.jsonl', '.json', '.txt'))][0]
    cap = cv2.VideoCapture(vid)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    T = B.make_tracker(model, os.path.join(REPO, 'models'), fps)
    T.start(frame, box)
    a_track, a_video = [0, 0, 0], [0, 0, 0]
    f = start
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        b = T.update(frame)[0] if T.is_active else None
        s = BW.frame_state(b, gt.get(f))
        a_video = [x + y for x, y in zip(a_video, s)]
        if f <= last:
            a_track = [x + y for x, y in zip(a_track, s)]
    return seq, off, kind, start, BW.prf(*a_track)['f1'], BW.prf(*a_video)['f1']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', nargs='+')
    ap.add_argument('--model', default='KIN2')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--smoke', action='store_true', help='one run per video (exact box, offset 0) to check the setup')
    a = ap.parse_args()
    tasks = [(s, o, k, a.model) for s in a.seq for o in OFFSETS for k in PERTURB]
    if a.smoke:
        tasks = [(s, 0, 'exact', a.model) for s in a.seq]
    res = []
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(job, tasks):
            res.append(r)
            print(f'{r[0].split("/")[-1][:24]:25s} start +{r[1]:<2d} {r[2]:10s} F1 track {r[4]}  video {r[5]}', flush=True)
    os.makedirs(os.path.join(REPO, 'runs', 'kin_eval'), exist_ok=True)
    with open(os.path.join(REPO, 'runs', 'kin_eval', 'robust.json'), 'w', encoding='utf-8') as fo:
        json.dump([dict(zip(['seq', 'offset', 'perturb', 'start', 'f1_track', 'f1_video'], r)) for r in res], fo, indent=1, ensure_ascii=False)
    print('\n== summary (F1 to the end of the ground-truth track | to the end of the video)')
    for s in a.seq:
        R = [r for r in res if r[0] == s]
        t = np.array([r[4] or 0 for r in R]); v = np.array([r[5] or 0 for r in R])
        print(f'{s.split("/")[-1][:30]:31s} runs {len(R):2d}  track: mean {t.mean():.3f} sd {t.std():.3f} min {t.min():.3f} max {t.max():.3f}'
              f'  | video: mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f}')
        for o in OFFSETS:
            x = [r[4] or 0 for r in R if r[1] == o]
            if x:
                print(f'    start +{o:<2d}: mean {np.mean(x):.3f}  min {np.min(x):.3f}')
        for k in PERTURB:
            x = [r[4] or 0 for r in R if r[2] == k]
            if x:
                print(f'    {k:10s}: mean {np.mean(x):.3f}  min {np.min(x):.3f}')
