# Run one click-to-track model on one video with ground truth, score it as the benchmark does (bench_worker.frame_state)
# and, for synthetic videos (videos/synth/*.objects.jsonl), say WHICH object the box was on, segment by segment, and how
# each event of <name>.events.json ended. Faster to iterate with than the full benchmark; the benchmark stays the reference.
#
#   python src/exp_kin_eval.py synth/synth_small_04_crossings [--model KIN] [--quiet]
import argparse
import glob
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_worker as BW
import utils_bench as B

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ON_PX = 8.0                          # a box centre this close to an object = on that object


# ----------------------------------------------------------------------------------------------------------------------
def load_gt(stem):
    gt = {}
    for line in open(stem + '.gt.jsonl', encoding='utf-8'):
        r = json.loads(line)
        gt[r['frame']] = r.get('box')
    return gt


# ----------------------------------------------------------------------------------------------------------------------
def run(seq, model, quiet=False):
    stem = os.path.join(REPO, 'videos', seq)
    gt = load_gt(stem)
    objs = None
    if os.path.exists(stem + '.objects.jsonl'):
        objs = {r['frame']: r['objs'] for r in map(json.loads, open(stem + '.objects.jsonl', encoding='utf-8'))}
    events = json.load(open(stem + '.events.json')) if os.path.exists(stem + '.events.json') else []
    vid = [f for f in glob.glob(glob.escape(stem) + '.*') if not f.endswith(('.jsonl', '.json', '.txt'))]
    cap = cv2.VideoCapture(vid[0] if vid else stem + '.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start = min(f for f, b in gt.items() if b)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    T = B.make_tracker(model, os.path.join(REPO, 'models'), fps)
    T.start(frame, [int(round(v)) for v in gt[start]])
    hit = fp = fn = 0
    ms, on = [], []                                      # on: (frame, label of what the box is on)
    f = start
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        if (f - start) % 2000 == 0:                      # a sign of life on long videos
            print(f'  .. {seq}: frame {f}/{int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}  hit {hit} fp {fp} fn {fn}', flush=True)
        box = None
        if T.is_active:
            t = time.perf_counter()
            box, _ = T.update(frame)
            ms.append((time.perf_counter() - t) * 1000)
        g = gt.get(f)
        h, p, n = BW.frame_state(box, g)
        hit, fp, fn = hit + h, fp + p, fn + n
        if box is None:
            lab = '-'
        elif objs is not None and objs.get(f):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            o = min(objs[f], key=lambda o: (o[2] - cx) ** 2 + (o[3] - cy) ** 2)
            lab = f'{o[0]}:{o[1]}' if np.hypot(o[2] - cx, o[3] - cy) <= ON_PX else 'background'
        else:
            lab = 'hit' if h else 'fp'
        on.append((f, lab))
    pr = BW.prf(hit, fp, fn)
    print(f'{seq} {model}: P {pr["precision"]:.3f} R {pr["recall"]:.3f} F1 {pr["f1"]:.3f}  hit {hit} fp {fp} fn {fn}  '
          f'ms median {np.median(ms):.1f} p95 {np.percentile(ms, 95):.1f}')
    if not quiet:
        segs = [(k, g[0][0], g[-1][0]) for k, g in ((k, list(g)) for k, g in itertools.groupby(on, lambda t: t[1]))]
        print('  segments:', ' '.join(f'{a}..{b}={k}' for k, a, b in segs))
        lab = dict(on)
        for e in events:                                 # on the target 2 s after the event?
            after = [lab.get(e['frame'] + k) for k in range(0, int(2 * fps))]
            good = sum(a == '0:target' for a in after)
            wrong = sorted({a for a in after if a not in ('0:target', '-', None)})
            print(f'  event {e["frame"]:5d} {e["kind"]:16s} 2 s after: on target {good:3d}/{len(after)}  elsewhere {wrong}')
    return pr


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq', nargs='+', help='video store path without extension, e.g. synth/synth_small_04_crossings')
    ap.add_argument('--model', default='KIN2')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    for s in a.seq:
        run(s, a.model, a.quiet)
