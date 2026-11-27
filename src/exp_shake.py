# Shake benchmark: how stable is a click-to-track model against the operator's click? Every model x video is started at
# the first ground-truth frame + OFFSETS frames (temporal), with the ground-truth box exact / shifted +-20 % / 80 % / 120 % /
# randomly jittered (spatial) - OTB's TRE and SRE. Each run is scored as the benchmark does (to the end of the ground-truth
# track) and stricter (to the end of the video). The verdict is the WORST case and the spread, not only the mean: one click's
# number is luck (small_02: KIN2 0.37 .. 0.88 depending on the start frame).
#   python src/exp_shake.py --out runs/shake/0001 --models KIN1,KIN2 --seqs small/ [--offsets 0,10,20,30] [--jobs 14] [--smoke]
# Writes, into --out: config.json, runs.jsonl (one line per finished run - a crash keeps what is done), summary.json,
# index.html (the `report` skill, if found). `dtc shake` (harness/shake.py) is the front end.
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
OFFSETS = (0, 10, 20, 30)
PERTURB = ('exact', 'left 20%', 'right 20%', 'up 20%', 'down 20%', 'size 80%', 'size 120%', 'random')


# ----------------------------------------------------------------------------------------------------------------------
def expand(seqs):
    """'small/' -> every video with ground truth under videos/small/; other names as given."""
    out = []
    for s in seqs:
        if s.endswith('/'):
            out += sorted(os.path.relpath(g[:-len('.gt.jsonl')], os.path.join(REPO, 'videos')).replace(os.sep, '/')
                          for g in glob.glob(os.path.join(REPO, 'videos', s, '*.gt.jsonl')))
        else:
            out.append(s)
    return out


def perturbed(box, kind, rng):
    x1, y1, x2, y2 = box
    w, h, cx, cy = x2 - x1, y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy, s = {'left 20%': (-0.2 * w, 0, 1), 'right 20%': (0.2 * w, 0, 1), 'up 20%': (0, -0.2 * h, 1),
                 'down 20%': (0, 0.2 * h, 1), 'size 80%': (0, 0, 0.8), 'size 120%': (0, 0, 1.2)}.get(kind, (0, 0, 1))
    if kind == 'random':
        dx, dy, s = rng.uniform(-0.2, 0.2) * w, rng.uniform(-0.2, 0.2) * h, rng.uniform(0.8, 1.2)
    cx, cy, w, h = cx + dx, cy + dy, w * s, h * s
    return [int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))]


def job(args):
    model, seq, off, kind = args
    import cv2
    import bench_worker as BW
    import utils_bench as B
    t0 = time.time()
    stem = os.path.join(REPO, 'videos', seq)
    gt = {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}
    with_box = sorted(f for f, b in gt.items() if b)
    last = with_box[-1]
    start = next(f for f in with_box if f >= with_box[0] + off)
    rng = np.random.default_rng(zlib.crc32(f'{seq}|{off}'.encode('utf-8')))   # not hash(): it is salted per process
    box = perturbed(gt[start], kind, rng)
    vid = [f for f in glob.glob(glob.escape(stem) + '.*') if not f.endswith(('.jsonl', '.json', '.txt'))][0]
    cap = cv2.VideoCapture(vid)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    T = B.make_tracker(model, os.path.join(REPO, 'models'), fps)
    T.start(frame, box)
    a_track, a_video, ms = [0, 0, 0], [0, 0, 0], []
    f = start
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        b = None
        if T.is_active:
            t = time.perf_counter()
            b = T.update(frame)[0]
            ms.append((time.perf_counter() - t) * 1000)
        s = BW.frame_state(b, gt.get(f))
        a_video = [x + y for x, y in zip(a_video, s)]
        if f <= last:
            a_track = [x + y for x, y in zip(a_track, s)]
    return {'model': model, 'seq': seq, 'offset': off, 'perturb': kind, 'start': start, 'box': box,
            'f1_track': BW.prf(*a_track)['f1'] or 0.0, 'f1_video': BW.prf(*a_video)['f1'] or 0.0,
            'hit_fp_fn_track': a_track, 'ms_median': round(float(np.median(ms)), 1) if ms else None, 'seconds': round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------------------
def summarize(R):
    out = {}
    for (m, s) in sorted({(r['model'], r['seq']) for r in R}):
        x = [r for r in R if r['model'] == m and r['seq'] == s]
        t = np.array([r['f1_track'] for r in x])
        out.setdefault(s, {})[m] = {
            'runs': len(x), 'mean': round(float(t.mean()), 3), 'sd': round(float(t.std()), 3), 'min': round(float(t.min()), 3),
            'max': round(float(t.max()), 3), 'mean_video': round(float(np.mean([r['f1_video'] for r in x])), 3),
            'ms': round(float(np.median([r['ms_median'] for r in x if r['ms_median'] is not None])), 1) if x else None,
            'by_offset': {str(o): round(float(np.mean([r['f1_track'] for r in x if r['offset'] == o])), 3)
                          for o in sorted({r['offset'] for r in x})},
            'by_perturb': {k: round(float(np.mean([r['f1_track'] for r in x if r['perturb'] == k])), 3)
                           for k in PERTURB if any(r['perturb'] == k for r in x)}}
    return out


def page(out_dir, cfg, S):
    """index.html with the `report` skill (skills-for-agents/skills/report), if it is there."""
    sk = os.environ.get('REPORT_SKILL', os.path.join(os.path.dirname(REPO), 'skills-for-agents', 'skills', 'report', 'scripts'))
    if not os.path.isdir(sk):
        return None
    sys.path.insert(0, sk)
    import report
    models = cfg['models']
    short = lambda s: s.split('/')[-1][:28]
    def cell(v, best):
        return {'text': f'{v:.3f}', 'status': 'good' if v == best else 'neutral', 'pill': v == best}
    rows, offs, pert = [], [], []
    for s, M in S.items():
        best_min = max(M[m]['min'] for m in M)
        rows.append([short(s)] + [f"{M[m]['mean']:.3f}" if m in M else '—' for m in models]
                    + [f"{M[m]['sd']:.3f}" if m in M else '—' for m in models]
                    + [cell(M[m]['min'], best_min) if m in M else '—' for m in models])
        for m in models:
            if m in M:
                offs.append([short(s), m] + [M[m]['by_offset'].get(str(o), '—') for o in cfg['offsets']])
                pert.append([short(s), m] + [M[m]['by_perturb'].get(k, '—') for k in PERTURB])
    worst = {m: min(S[s][m]['min'] for s in S if m in S[s]) for m in models}
    mean = {m: float(np.mean([S[s][m]['mean'] for s in S if m in S[s]])) for m in models}
    bm = max(models, key=lambda m: (worst[m], mean[m]))
    spec = {'title': f"Shake {cfg['id']}", 'crumbs': [{'text': 'runs'}, {'text': 'shake'}, {'text': cfg['id']}],
            'meta': [cfg['created'], f"commit {cfg.get('commit', '?')}", ', '.join(models), f"{len(S)} videos", f"{cfg['runs']} runs"],
            'verdict': {'status': 'neutral', 'text': f"most stable: {bm} (worst {worst[bm]:.3f}, mean {mean[bm]:.3f})"},
            'kpis': [{'label': f'{m}: mean / worst', 'value': f'{mean[m]:.3f} / {worst[m]:.3f}', 'status': 'good' if m == bm else 'neutral'}
                     for m in models],
            'tabs': [{'title': 'Overview', 'id': 'overview', 'sections': [
                        {'title': 'F1 over all starts and clicks', 'note': 'to the end of the ground-truth track; the worst case decides',
                         'blocks': [{'type': 'table', 'columns': ['video'] + [f'{m} mean' for m in models] + [f'{m} sd' for m in models]
                                     + [f'{m} worst' for m in models], 'num': list(range(2, 2 + 3 * len(models))), 'rows': rows}]},
                        {'title': 'What was shaken', 'blocks': [{'type': 'text', 'text':
                            f"Start: the first ground-truth frame + {', '.join(map(str, cfg['offsets']))} frames. Click: the ground-truth box "
                            f"exact, shifted 20 % left / right / up / down, 80 % / 120 % size, random (shift and size within those limits)."}]}]},
                     {'title': 'By start', 'id': 'start', 'sections': [{'title': 'Mean F1 by start frame (temporal robustness)', 'blocks': [
                        {'type': 'table', 'columns': ['video', 'model'] + [f'+{o}' for o in cfg['offsets']],
                         'num': list(range(3, 3 + len(cfg['offsets']))), 'rows': offs}]}]},
                     {'title': 'By click', 'id': 'click', 'sections': [{'title': 'Mean F1 by the click box (spatial robustness)', 'blocks': [
                        {'type': 'table', 'columns': ['video', 'model'] + list(PERTURB), 'num': list(range(3, 3 + len(PERTURB))), 'rows': pert}]}]}]}
    path = os.path.join(out_dir, 'index.html')
    report.write(spec, path)
    return path


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='KIN1,KIN2')
    ap.add_argument('--seqs', default='small/')
    ap.add_argument('--offsets', default=','.join(map(str, OFFSETS)))
    ap.add_argument('--perturb', default='all', help="'all' or a comma list of: " + ', '.join(PERTURB))
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--smoke', action='store_true', help='one run per model x video (exact click, offset 0) to check the setup')
    a = ap.parse_args()
    models = a.models.split(',')
    seqs = expand(a.seqs.split(','))
    offsets = [int(x) for x in a.offsets.split(',')]
    pert = list(PERTURB) if a.perturb == 'all' else a.perturb.split(',')
    if a.smoke:
        offsets, pert = [0], ['exact']
    tasks = [(m, s, o, k) for m in models for s in seqs for o in offsets for k in pert]
    os.makedirs(a.out, exist_ok=True)
    import subprocess
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'models'], cwd=REPO, capture_output=True, text=True).stdout.strip())
    cfg = {'id': os.path.basename(a.out.rstrip('/\\')), 'created': time.strftime('%Y-%m-%d %H:%M'), 'commit': commit + ('+dirty' if dirty else ''),
           'models': models, 'seqs': seqs, 'offsets': offsets, 'perturb': pert, 'runs': len(tasks), 'smoke': a.smoke}
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f"shake {cfg['id']}: {len(models)} models x {len(seqs)} videos x {len(offsets)} starts x {len(pert)} clicks = {len(tasks)} runs, "
          f"{a.jobs} processes, commit {cfg['commit']}", flush=True)
    R = []
    with open(os.path.join(a.out, 'runs.jsonl'), 'w', encoding='utf-8') as fo, Pool(a.jobs) as pool:
        for r in pool.imap_unordered(job, tasks):
            R.append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
            fo.flush()
            print(f"run {len(R)}/{len(tasks)}  {r['model']:5s} {r['seq'].split('/')[-1][:24]:24s} +{r['offset']:<3d} {r['perturb']:10s} "
                  f"F1 {r['f1_track']:.3f}  ({r['seconds']} s)", flush=True)
    S = summarize(R)
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('\nSUMMARY (F1 to the end of the ground-truth track)')
    for s, M in S.items():
        for m, v in M.items():
            print(f"  {s.split('/')[-1][:30]:31s} {m:5s} mean {v['mean']:.3f}  sd {v['sd']:.3f}  worst {v['min']:.3f}  best {v['max']:.3f}  {v['ms']} ms")
    p = page(a.out, cfg, S)
    print('page:', p or '(report skill not found)')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
