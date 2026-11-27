# Small grid over KIN's decision thresholds, on the DEV videos only (never the holdouts), in parallel processes.
# Each job: one parameter set x one video, scored as exp_kin_eval does (to the end of the video).
#   python src/exp_kin_sweep.py [--jobs 12]  -> table on stdout + runs/kin_eval/sweep.json
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = ['full_truncated/113(933)_2026-08-12_3й_Пуск_ПРОМАХ_ПЛАТФОРМА 5 метрів', 'full_truncated/29.10.26_11-58-02',
       'full_truncated/50_2026_03_24_13_23_Ураження_12сек', 'full_truncated/launch_2', 'full_truncated/launch_8',
       'synth/synth_small_04_crossings']
GRID = {'PICK_T': [-1.0, 0.0, 1.0], 'PICK_M': [0.5, 1.5], 'DROP_T': [-2.0, -4.0]}


def job(args):
    params, seq = args
    import contextlib
    import io
    import utils_tracker_kin as K
    import exp_kin_eval as E
    for k, v in params.items():
        setattr(K, k, v)
    with contextlib.redirect_stdout(io.StringIO()):
        pr = E.run(seq, 'KIN', quiet=True)
    return params, seq, pr


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=12)
    a = ap.parse_args()
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    tasks = [(c, s) for c in combos for s in DEV]
    res = {}
    with Pool(a.jobs) as pool:
        for params, seq, pr in pool.imap_unordered(job, tasks):
            key = json.dumps(params)
            res.setdefault(key, {})[seq] = pr['f1']
            if len(res[key]) == len(DEV):
                real = [res[key][s] or 0 for s in DEV if s.startswith('full_truncated/')]
                print(f'{key}  real dev mean F1 {sum(real) / len(real):.3f}  ' +
                      '  '.join(f"{s.split('/')[-1][:8]} {res[key][s]:.3f}" for s in DEV), flush=True)
    os.makedirs(os.path.join(REPO, 'runs', 'kin_eval'), exist_ok=True)
    with open(os.path.join(REPO, 'runs', 'kin_eval', 'sweep.json'), 'w', encoding='utf-8') as fo:
        json.dump(res, fo, indent=1, ensure_ascii=False)
