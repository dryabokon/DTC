# Train KIN's learned selector ("is this candidate the target") on the TRAINING videos only, and save it for utils_tracker_kin.
#   data:     runs/profiles/profiles.json (synth/*) + profiles_full.json (full_truncated/*), from exp_kin_profiles.py
#   features: utils_tracker_kin.rel_features - the same code KIN runs live (candidate's last ~1 s vs the target's ~2 s before)
#   split:    by video, fixed by rule (SPLIT below). HOLDOUT_1 (small targets) and HOLDOUT_2 (the rest) are never read here.
#   choice:   pool "all training videos" vs "small + synth only", judged leave-one-video-out on the dev-small videos
#             (AUC, and top-1 at decision moments = other candidates near the target).
# -> models/kin_select.joblib (+ .json: features, pool, scores)
#
#   python src/exp_kin_train.py
import collections
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils_tracker_kin as K

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDIR = os.path.join(REPO, 'runs', 'profiles')
STRIDE = 6                           # points between windows (12 frames)
NEAR = 6.0                           # decision moment: another candidate starts within NEAR x the target's size
AGES = (0, 12, 36, 72, 144)          # frames: the target's reference also ends this long before the window - live, after a loss,
                                     # the profile is seconds old; a model that only saw fresh ones rejects everybody (113(933))
DEV_SMALL = ('29.10.26', '50_2026_03_24', 'launch_2', '113(933)', 'launch_8')
HOLDOUT_1 = ('10_2026_01_12', '12_2025_12_31', '12_2026-08-27', '13_2026-09-02', '14_2026_03_20')                 # small targets
HOLDOUT_2 = ('0000167', '115(912)', '17_2026_05_18', '20_2026_01_12_01_09', '3_2025_12_27', 'obj_1-10s')          # the rest


def part(seq):
    n = seq.split('/')[-1]
    if seq.startswith('synth/'):
        return 'synth'
    if n.startswith(HOLDOUT_1):
        return 'holdout1'
    if n.startswith(HOLDOUT_2):
        return 'holdout2'
    if n.startswith(DEV_SMALL):
        return 'dev_small'
    return 'train_other'


# ----------------------------------------------------------------------------------------------------------------------
def windows(video, ages=AGES):
    """[(features, label, x0, y0, ref_size, fe, age)] of one video; the reference is the ground-truth target ending `age` frames
    before the window."""
    rows_t, tgt = [], []
    for t in video['tracks']:
        P = [[p[0], p[1], p[2], p[3], p[6], p[9], p[10], p[-1] == 'target'] for p in t['pts']]
        P = [[np.nan if v is None else v for v in r] for r in P]
        rows_t.append(P)
        tgt += [r for r in P if r[7]]
    tgt.sort(key=lambda r: r[0])
    tf = np.array([r[0] for r in tgt])
    out = []
    for P in rows_t:
        for i in range(0, len(P) - K.SEL_WIN + 1, STRIDE):
            W = P[i:i + K.SEL_WIN]
            for age in ages:
                j = int(np.searchsorted(tf, W[0][0] - age)) if len(tf) else 0
                R = tgt[max(0, j - K.SEL_REF):j]
                f = K.rel_features([r[:7] for r in W], [r[:7] for r in R])
                if f is None:
                    continue
                rs = np.nanmean([r[6] for r in R]) if np.isfinite([r[6] for r in R]).any() else 8.0
                out.append((f, int(np.mean([r[7] for r in W]) > 0.5), W[0][1], W[0][2], max(4.0, rs), W[-1][0], age))
    return out


def make():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, class_weight='balanced')


def logit(m, X):
    p = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def judge(data, vids, pool):
    """Leave-one-video-out on each dev-small video, training on `pool` minus that video. -> (AUC, top-1, n moments)."""
    ys, ss, top = [], [], []
    for v in vids:
        tr = [w for u in pool if u != v for w in data[u]]
        m = make().fit(np.array([w[0] for w in tr], float), np.array([w[1] for w in tr]))
        te = data[v]
        s = logit(m, np.array([w[0] for w in te], float))
        ys += [w[1] for w in te]
        ss += list(s)
        slots = collections.defaultdict(list)
        for w, sc in zip(te, s):
            slots[(w[5] // 12, w[6])].append((w, sc))
        for ws in slots.values():
            T = [(w, sc) for w, sc in ws if w[1] == 1]
            if not T:
                continue
            wt, st_ = max(T, key=lambda p: p[1])
            near = [sc for w, sc in ws if w[1] == 0 and np.hypot(w[2] - wt[2], w[3] - wt[3]) <= NEAR * wt[4]]
            if near:
                top.append(st_ > max(near))
    return roc_auc_score(ys, ss), float(np.mean(top)) if top else None, len(top)


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    V = {}
    for f in ('profiles.json', 'profiles_full.json'):
        for v in json.load(open(os.path.join(PDIR, f), encoding='utf-8')):
            if v['seq'].startswith('small/') or part(v['seq']).startswith('holdout'):
                continue                                                 # small_* = crops of dev videos; holdouts never
            V[v['seq']] = v
    data = {s: windows(v) for s, v in V.items()}
    parts = collections.Counter(part(s) for s in V)
    print('training videos by part:', dict(parts), ' windows:', sum(len(d) for d in data.values()),
          ' target:', sum(w[1] for d in data.values() for w in d))
    dev = [s for s in V if part(s) == 'dev_small']
    pools = {'all training videos': list(V), 'small + synth only': [s for s in V if part(s) in ('dev_small', 'synth')]}
    res = {}
    for name, pool in pools.items():
        auc, top1, n = judge(data, dev, pool)
        res[name] = {'auc_dev_small': round(auc, 4), 'top1_dev_small': round(top1, 4), 'moments': n, 'videos': len(pool)}
        print(f'{name:22s} ({len(pool)} videos): on dev-small, leave-one-video-out  AUC {auc:.3f}  top-1 {top1:.3f} ({n} moments)')
    best = max(res, key=lambda k: (res[k]['top1_dev_small'], res[k]['auc_dev_small']))
    tr = [w for s in pools[best] for w in data[s]]
    m = make().fit(np.array([w[0] for w in tr], float), np.array([w[1] for w in tr]))
    out = os.path.join(REPO, 'models', 'kin_select.joblib')
    joblib.dump(m, out)
    with open(out.replace('.joblib', '.json'), 'w', encoding='utf-8') as fo:
        json.dump({'features': K.REL_NAMES, 'pool': best, 'videos': sorted(pools[best]), 'judged': res,
                   'holdout_1': HOLDOUT_1, 'holdout_2': HOLDOUT_2}, fo, indent=1, ensure_ascii=False)
    print('chosen:', best, '->', out)
