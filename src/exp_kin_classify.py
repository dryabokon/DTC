# Is a candidate track the target? Separability of the KIN profiles as a plain classification problem.
#   sample  = one window (~1 s) of one candidate track (runs/profiles/*.json from exp_kin_profiles.py)
#   label   = 1 if the window lies on the target (ground truth), else 0
#   features: ABS - the window's own motion / look, divided by the video's median (cameras differ);
#             REL - the same relative to the TARGET's profile over the preceding 2 s (ratio of brightness / size, difference
#                   of speed / turn, how far the window starts from where the target was heading, frames since it was seen).
#             The reference profile is the ground-truth target (an oracle): this measures how separable the classes are,
#             not yet what KIN achieves with its own, possibly wrong, profile.
#   check:  leave-one-video-out (a video is never in its own training set; small_* are grouped with the full videos
#           they were cut from). Metrics: AUC over all windows, and at DECISION MOMENTS (other candidates near the
#           target): is the target ranked first (top-1) and by what margin.
# Output: runs/profiles/classify.json (for the report) + a summary on stdout.
#
#   python src/exp_kin_classify.py profiles.json profiles_full.json [--out classify.json]
import argparse
import collections
import json
import os
import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDIR = os.path.join(REPO, 'runs', 'profiles')
COLS = ['f', 'x', 'y', 'speed', 'rel_speed', 'turn', 'abs_turn', 'straight', 'accel', 'amp', 'size', 'label']
WIN, STRIDE = 12, 6                  # points (2 frames each): 24-frame windows every 12 frames
REF = 24                             # points of target history (48 frames = 2 s) for its profile
NEAR = 6.0                           # decision moment: another candidate starts within NEAR x the target's size of it
ABS = ['speed', 'rel_speed', 'abs_turn', 'straight', 'accel', 'amp', 'size']
REL = ['d_amp', 'd_size', 'd_speed', 'd_turn', 'd_straight', 'd_pos', 'gap']
GROUP = {'small_01': '29.10.26_11-58-02', 'small_02': '50_2026_03_24_13_23', 'small_03': 'launch_2'}


# ----------------------------------------------------------------------------------------------------------------------
def group_of(seq):
    n = seq.split('/')[-1]
    for k, v in GROUP.items():
        if n.startswith(k):
            return v
    for v in GROUP.values():
        if n.startswith(v):
            return v
    return n


def nmean(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


# ----------------------------------------------------------------------------------------------------------------------
def windows(video):
    """Rows: dict(video, group, kind, fe, track, label, ABS..., REL..., x0, y0)."""
    C = {c: i for i, c in enumerate(COLS)}
    tracks = []
    for t in video['tracks']:
        P = t['pts']
        if not P or len(P[0]) < len(COLS):
            raise SystemExit('profiles without per-point labels: re-run exp_kin_profiles.py')
        A = np.array([[np.nan if v is None else v for v in p[:-1]] for p in P], float)
        L = np.array([p[-1] == 'target' for p in P])
        tracks.append((t['id'], A, L))
    tgt = sorted([(a[i, 0], a[i]) for _, a, l in tracks for i in np.nonzero(l)[0]], key=lambda r: r[0])
    tf = np.array([r[0] for r in tgt]) if tgt else np.zeros(0)
    tA = np.array([r[1] for r in tgt]) if tgt else np.zeros((0, len(COLS) - 1))
    allw = [a[i:i + WIN] for _, a, _ in tracks for i in range(0, len(a) - WIN + 1, STRIDE)]
    med = {k: np.nanmedian(np.concatenate([w[:, C[k]] for w in allw])) if allw else 1.0 for k in ABS}
    rows = []
    for tid, A, L in tracks:
        for i in range(0, len(A) - WIN + 1, STRIDE):
            w, lw = A[i:i + WIN], L[i:i + WIN]
            f0, fe = w[0, 0], w[-1, 0]
            r = {'video': video['seq'], 'group': group_of(video['seq']), 'kind': video['kind'], 'fe': int(fe), 'track': tid,
                 'label': int(lw.mean() > 0.5), 'x0': w[0, 1], 'y0': w[0, 2]}
            for k in ABS:
                v = nmean(w[:, C[k]])
                r[k] = v / med[k] if med[k] and np.isfinite(med[k]) and med[k] > 0 and k not in ('straight',) else v
            j = np.searchsorted(tf, f0) if len(tf) else 0           # the target's last 2 s BEFORE this window
            ref = tA[max(0, j - REF):j]
            if len(ref) >= 4:
                rs = lambda k: nmean(ref[:, C[k]])
                last = ref[-1]
                gap = f0 - last[0]
                vx, vy = (ref[-1, 1] - ref[0, 1]) / max(1.0, ref[-1, 0] - ref[0, 0]), (ref[-1, 2] - ref[0, 2]) / max(1.0, ref[-1, 0] - ref[0, 0])
                px, py = last[1] + vx * gap, last[2] + vy * gap
                size = max(4.0, rs('size') if np.isfinite(rs('size')) else 8.0)
                r.update({'d_amp': np.log(max(1e-3, nmean(w[:, C['amp']])) / max(1e-3, rs('amp'))),
                          'd_size': np.log(max(0.5, nmean(w[:, C['size']])) / size) if np.isfinite(nmean(w[:, C['size']])) else np.nan,
                          'd_speed': nmean(w[:, C['speed']]) - rs('speed'), 'd_turn': nmean(w[:, C['abs_turn']]) - rs('abs_turn'),
                          'd_straight': nmean(w[:, C['straight']]) - rs('straight'),
                          'd_pos': np.log1p(np.hypot(w[0, 1] - px, w[0, 2] - py) / (size + 0.5 * np.hypot(vx, vy) * gap)),
                          'gap': np.log1p(gap), 'ref_x': px, 'ref_y': py, 'ref_size': size})
            else:
                r.update({k: np.nan for k in REL})
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------------------------------
def models():
    return {'logreg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')),
            'boosting': lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, class_weight='balanced')}


def cv_scores(X, y, g, make):
    """Out-of-video scores: each video scored by a model trained on all the other groups."""
    s = np.full(len(y), np.nan)
    for G in np.unique(g):
        te = g == G
        tr = ~te
        if y[tr].min() == y[tr].max() or te.sum() == 0:
            continue
        m = make()
        Xtr, Xte = X[tr], X[te]
        if not isinstance(m, HistGradientBoostingClassifier):           # logreg: no NaN - fill with the training median
            med = np.nanmedian(Xtr, axis=0)
            Xtr, Xte = np.where(np.isfinite(Xtr), Xtr, med), np.where(np.isfinite(Xte), Xte, med)
        m.fit(Xtr, y[tr])
        p = np.clip(m.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
        s[te] = np.log(p / (1 - p))
    return s


def safe_auc(y, s):
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if ok.any() and 0 < y[ok].sum() < ok.sum() else None


def decisions(rows, s):
    """Per time slot of a video: the target window vs the other windows starting near it."""
    by = collections.defaultdict(list)
    for r, v in zip(rows, s):
        if np.isfinite(v):
            by[(r['video'], r['fe'] // (2 * STRIDE))].append((r, v))
    out = []
    for (vid, _), rs in by.items():
        T = [(r, v) for r, v in rs if r['label'] == 1 and np.isfinite(r.get('ref_x', np.nan))]
        if not T:
            continue
        rt, vt = max(T, key=lambda p: p[1])
        near = [v for r, v in rs if r['label'] == 0 and np.hypot(r['x0'] - rt['x0'], r['y0'] - rt['y0']) <= NEAR * rt['ref_size']]
        if near:
            out.append({'video': vid, 'margin': float(vt - max(near)), 'n': len(near)})
    return out


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('profiles', nargs='+')
    ap.add_argument('--out', default='classify.json')
    ap.add_argument('--skip', default='small/', help='leave out videos whose path starts with this (small_* = crops of full videos)')
    a = ap.parse_args()
    V = []
    for p in a.profiles:
        V += json.load(open(os.path.join(PDIR, p), encoding='utf-8'))
    seen, Vu = set(), []
    for v in V:                                        # the same video in two files: keep one
        if v['seq'] not in seen and not (a.skip and v['seq'].startswith(a.skip)):
            seen.add(v['seq'])
            Vu.append(v)
    rows = [r for v in Vu for r in windows(v)]
    rows = [r for r in rows if np.isfinite(r.get('d_pos', np.nan)) or r['label'] == 0]
    y = np.array([r['label'] for r in rows])
    g = np.array([r['group'] for r in rows])
    print(f'{len(Vu)} videos, {len(rows)} windows: target {y.sum()}, other {len(y) - y.sum()}')
    sets = {'ABS': ABS, 'REL': REL, 'ABS+REL': ABS + REL}
    res = {'features': {'ABS': ABS, 'REL': REL}, 'n': {'videos': len(Vu), 'windows': len(rows), 'target': int(y.sum())}, 'runs': {}}
    best = None
    for sname, cols in sets.items():
        X = np.array([[r.get(c, np.nan) for c in cols] for r in rows], float)
        for mname, make in models().items():
            s = cv_scores(X, y, g, make)
            D = decisions(rows, s)
            per = {}
            for vid in sorted({r['video'] for r in rows}):
                m = np.array([r['video'] == vid for r in rows])
                dv = [d for d in D if d['video'] == vid]
                per[vid] = {'auc': safe_auc(y[m], s[m]), 'target': int(y[m].sum()), 'other': int((1 - y[m]).sum()),
                            'decisions': len(dv), 'top1': (sum(d['margin'] > 0 for d in dv) / len(dv)) if dv else None}
            real = np.array([r['kind'] == 'real' for r in rows])
            key = f'{sname} · {mname}'
            res['runs'][key] = {'auc_all': safe_auc(y, s), 'auc_real': safe_auc(y[real], s[real]),
                                'ap_real': float(average_precision_score(y[real & np.isfinite(s)], s[real & np.isfinite(s)])),
                                'decisions': len(D), 'top1': sum(d['margin'] > 0 for d in D) / max(1, len(D)),
                                'top1_real': (lambda dd: sum(d['margin'] > 0 for d in dd) / max(1, len(dd)))([d for d in D if not d['video'].startswith('synth')]),
                                'margins': [round(d['margin'], 2) for d in D], 'margin_videos': [d['video'] for d in D], 'per_video': per}
            R = res['runs'][key]
            print(f'{key:22s} AUC all {R["auc_all"]:.3f} real {R["auc_real"]:.3f}  AP real {R["ap_real"]:.3f}  '
                  f'decision moments {R["decisions"]}: top-1 {R["top1"]:.3f} (real {R["top1_real"]:.3f})', flush=True)
            if best is None or (R['top1_real'], R['auc_real'] or 0) > (res['runs'][best]['top1_real'], res['runs'][best]['auc_real'] or 0):
                best, bestS, bestX, bestCols = key, s, X, cols
    res['best'] = best
    # scores of the best run, for the histograms
    res['scores'] = {'target': [round(float(v), 2) for v, l in zip(bestS, y) if l == 1 and np.isfinite(v)],
                     'other': [round(float(v), 2) for v, l in zip(bestS, y) if l == 0 and np.isfinite(v)]}
    # what matters: logistic-regression weights on standardized features (all data), univariate AUCs
    Xall = np.array([[r.get(c, np.nan) for c in ABS + REL] for r in rows], float)
    med = np.nanmedian(Xall, axis=0)
    Xf = np.where(np.isfinite(Xall), Xall, med)
    lr = models()['logreg']().fit(Xf, y)
    res['weights'] = {c: round(float(w), 3) for c, w in zip(ABS + REL, lr[-1].coef_[0])}
    res['uni_auc'] = {c: safe_auc(y, Xall[:, i]) for i, c in enumerate(ABS + REL)}
    # pictures: PCA and t-SNE of a sample (all targets up to 1500 + others up to 2500), standardized ABS+REL
    rng = np.random.default_rng(0)
    it, io = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    idx = np.concatenate([rng.choice(it, min(1500, len(it)), replace=False), rng.choice(io, min(2500, len(io)), replace=False)])
    Z = StandardScaler().fit_transform(Xf[idx])
    pc = PCA(2).fit(Z)
    P2 = pc.transform(Z)
    T2 = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(Z)
    ok = np.isfinite(bestS[idx])
    res['embed'] = {'pca_var': [round(float(v), 3) for v in pc.explained_variance_ratio_],
                    'pts': [[round(float(P2[k, 0]), 2), round(float(P2[k, 1]), 2), round(float(T2[k, 0]), 2), round(float(T2[k, 1]), 2),
                             int(y[i]), int(rows[i]['kind'] == 'real'), (round(float(bestS[i]), 2) if ok[k] else None)]
                            for k, i in enumerate(idx)]}
    with open(os.path.join(PDIR, a.out), 'w', encoding='utf-8') as fo:
        json.dump(res, fo, separators=(',', ':'))
    print('best:', best, '->', os.path.join(PDIR, a.out))


if __name__ == '__main__':
    main()
