"""report.html for a decision data set of exp_kin_decisions.py: how strong are the features, per decision.

The page is a spec rendered by the report skill (.claude/skills/report/scripts/report.py): verdict, status bar, KPIs,
findings, tabs; the charts are html blocks.

Every score is out-of-video: a boosting classifier is fitted on the other videos and scores the left-out one (events of one
video are dependent; the honest sample size is the number of videos). Charts are inline SVG, the page has no dependencies.
Also written: scores.csv (the out-of-video score of every row and feature set) for your own curves."""
import os, sys, json, html, collections
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M, L, P = ['d_speed', 'd_turn', 'd_v'], ['d_amp', 'd_size'], ['ncc']
def pre(r, cols): return ['%s_%s' % (r, c) for c in cols]
SETS = collections.OrderedDict([                                         # name -> columns; the first five are drawn
    ('motion', pre('s', M)), ('look', pre('s', L)), ('profile', pre('s', M + L)), ('profile + patch', pre('s', M + L + P)),
    ('profile + patch + position', pre('s', M + L + P + ['d_pos', 'age'])),
    ('patch alone', pre('s', P)), ('position alone', pre('s', ['d_pos', 'age'])),
    ('+ click reference', pre('s', M + L + P + ['d_pos', 'age']) + ['c_d_amp', 'c_d_size', 'c_ncc']),
    ('oracle: profile', pre('o', M + L)), ('oracle: profile + patch', pre('o', M + L + P)),
    ('oracle: profile + patch + position', pre('o', M + L + P + ['d_pos', 'age']))])
DRAWN = list(SETS)[:5]
HOLD = collections.OrderedDict([
    ('change in 1 s: motion + look', pre('s', M + L)), ('change in 1 s: + patch', pre('s', M + L + P)),
    ('vs the click: look + patch', ['c_d_amp', 'c_d_size', 'c_ncc']),
    ('both', pre('s', M + L + P) + ['c_d_amp', 'c_d_size', 'c_ncc']),
    ('both + track state (miss, hits)', pre('s', M + L + P) + ['c_d_amp', 'c_d_size', 'c_ncc', 'miss', 'hits'])])
SINGLE = pre('s', M + L + P + ['d_pos']) + ['c_d_amp', 'c_d_size', 'c_ncc'] + pre('o', M + L + P + ['d_pos'])
SER = ['--s1', '--s2', '--s3', '--s4', '--s5']
# ----------------------------------------------------------------------------------------------------------------------
def lovo(df, cols, y):
    """out-of-video scores (NaN where a fold has one class)"""
    X = df[cols].to_numpy(float); g = df['video'].to_numpy(); s = np.full(len(df), np.nan)
    for v in np.unique(g):
        te = g == v
        if len(np.unique(y[~te])) < 2: continue
        s[te] = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.1, random_state=0).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return s
def auc(y, s):
    ok = np.isfinite(s)
    return (roc_auc_score(y[ok], s[ok]), average_precision_score(y[ok], s[ok])) if ok.sum() and len(np.unique(y[ok])) == 2 else (np.nan, np.nan)
def f2(x): return '-' if x is None or not np.isfinite(x) else '%.2f' % x
def f3(x): return '-' if x is None or not np.isfinite(x) else '%.3f' % x
# ----------------------------------------------------------------------------------------------------------------------
def thin(x, y, n=70):
    """<= n points of a curve, ends kept"""
    ix = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)); return np.asarray(x)[ix], np.asarray(y)[ix]
def chart(series, xl, yl, title, diag=False, w=430, h=330, xmax=1.0, ymax=1.0, tip='%s: %s %.2f, %s %.2f'):
    """a line chart: series = [(name, x, y)], axes 0..xmax / 0..ymax; hover = a point's tooltip (the curves end in one point, so they are named in the legend)"""
    l, r, t, b = 46, 26, 14, 40; W, H = w - l - r, h - t - b
    X = lambda v: l + W * min(max(v / xmax, 0), 1); Y = lambda v: t + H * (1 - min(max(v / ymax, 0), 1))
    o = ['<figure class="ch"><figcaption>%s</figcaption><svg viewBox="0 0 %d %d" role="img" aria-label="%s">' % (html.escape(title), w, h, html.escape(title))]
    for k in range(6):
        gx, gy = X(xmax * k / 5), Y(ymax * k / 5)
        o.append('<line class="g" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/><line class="g" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/>' % (gx, t, gx, t + H, l, gy, l + W, gy))
        o.append('<text class="tk" x="%.1f" y="%d" text-anchor="middle">%g</text><text class="tk" x="%d" y="%.1f" text-anchor="end">%g</text>'
                 % (gx, t + H + 15, round(xmax * k / 5, 2), l - 6, gy + 4, round(ymax * k / 5, 2)))
    if diag: o.append('<line class="dg" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (X(0), Y(0), X(xmax), Y(ymax)))
    o.append('<text class="ax" x="%.1f" y="%d" text-anchor="middle">%s</text><text class="ax" transform="translate(12 %.1f) rotate(-90)" text-anchor="middle">%s</text>'
             % (l + W / 2, h - 6, html.escape(xl), t + H / 2, html.escape(yl)))
    for k, (name, x, y) in enumerate(series):
        if not len(x): continue
        x, y = thin(x, y)
        o.append('<polyline class="ln" style="stroke:var(%s)" points="%s"/>' % (SER[k % 5], ' '.join('%.1f,%.1f' % (X(a), Y(c)) for a, c in zip(x, y))))
        for a, c in zip(x, y):
            o.append('<circle class="hit" cx="%.1f" cy="%.1f" r="7"><title>%s</title></circle>' % (X(a), Y(c), html.escape(tip % (name, xl, a, yl, c))))
    o.append('</svg><div class="lg">' + ''.join('<span><i style="background:var(%s)"></i>%d %s</span>' % (SER[k % 5], k + 1, html.escape(n)) for k, (n, _, _) in enumerate(series)) + '</div></figure>')
    return ''.join(o)
def hist(groups, title, lo, hi, bins=30, w=300, h=200):
    """density step lines of a feature per class: groups = [(name, values)]"""
    edges = np.linspace(lo, hi, bins + 1); ser = []; top = 1e-9
    for name, v in groups:
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        d = np.histogram(np.clip(v, lo, hi), edges)[0] / max(len(v), 1); top = max(top, d.max()); ser.append((name, d, len(v)))
    l, r, t, b = 30, 8, 8, 26; W, H = w - l - r, h - t - b
    o = ['<figure class="ch sm"><figcaption>%s</figcaption><svg viewBox="0 0 %d %d" role="img" aria-label="%s">' % (html.escape(title), w, h, html.escape(title))]
    o.append('<line class="g" x1="%d" y1="%d" x2="%d" y2="%d"/>' % (l, t + H, l + W, t + H))
    for k in range(5):
        o.append('<text class="tk" x="%.1f" y="%d" text-anchor="middle">%g</text>' % (l + W * k / 4, t + H + 14, round(lo + (hi - lo) * k / 4, 2)))
    o.append('<text class="tk" x="%d" y="%d" text-anchor="end">%.0f%%</text><text class="tk" x="%d" y="%d" text-anchor="end">0</text>' % (l - 4, t + 8, 100 * top, l - 4, t + H))
    for k, (name, d, n) in enumerate(ser):
        pts = []
        for j, c in enumerate(d):
            y = t + H * (1 - c / top); pts += ['%.1f,%.1f' % (l + W * j / bins, y), '%.1f,%.1f' % (l + W * (j + 1) / bins, y)]
        o.append('<polyline class="ln" style="stroke:var(%s)" points="%s"><title>%s (n=%d)</title></polyline>' % (SER[k], ' '.join(pts), html.escape(name), n))
    o.append('</svg></figure>')
    return ''.join(o)
# ----------------------------------------------------------------------------------------------------------------------
def build(d):
    df = pd.read_csv(os.path.join(d, 'decisions.csv'), dtype={'video': str}); cfg = json.load(open(os.path.join(d, 'config.json')))
    y = df['label'].to_numpy(int); vids = sorted(df['video'].unique())
    ev = df.groupby('event').agg(video=('video', 'first'), state=('state', 'first'), present=('target_present', 'first'), n=('label', 'size'),
                                 side=('side', 'first'), cur_on=('label', lambda s: np.nan)).drop(columns='cur_on')
    cur = df[df.is_current == 1].set_index('event')['label']; ev['cur_on'] = cur.reindex(ev.index)
    near_neg = (df.label == 0) & (df.dist_to_gt <= 3 * df.side)
    out = pd.DataFrame({'event': df.event, 'track_id': df.track_id, 'label': df.label})
    S = {}
    for name, cols in SETS.items():
        S[name] = lovo(df, cols, y); out['cand: ' + name] = np.round(S[name], 4)
    # ---- 1. per candidate: on target or not
    cand_rows = []; roc, pr, roc_h = [], [], []
    hard = (df.label == 1) | near_neg
    for name in SETS:
        a, ap = auc(y, S[name]); ah, aph = auc(y[hard.to_numpy()], S[name][hard.to_numpy()])
        pv = [auc(y[(df.video == v).to_numpy()], S[name][(df.video == v).to_numpy()])[0] for v in vids]; pv = [x for x in pv if np.isfinite(x)]
        cand_rows.append([name, f3(a), f3(ap), f3(ah), f3(aph), f2(min(pv)) + ' / ' + f2(np.median(pv)) + ' / ' + f2(max(pv))])
        if name in DRAWN:
            ok = np.isfinite(S[name]); fp, tp, _ = roc_curve(y[ok], S[name][ok]); roc.append((name, fp, tp))
            p_, r_, _ = precision_recall_curve(y[ok], S[name][ok]); pr.append((name, r_[::-1], p_[::-1]))
            okh = ok & hard.to_numpy(); p_, r_, _ = precision_recall_curve(y[okh], S[name][okh]); roc_h.append((name, r_[::-1], p_[::-1]))
    # ---- single features
    single = []
    for c in SINGLE:
        v = df[c].to_numpy(float); s = v if c.endswith('ncc') else -v; ok = np.isfinite(v)
        a = roc_auc_score(y[ok], s[ok]) if ok.sum() and len(np.unique(y[ok])) == 2 else np.nan
        okh = ok & hard.to_numpy(); ah = roc_auc_score(y[okh], s[okh]) if len(np.unique(y[okh])) == 2 else np.nan
        single.append([c, {'s': 'self', 'o': 'oracle', 'c': 'click'}[c[0]], f3(a), f3(ah), '%d%%' % (100 * ok.mean())])
    hists = []
    for c, lo, hi in (('s_d_speed', 0, 4), ('s_d_turn', 0, 0.3), ('s_d_v', 0, 6), ('s_d_amp', 0, 2), ('s_d_size', 0, 1.5), ('s_ncc', -0.2, 1), ('s_d_pos', 0, 8), ('c_ncc', -0.2, 1)):
        hists.append(hist([('on target', df.loc[df.label == 1, c]), ('near, not the target', df.loc[near_neg, c]), ('far, not the target', df.loc[(df.label == 0) & ~near_neg, c])], c, lo, hi))
    # ---- 2. acquire (lost) and 3. switch (track): event level
    def top_of(score, rows):                                             # best candidate of each event among `rows`
        t = pd.DataFrame({'event': df.event[rows], 's': score[rows.to_numpy()], 'label': df.label[rows]}).dropna(subset=['s'])
        return t.loc[t.groupby('event')['s'].idxmax()].set_index('event')
    acq_ev = ev[ev.state == 'lost']; sw_ev = ev[(ev.state == 'track') & (ev.n > 1) & ev.cur_on.notna()]
    acq_rows, acq_curves, sw_rows, sw_curves = [], [], [], []
    for name in SETS:
        s = S[name]
        top = top_of(s, df.event.isin(acq_ev.index)); n = len(top)
        if n:
            o = top.sort_values('s', ascending=False); k = np.arange(1, n + 1); prec = o.label.cumsum().to_numpy() / k; cov = k / n
            def at(c): return prec[min(int(np.ceil(c * n)) - 1, n - 1)]
            okp = np.nonzero(prec >= 0.9)[0]
            acq_rows.append([name, f2(o.label.mean()), f2(at(0.5)), f2(at(0.25)), '%.0f%%' % (100 * cov[okp[-1]]) if len(okp) else '0%'])
            if name in DRAWN: acq_curves.append((name, cov, prec))
        # switch: margin of the best rival over the current track
        rows = df.event.isin(sw_ev.index)
        riv = top_of(s, rows & (df.is_current == 0)); cs = pd.Series(s[(rows & (df.is_current == 1)).to_numpy()], index=df.event[rows & (df.is_current == 1)])
        t = riv.join(cs.rename('cur'), how='inner').join(sw_ev[['cur_on']]).dropna(subset=['cur']); t['m'] = t.s - t.cur
        pos = t[(t.cur_on == 0)]; neg = t[t.cur_on == 1]
        if len(pos) and len(neg):
            th = np.quantile(t.m, np.linspace(1, 0, 60)); good = [((pos.m >= x) & (pos.label == 1)).mean() for x in th]; bad = [((neg.m >= x) & (neg.label == 0)).mean() for x in th]
            def good_at(b): return max([g for g, bb in zip(good, bad) if bb <= b] + [0.0])
            sw_rows.append([name, f2(good_at(0.01)), f2(good_at(0.05)), f2(good_at(0.10)), f2((pos.label == 1).mean())])
            if name in DRAWN: sw_curves.append((name, np.array(bad), np.array(good)))
    # ---- 4. hold: is the current track still the target
    hd = df[df.is_current == 1].reset_index(drop=True); yh = 1 - hd['label'].to_numpy(int)       # positive = the track is OFF the target
    hold_rows, hroc, hpr = [], [], []
    hout = pd.DataFrame({'event': hd.event, 'track_id': hd.track_id, 'off_target': yh})
    for k, (name, cols) in enumerate(HOLD.items()):
        s = lovo(hd, cols, yh); a, ap = auc(yh, s); ok = np.isfinite(s)
        fp, tp, _ = roc_curve(yh[ok], s[ok]); p_, r_, _ = precision_recall_curve(yh[ok], s[ok])
        def tpr_at(f): return float(np.interp(f, fp, tp))
        hold_rows.append([name, f3(a), f3(ap), f2(tpr_at(0.01)), f2(tpr_at(0.05)), f2(tpr_at(0.10))])
        hroc.append((name, fp, tp)); hpr.append((name, r_[::-1], p_[::-1]))
        hout['hold: ' + name] = np.round(s, 4)
    # ---- slices of the main set, per candidate + acquire
    main = 'profile + patch + position'; s = S[main]; sl = []
    def slice_row(nm, mask):
        m = mask.to_numpy(); a, ap = auc(y[m], s[m]); mh = m & hard.to_numpy(); ah, _ = auc(y[mh], s[mh])
        e = set(df.event[mask]); t = top_of(s, df.event.isin([x for x in acq_ev.index if x in e]) & mask)
        return [nm, '%d' % df.event[mask].nunique(), '%d' % m.sum(), f3(a), f3(ah), f3(ap), (f2(t.label.mean()) + ' (n=%d)' % len(t)) if len(t) else '-']
    sl.append(slice_row('all', df.label >= 0))
    sl.append(slice_row('target < 16 px', df.side < 16)); sl.append(slice_row('target >= 16 px', df.side >= 16))
    sl.append(slice_row('reference <= 2 s old', df.s_age <= 48)); sl.append(slice_row('reference 2-6 s old', (df.s_age > 48) & (df.s_age <= 144)))
    sl.append(slice_row('reference > 6 s old', df.s_age > 144))
    sl.append(slice_row('state lost', df.state == 'lost')); sl.append(slice_row('state track', df.state == 'track'))
    pvt = []
    for v in vids:
        m = df.video == v; e = ev[ev.video == v]; a, ap = auc(y[m.to_numpy()], s[m.to_numpy()]); h = hd[hd.video == v]
        t = top_of(s, df.event.isin(e[e.state == 'lost'].index))
        pvt.append([v, '%d' % len(e), '%d' % m.sum(), '%.0f' % e.side.median(), '%.1f' % e.n.mean(), '%d%%' % (100 * (e.state == 'lost').mean()),
                    '%d%%' % (100 * (1 - h.label.mean())) if len(h) else '-', '%d%%' % (100 * e.present.mean()), f3(a), f3(ap), (f2(t.label.mean()) + ' (n=%d)' % len(t)) if len(t) else '-'])
    out.to_csv(os.path.join(d, 'scores.csv'), index=False)
    hout.to_csv(os.path.join(d, 'scores_hold.csv'), index=False)
    # ---- the page: a spec for the report skill (.claude/skills/report), charts as html blocks
    nE = len(ev); nl = int((ev.state == 'lost').sum()); off = float(1 - hd.label.mean()); nt = nE - nl
    key = {r[0]: r for r in cand_rows}; kacq = {r[0]: r for r in acq_rows}; ksw = {r[0]: r for r in sw_rows}; kh = hold_rows[-1]
    oracle = 'oracle: profile + patch + position'; fl = lambda x: float(x) if x not in ('-', None) else float('nan')
    def grade(v, good, warn): return 'good' if v >= good else ('warn' if v >= warn else 'bad')
    a_all, a_near, a_prof = fl(key[main][1]), fl(key[main][3]), fl(key['profile'][1]); a_pos = fl(key['position alone'][1])
    acq, acq_o = fl(kacq[main][1]), fl(kacq[oracle][1]); sw5, sw5_o = fl(ksw[main][2]), fl(ksw[oracle][2]); h5, hauc = fl(kh[4]), fl(kh[1])
    click = '+ click reference'; lost_absent = int((acq_ev.present == 0).sum()); off_n = int((hd.label == 0).sum())
    T = lambda cols, rows, num=None: {'type': 'table', 'columns': cols, 'rows': rows, 'num': num if num is not None else list(range(2, len(cols) + 1))}
    C = lambda *charts: {'type': 'html', 'html': STYLE + '<div class="kd-row">' + ''.join(charts) + '</div>'}
    txt = lambda t: {'type': 'text', 'text': t}
    findings = [
        {'status': grade(acq, 0.9, 0.75), 'label': 'acquire', 'title': 'Lost target: the best candidate is the target in %.0f %% of the events' % (100 * acq), 'sub': '%d events' % nl,
         'right': 'ceiling %.2f' % acq_o, 'open': True,
         'checks': [{'ok': kacq[main][4] != '0%', 'text': 'some threshold gives picks with precision >= 0.9', 'detail': 'coverage with precision >= 0.9: %s (oracle reference: %s)' % (kacq[main][4], kacq[oracle][4])},
                    {'ok': lost_absent == 0, 'text': 'the target is always among the candidates', 'detail': 'absent in %d of %d events (%.0f %%)' % (lost_absent, nl, 100 * lost_absent / max(nl, 1))}],
         'text': 'The features cannot tell when to take a candidate: precision barely moves with the threshold.'},
        {'status': grade(sw5, 0.8, 0.5), 'label': 'switch', 'title': 'Switching to a rival: %.0f %% of the good switches at 5 %% bad ones' % (100 * sw5), 'sub': 'state track with a rival',
         'right': 'ceiling %.2f' % sw5_o, 'open': True,
         'checks': [{'ok': sw5 >= 0.5, 'text': 'at least half of the good switches at 5 % bad', 'detail': 'own reference %.2f, with the click reference %.2f, oracle reference %.2f' % (sw5, fl(ksw[click][2]), sw5_o)}],
         'text': 'When the tracker sits on a wrong object, its own reference describes that object, so the true target does not look better.'},
        {'status': grade(h5, 0.8, 0.5), 'label': 'hold', 'title': 'Followed track: %.0f %% of the wrong ones caught at 5 %% false alarms' % (100 * h5), 'sub': '%d followed frames, %d off target' % (len(hd), off_n),
         'right': 'ROC AUC %.2f' % hauc, 'open': True,
         'checks': [{'ok': off < 0.05, 'text': 'the followed track is on the target', 'detail': 'off target in %.0f %% of the followed frames' % (100 * off)},
                    {'ok': h5 >= 0.5, 'text': 'half of the wrong tracks caught at 5 % false alarms', 'detail': '%.2f' % h5}]},
        {'status': 'warn', 'label': 'score', 'title': 'ROC AUC %.2f per candidate is carried by position' % a_all, 'sub': 'all negatives', 'right': 'near negatives %.2f' % a_near, 'open': True,
         'checks': [{'ok': a_prof >= 0.75, 'text': 'the profile (motion + brightness + size) separates on its own', 'detail': 'ROC AUC %.2f; position alone %.2f' % (a_prof, a_pos)},
                    {'ok': a_near >= 0.8, 'text': 'separates the target from candidates next to it', 'detail': 'ROC AUC %.2f against negatives within 3 target sizes (oracle reference %.2f)' % (a_near, fl(key[oracle][3]))}],
         'text': 'Most wrong candidates are far away; position removes them and the curve looks strong. This is the high score seen in earlier feature studies.'},
        {'status': 'good', 'label': 'ref', 'title': 'A reference that does not drift helps every decision', 'sub': 'click reference added',
         'right': 'AUC %.2f -> %.2f' % (a_all, fl(key[click][1])),
         'checks': [{'ok': True, 'text': 'acquire', 'detail': '%.2f -> %.2f' % (acq, fl(kacq[click][1]))}, {'ok': True, 'text': 'switch at 5 % bad', 'detail': '%.2f -> %.2f' % (sw5, fl(ksw[click][2]))},
                    {'ok': True, 'text': 'oracle reference (ceiling)', 'detail': 'AUC %.2f, acquire %.2f, switch %.2f' % (fl(key[oracle][1]), acq_o, sw5_o)}]},
        {'status': 'note', 'label': 'sample', 'title': 'The sample is %d videos, not %d events' % (len(vids), nE), 'sub': 'events of one video are dependent',
         'right': 'AUC per video %s' % key[main][5].replace(' / ', ' .. '), 'text': 'Scores are out-of-video. A few videos give most of the hard events; see the tab Videos.'}]
    legend3 = '<div class="kd-lg"><span><i style="background:var(--s1)"></i>on target</span><span><i style="background:var(--s2)"></i>near, not the target</span><span><i style="background:var(--s3)"></i>far, not the target</span></div>'
    spec = {
        'title': 'KIN decisions: how strong are the features', 'crumbs': [{'text': 'runs'}, {'text': 'kin_decisions'}, {'text': os.path.basename(os.path.normpath(d))}],
        'meta': ['%s on %s' % (cfg['model'], cfg['folder']), '%d videos, laptop x86' % len(vids), '%d events (every %d frames)' % (nE, cfg['step']), '%d candidate rows' % len(df),
                 'reference >= %d frames old' % cfg['ref_age']],
        'verdict': {'status': 'bad' if min(acq, sw5, h5) < 0.5 else 'warn', 'text': 'Not enough for one-shot decisions'},
        'bar': {'good': int((hd.label == 1).sum()), 'bad': off_n, 'warn': nl - lost_absent, 'note': lost_absent},
        'bar_labels': {'good': 'events: followed track on the target', 'bad': 'followed track off the target', 'warn': 'lost, the target is among the candidates', 'note': 'lost, no candidate is the target'},
        'kpis': [{'label': 'acquire: best candidate is the target', 'value': '%.2f' % acq, 'status': grade(acq, 0.9, 0.75), 'hint': 'oracle reference %.2f; %d events' % (acq_o, nl)},
                 {'label': 'switch: good ones at 5 % bad', 'value': '%.2f' % sw5, 'status': grade(sw5, 0.8, 0.5), 'hint': 'oracle reference %.2f' % sw5_o},
                 {'label': 'hold: wrong tracks caught at 5 % false alarms', 'value': '%.2f' % h5, 'status': grade(h5, 0.8, 0.5), 'hint': '%.0f %% of followed frames are off target' % (100 * off)},
                 {'label': 'per candidate ROC AUC, near negatives', 'value': '%.2f' % a_near, 'status': grade(a_near, 0.9, 0.75), 'hint': 'all negatives %.2f; position alone %.2f' % (a_all, a_pos)}],
        'tabs': [
            {'title': 'Overview', 'id': 'overview', 'sections': [
                {'title': 'Findings', 'note': 'worst first', 'blocks': [{'type': 'items', 'items': findings}]},
                {'title': 'What is in the table', 'blocks': [txt(
                    'One event = one frame where the tracker has candidates and the target is labelled. One row = one candidate of that event; label = 1 when its centre is inside the '
                    'ground-truth box (+2 px). Candidates are the tracker\'s own confirmed tracks.\n\n'
                    'Features compare a candidate with a reference of the target. s_ = self: the tracker\'s own track at least 1 s ago (what a real tracker has, possibly a wrong object). '
                    'o_ = oracle: the true track at least 1 s ago (the ceiling). c_ = the target at the click.\n\n'
                    'Every score is out-of-video: a boosting classifier fitted on the other videos. Colours of the numbers: per-candidate AUC and acquire precision good from 0.90, '
                    'orange from 0.75; switch and hold good from 0.80, orange from 0.50.'),
                    T(['', 'events', 'share'], [['state track (hold / switch)', nt, '%d%%' % round(100 * nt / nE)], ['state lost (acquire)', nl, '%d%%' % round(100 * nl / nE)],
                                               ['target among the candidates', int(ev.present.sum()), '%d%%' % round(100 * ev.present.mean())],
                                               ['followed track is off the target', off_n, '%d%% of followed' % round(100 * off)]])]}]},
            {'title': 'Per candidate', 'id': 'candidate', 'note': '%.2f' % a_near, 'sections': [
                {'title': 'Is this candidate the target?', 'note': 'ROC and precision-recall', 'blocks': [
                    txt('All negatives flatters the features: most wrong candidates are far away and position alone removes them. Near negatives keeps only wrong candidates within 3 target '
                        'sizes of the target - the ones a tracker can really confuse. (With near negatives the positives are the majority, so average precision is high by itself: read the AUC.)'),
                    C(chart(roc, 'false positive rate', 'true positive rate', 'ROC, all negatives', diag=True), chart(pr, 'recall', 'precision', 'Precision-recall, all negatives'),
                      chart(roc_h, 'recall', 'precision', 'Precision-recall, near negatives only')),
                    T(['feature set', 'ROC AUC', 'avg precision', 'ROC AUC, near negatives', 'avg precision, near negatives', 'ROC AUC per video: min / median / max'], cand_rows)]},
                {'title': 'Features one by one', 'note': 'raw feature, no model; 0.5 = no information', 'blocks': [
                    T(['feature', 'reference', 'ROC AUC', 'ROC AUC, near negatives', 'coverage (rows with the feature)'], single),
                    {'type': 'html', 'html': STYLE + legend3 + '<div class="kd-row">' + ''.join(hists) + '</div>'},
                    txt('Share of rows per bin; values beyond the axis are counted in the last bin.')]}]},
            {'title': 'Acquire', 'id': 'acquire', 'note': '%.2f' % acq, 'sections': [
                {'title': 'The target is lost: take the best candidate or wait?', 'note': '%d events in state lost' % nl, 'blocks': [
                    txt('The best-scored candidate is taken when its score is above a threshold. Coverage = share of events where a candidate is taken; precision = share of those where it '
                        'is the target. In %d %% of these events the target is not among the candidates at all: there every pick is wrong.' % round(100 * lost_absent / max(nl, 1))),
                    C(chart(acq_curves, 'coverage', 'precision of the pick', 'Acquire: precision against coverage')),
                    T(['feature set', 'precision, always pick', 'precision at 50 % coverage', 'precision at 25 % coverage', 'coverage with precision >= 0.9'], acq_rows)]}]},
            {'title': 'Switch', 'id': 'switch', 'note': '%.2f' % sw5, 'sections': [
                {'title': 'Another candidate against the track we follow', 'note': 'events in state track with a rival', 'blocks': [
                    txt('Switch when (rival score - current score) is above a threshold. Good switch = the current track is off the target and the rival is on it (share of the events where '
                        'the current track is off). Bad switch = the current track was on the target and the rival is not (share of the events where the current track is on).'),
                    C(chart(sw_curves, 'bad switches', 'good switches', 'Switch: good against bad', diag=True)),
                    T(['feature set', 'good switches at 1 % bad', 'at 5 % bad', 'at 10 % bad', 'ceiling: the best rival is the target when the current is off'], sw_rows)]}]},
            {'title': 'Hold', 'id': 'hold', 'note': '%.2f' % h5, 'sections': [
                {'title': 'Is the track we follow still the target?', 'note': '%d followed frames, %d %% off the target' % (len(hd), round(100 * off)), 'blocks': [
                    txt('Positive = the track is OFF the target (an alarm). "Change in 1 s" compares the track with itself a second ago; "vs the click" with the target at the click.'),
                    C(chart(hroc, 'false alarm rate', 'wrong tracks caught', 'Hold: ROC', diag=True), chart(hpr, 'recall', 'precision', 'Hold: precision-recall')),
                    T(['feature set', 'ROC AUC', 'avg precision', 'caught at 1 % false alarms', 'at 5 %', 'at 10 %'], hold_rows)]}]},
            {'title': 'Slices', 'id': 'slices', 'sections': [
                {'title': 'Slices', 'note': main + ', self reference', 'blocks': [
                    T(['slice', 'events', 'rows', 'ROC AUC', 'ROC AUC, near negatives', 'avg precision', 'acquire: best candidate is the target'], sl)]}]},
            {'title': 'Videos', 'id': 'videos', 'note': len(vids), 'sections': [
                {'title': 'Per video', 'note': 'the unit that is really independent', 'blocks': [
                    T(['video', 'events', 'rows', 'target px', 'candidates / event', 'state lost', 'followed track off target', 'target among candidates', 'ROC AUC', 'avg precision', 'acquire top-1'], pvt)]}]},
            {'title': 'Files', 'id': 'files', 'sections': [{'title': 'Files', 'blocks': [txt(
                'decisions.csv - one row per candidate (columns in the docstring of src/exp_kin_decisions.py).\n\n'
                'scores.csv - the out-of-video score of every row per feature set (columns "cand: ..."), same row order; scores_hold.csv - the same for the followed track.\n\n'
                'Rebuild this page: python src/exp_kin_decisions.py report <this folder>.')]}]}]}
    sys.path.insert(0, os.path.join(REPO, '.claude', 'skills', 'report', 'scripts'))
    import report
    report.write(spec, os.path.join(d, 'report.html'))
    json.dump(spec, open(os.path.join(d, 'report_spec.json'), 'w', encoding='utf-8'), indent=1, default=str)
    print('report ->', os.path.join(d, 'report.html'))
# ----------------------------------------------------------------------------------------------------------------------
# charts are one-off content of this report (html blocks); they wear the report skill's tokens (--text, --muted, --line)
STYLE = """<style>
:root,html[data-theme="light"]{--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac}
html[data-theme="dark"]{--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}
.kd-row{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:flex-start}.ch{margin:8px 0;flex:1 1 360px;max-width:440px}.ch.sm{flex:1 1 230px;max-width:300px}
.ch figcaption{font-weight:600;font-size:13px;margin-bottom:2px}.ch svg{width:100%;height:auto;display:block}
.ch .g{stroke:var(--line);stroke-width:1}.ch .dg{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 4}.ch .ln{fill:none;stroke-width:2;stroke-linejoin:round}
.ch .tk{fill:var(--muted);font-size:10.5px}.ch .ax{fill:var(--muted);font-size:11.5px}.ch .hit{fill:transparent}.ch .hit:hover{fill:var(--text);fill-opacity:.25}
.lg,.kd-lg{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12.5px;margin:4px 0 6px}.lg i,.kd-lg i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
</style>"""
