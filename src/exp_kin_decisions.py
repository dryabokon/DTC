"""The data set of KIN's decisions: every candidate at every decision moment, its features and the truth.

    python src/exp_kin_decisions.py collect [--model KIN8] [--folder full_truncated_clean] [--out runs/kin_decisions/NNNN]
    python src/exp_kin_decisions.py report  runs/kin_decisions/NNNN          -> report.html next to decisions.csv

Why: nine KIN versions changed the rules of "keep the track / switch / pick a candidate up" without a table of those
decisions to look at. Here the tracker runs as in the benchmark (from the first labelled frame, exact click) and every STEP
frames one EVENT is written: the tracker's state and every candidate it has, one row per candidate.

    state      track: the tracker follows a track (the row with is_current = 1)   lost: it has no target
    candidate  a confirmed track (>= MIN_OBS updates, seen in this frame) + the current track even while it coasts
    label      1 = the candidate is on the target (its centre inside the ground-truth box + 2 px)

The three decisions read from the table:
    hold      rows is_current = 1: is the track we follow still the target?
    switch    events in state track: the best other candidate against the current one
    acquire   events in state lost: take a candidate or wait (target_present = 0: no candidate is the target)

Features compare the candidate with a REFERENCE of the target; three references, prefix of the column:
    s_  self: the tracker's own target track at least REF_AGE frames ago (what a real tracker has; may be a wrong object)
    o_  oracle: the track that truly was on the target at least REF_AGE frames ago (the ceiling)
    c_  click: the target at the click (brightness, blob size, patch only)
  d_amp, d_size  |log ratio| of peak strength and of blob diameter      d_speed, d_turn  |difference| of Track.motion()
  d_v            |velocity difference|, px / frame                       ncc  best normalised correlation of the reference
  d_pos          distance from where the reference would be now, in target sizes        patch around the candidate (1 = same)
  age            frames between the reference and now

Not in git: the output (runs/). Laptop numbers; the tracker's frame times are not measured here."""
import os, sys, json, csv, glob, argparse, collections
import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP, REF_AGE, NEAR, PAD = 6, 24, 3.0, 64
HITS = ('00', '03', '04', '05', '06', '07', '08', '09', '10', '11', '13', '15', '16', '17', '20', '21', '24')   # the videos of the preset 'hits'
FEATS = ('d_speed', 'd_turn', 'd_v', 'd_amp', 'd_size', 'ncc', 'd_pos', 'age')
COLS = (['video', 'frame', 'event', 'state', 'is_current', 'label', 'n_cand', 'target_present', 'target_visible_tracks', 'side', 'since_click',
         'since_on_target', 'near_others', 'alike_near', 'track_id', 'x', 'y', 'hits', 'miss', 'amp', 'size', 'speed', 'turn', 'dist_to_gt']
        + ['%s_%s' % (r, f) for r in 'so' for f in FEATS] + ['c_d_amp', 'c_d_size', 'c_ncc'])
# ----------------------------------------------------------------------------------------------------------------------
def patch_at(g, x, y, w, h):
    x0, y0 = int(round(x - w / 2)) - 3, int(round(y - h / 2)) - 3; x1, y1 = x0 + int(round(w)) + 6, y0 + int(round(h)) + 6
    H, W = g.shape
    return g[y0:y1, x0:x1].copy() if x0 >= 0 and y0 >= 0 and x1 < W and y1 < H and x1 - x0 >= 8 and y1 - y0 >= 8 else None
# ----------------------------------------------------------------------------------------------------------------------
def ncc(pad, patch, x, y, s=4):
    """best normalised correlation of `patch` within +-s px of (x, y); pad = the frame with a PAD px replicated border"""
    if patch is None: return np.nan
    ph, pw = patch.shape
    if ph > 2 * PAD or pw > 2 * PAD: return np.nan
    rx, ry = int(round(x)) + PAD, int(round(y)) + PAD
    reg = pad[max(ry - ph // 2 - s, 0):ry + ph - ph // 2 + s, max(rx - pw // 2 - s, 0):rx + pw - pw // 2 + s]
    if reg.shape[0] < ph or reg.shape[1] < pw: return np.nan
    return float(cv2.matchTemplate(reg, patch, cv2.TM_CCOEFF_NORMED).max())
# ----------------------------------------------------------------------------------------------------------------------
def one(job):
    import utils_tracker_kin as K
    folder, v, model = job
    stem = os.path.join(REPO, 'videos', folder, v)
    gt = {r['frame']: r.get('box') for r in map(json.loads, open(stem + '.gt.jsonl', encoding='utf-8'))}
    frames = sorted(f for f, b in gt.items() if b); first, last = frames[0], frames[-1]
    cap = cv2.VideoCapture(stem + '.mp4'); cap.set(1, first); fps = cap.get(5); ok, fr = cap.read()
    box0 = [int(round(x)) for x in gt[first]]
    T = K.Kin(model, fps=fps); T.start(fr, box0)
    w0, h0 = box0[2] - box0[0], box0[3] - box0[1]
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); gf = g.astype(np.float32); bgr = cv2.blur(gf, (31, 31))
    t0 = T.tracks.get(T.target)
    click = {'amp': float(t0.amp) if t0 else np.nan, 'size': float(K.blob_size(gf, bgr, *t0.pos)) if t0 else np.nan,
             'patch': patch_at(g, (box0[0] + box0[2]) / 2, (box0[1] + box0[3]) / 2, w0, h0)}
    selfs, orcs = collections.deque(maxlen=400), collections.deque(maxlen=400)     # reference snapshots, newest last
    rows = []; i = first; ev = 0; last_on = first
    while i < last:
        ok, fr = cap.read(); i += 1
        if not ok: break
        T.update(fr); box = gt.get(i)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); gf = g.astype(np.float32); bgr = [None]
        def feats(t):
            if bgr[0] is None: bgr[0] = cv2.blur(gf, (31, 31))
            m = t.motion(last=24)
            return {'id': t.id, 'x': float(t.pos[0]), 'y': float(t.pos[1]), 'vx': float(t.x[2]), 'vy': float(t.x[3]), 'amp': float(t.amp),
                    'hits': int(t.hits), 'miss': int(t.miss), 'size': float(K.blob_size(gf, bgr[0], *t.pos)),
                    'speed': m[0] if m else np.nan, 'turn': m[1] if m else np.nan}
        cur = T.tracks.get(T.target) if T.state == 'track' else None
        cands = [t for t in T.tracks.values() if t.hits >= K.MIN_OBS and t.miss == 0]
        if cur is not None and cur not in cands: cands.append(cur)
        on = (lambda t: box[0] - 2 <= t.pos[0] <= box[2] + 2 and box[1] - 2 <= t.pos[1] <= box[3] + 2) if box else (lambda t: False)
        # reference snapshots: what the tracker follows, and what truly is on the target
        if cur is not None:
            f = feats(cur); selfs.append({**f, 'frame': i, 'patch': patch_at(g, f['x'], f['y'], w0, h0)})
        if box:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; w, h = box[2] - box[0], box[3] - box[1]
            ins = [t for t in cands if on(t)]
            if ins:
                tr = min(ins, key=lambda t: np.hypot(t.pos[0] - cx, t.pos[1] - cy)); f = feats(tr)
                orcs.append({**f, 'frame': i, 'patch': patch_at(g, cx, cy, w, h)})
            if cur is not None and on(cur): last_on = i
        if not box or (i - first) % STEP or not cands: continue
        ref = {}
        for name, dq in (('s', selfs), ('o', orcs)):
            ref[name] = next((r for r in reversed(dq) if r['frame'] <= i - REF_AGE), None)
        pad = cv2.copyMakeBorder(g, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE); side = float(max(w, h)); ev += 1
        F = [feats(t) for t in cands]; L = [int(on(t)) for t in cands]
        for t, f, lab in zip(cands, F, L):
            others = [o for o in F if o is not f and np.hypot(o['x'] - f['x'], o['y'] - f['y']) <= NEAR * side]
            alike = sum(abs(np.log(max(o['amp'], 1e-3) / max(f['amp'], 1e-3))) < np.log(1.3) for o in others)
            row = {'video': v, 'frame': i, 'event': '%s_%05d' % (v, i), 'state': T.state if T.state == 'track' else 'lost', 'is_current': int(t is cur),
                   'label': lab, 'n_cand': len(cands), 'target_present': int(any(L)), 'target_visible_tracks': sum(L), 'side': round(side, 1),
                   'since_click': i - first, 'since_on_target': i - last_on, 'near_others': len(others), 'alike_near': int(alike),
                   'track_id': f['id'], 'x': round(f['x'], 1), 'y': round(f['y'], 1), 'hits': f['hits'], 'miss': f['miss'], 'amp': round(f['amp'], 2),
                   'size': f['size'], 'speed': f['speed'], 'turn': f['turn'], 'dist_to_gt': round(float(np.hypot(f['x'] - cx, f['y'] - cy)), 1)}
            for name, r in ref.items():
                if r is None: continue
                age = i - r['frame']
                row.update({name + '_d_speed': abs(f['speed'] - r['speed']), name + '_d_turn': abs(f['turn'] - r['turn']),
                            name + '_d_v': float(np.hypot(f['vx'] - r['vx'], f['vy'] - r['vy'])),
                            name + '_d_amp': abs(float(np.log(max(f['amp'], 1e-3) / max(r['amp'], 1e-3)))),
                            name + '_d_size': abs(float(np.log(f['size'] / r['size']))) if np.isfinite(f['size']) and np.isfinite(r['size']) else np.nan,
                            name + '_ncc': ncc(pad, r['patch'], f['x'], f['y']),
                            name + '_d_pos': float(np.hypot(f['x'] - (r['x'] + r['vx'] * age), f['y'] - (r['y'] + r['vy'] * age)) / side), name + '_age': age})
            row.update({'c_d_amp': abs(float(np.log(max(f['amp'], 1e-3) / max(click['amp'], 1e-3)))) if np.isfinite(click['amp']) and click['amp'] > 0 else np.nan,
                        'c_d_size': abs(float(np.log(f['size'] / click['size']))) if np.isfinite(f['size']) and np.isfinite(click['size']) else np.nan,
                        'c_ncc': ncc(pad, click['patch'], f['x'], f['y'])})
            rows.append(row)
    print('%s: %d events, %d rows' % (v, ev, len(rows)), flush=True)
    return rows
# ----------------------------------------------------------------------------------------------------------------------
def collect(a):
    from multiprocessing import Pool
    out = a.out
    if not out:
        base = os.path.join(REPO, 'runs', 'kin_decisions'); os.makedirs(base, exist_ok=True)
        out = os.path.join(base, '%04d' % (max([int(d) for d in os.listdir(base) if d.isdigit()] + [0]) + 1))
    os.makedirs(out, exist_ok=True)
    names = a.videos or [n for n in HITS if os.path.exists(os.path.join(REPO, 'videos', a.folder, n + '.mp4'))]
    jobs = [(a.folder, n, a.model) for n in names]; n = 0
    with Pool(min(len(jobs), a.procs)) as pool, open(os.path.join(out, 'decisions.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, COLS, restval=''); wr.writeheader()
        for rows in pool.imap(one, jobs):
            for r in rows:
                wr.writerow({k: ('' if isinstance(x, float) and not np.isfinite(x) else (round(x, 4) if isinstance(x, float) else x)) for k, x in r.items()})
            n += len(rows)
    json.dump({'model': a.model, 'folder': a.folder, 'videos': names, 'step': STEP, 'ref_age': REF_AGE, 'rows': n},
              open(os.path.join(out, 'config.json'), 'w'), indent=1)
    print('done: %d rows -> %s' % (n, out))
# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect'); c.add_argument('--model', default='KIN8'); c.add_argument('--folder', default='full_truncated_clean')
    c.add_argument('--out'); c.add_argument('--videos', nargs='*'); c.add_argument('--procs', type=int, default=max((os.cpu_count() or 4) - 2, 1))
    r = sub.add_parser('report'); r.add_argument('dir')
    a = ap.parse_args()
    if a.cmd == 'collect': collect(a)
    else:
        import exp_kin_decisions_report
        exp_kin_decisions_report.build(a.dir)
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    sys.path.insert(0, os.path.join(REPO, 'src'))
    main()
