"""A copy of a store folder with the 'shakes' cut out: scene, shake, scene -> scene, scene (frames removed, labels renumbered).

    python src/exp_steady.py                      videos/full_truncated_clean -> videos/full_truncated_clean_steady
    python src/exp_steady.py --src A --dst B --only 04 20
    python src/exp_steady.py --plan src/configs/steady2.json      the cuts chosen by hand: {"dst": ..., "cut": {name: [first, last]},
                                                                  "drop": [names]}; every other video is copied as it is

Why: 63-64 % of the frames NCCM and KIN8 lose on the clean set begin at an interference or within 1.5 s after it (bench 0025,
runs/kin_eval/tools/shake_find.py). Cutting the shakes out shows what a tracker would gain if something told it "the signal
is bad now" - before such a detector is built into the pipeline. It does NOT remove the jump of the scene across the cut.

What is cut: a stretch inside the labelled part of the video where the operator could not label the target (the labels are
missing for SHORT frames or more) AND the image shows an event there (a broken frame, a camera jerk, a flash). The user's
observation (2026-11-28): scene, shake, scene - and the shake is where the labels stop. Checked on the 17 clean videos: 19 of
the 29 label gaps have such an event; the other 10 do not and are not shakes (07: the target fades in haze for 160 frames,
13: the hit, debris and smoke) - they stay, or the folder would also hide "the target is not visible".
A stretch with labels is never cut, whatever the image shows (explosions, debris and jerks the operator labelled through are
the scene). Image events (as shake_find.py): broken = correlation with the previous frame < 0.5 or fine noise > 3 x its
running median; jerk = the scene moves > 20 px in a frame; flash = mean brightness changes by > 25 grey levels.

--plan (2026-11-28, `videos/full_truncated_clean_steady2`): the user looked at every automatic cut (marked copies made by
runs/kin_eval/tools/steady_marked.py) and kept three - at most one cut per video, only a long loss of the labels that really
is a shake; cuts of 0.2-0.8 s are not worth it, six videos leave the set. Videos without a cut are copied byte for byte
(a re-encode alone moved single videos by up to 0.24 F1, journal E12).

Output: <dst>/<name>.mp4 (H.264, crf 12), <name>.gt.jsonl with the frames renumbered, runs/steady/<dst name>/summary.json
(every cut: old frames, length, the image event or none)."""
import os, sys, json, glob, shutil, argparse, subprocess, collections
import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT, JERK, MARGIN = 6, 20.0, 3
# ----------------------------------------------------------------------------------------------------------------------
def image_events(video):
    """per frame '' | 'broken' | 'jerk' | 'flash'"""
    cap = cv2.VideoCapture(video); prev = None; out = []; hist = collections.deque(maxlen=50)
    while True:
        ok, fr = cap.read()
        if not ok: break
        s = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        d = cv2.GaussianBlur(s, (0, 0), 0.6) - cv2.GaussianBlur(s, (0, 0), 2.5); noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) + 1e-3
        ref = float(np.median(hist)) if len(hist) >= 5 else noise; kind = ''
        if prev is not None:
            corr = float(np.corrcoef(prev.ravel(), s.ravel())[0, 1]) if prev.std() > 1e-3 and s.std() > 1e-3 else 0.0
            (dx, dy), resp = cv2.phaseCorrelate(prev, s, cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F))
            if corr < 0.5 or noise > 3 * ref: kind = 'broken'
            elif 4 * float(np.hypot(dx, dy)) > JERK and resp > 0.15: kind = 'jerk'
            elif abs(float(s.mean()) - float(prev.mean())) > 25: kind = 'flash'
        if kind != 'broken': hist.append(noise)
        out.append(kind); prev = s
    return out
# ----------------------------------------------------------------------------------------------------------------------
def cuts_of(labelled, events):
    """[(first, last, label gap length, image event or '')] - the stretches to remove"""
    fr = sorted(labelled); first, last = fr[0], fr[-1]; has = set(fr); out = []; i = first
    while i <= last:
        if i not in has:
            j = i
            while j <= last and j not in has: j += 1
            n = j - i; ev = collections.Counter(k for k in events[max(i - MARGIN, 0):j + MARGIN] if k)
            kind = ev.most_common(1)[0][0] if ev else ''
            if n >= SHORT and kind: out.append((i, j - 1, n, kind))
            i = j
        else: i += 1
    return out
# ----------------------------------------------------------------------------------------------------------------------
def one(job):
    src, dst, name, plan = job
    video = os.path.join(src, name + '.mp4'); gtp = os.path.join(src, name + '.gt.jsonl')
    recs = [json.loads(l) for l in open(gtp, encoding='utf-8') if l.strip()]
    labelled = [r['frame'] for r in recs if r.get('box')]
    if plan is not None:
        cuts = [(plan[0], plan[1], plan[1] - plan[0] + 1, 'by hand')] if plan else []
        if not cuts:                                                    # as it is: the same bytes, no re-encode
            shutil.copyfile(video, os.path.join(dst, name + '.mp4')); shutil.copyfile(gtp, os.path.join(dst, name + '.gt.jsonl'))
            n = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
            return {'name': name, 'frames': n, 'frames_out': n, 'ok': True, 'labelled': len(labelled), 'cuts': []}
    else:
        cuts = cuts_of(labelled, image_events(video)) if labelled else []
    drop = set(f for a, b, _, _ in cuts for f in range(a, b + 1))
    cap = cv2.VideoCapture(video); W, H = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 24
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H), '-r', '%g' % fps, '-i', '-',
                           '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-g', '24', '-pix_fmt', 'yuv420p', os.path.join(dst, name + '.mp4')],
                          stdin=subprocess.PIPE)
    new = {}; i = 0; k = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i not in drop:
            ff.stdin.write(fr.tobytes()); new[i] = k; k += 1
        i += 1
    ff.stdin.close(); ff.wait()
    with open(os.path.join(dst, name + '.gt.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        for r in recs:
            if r['frame'] in new: f.write(json.dumps({**r, 'frame': new[r['frame']]}, ensure_ascii=False) + '\n')
    c2 = cv2.VideoCapture(os.path.join(dst, name + '.mp4')); n = 0
    while c2.grab(): n += 1
    return {'name': name, 'frames': i, 'frames_out': n, 'ok': n == k, 'labelled': len(labelled),
            'cuts': [{'frames': [a, b], 'length': b - a + 1, 'image_event': kind or 'none', 'at_new_frame': new.get(a - 1, -1) + 1} for a, b, _, kind in cuts]}
# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default='videos/full_truncated_clean'); ap.add_argument('--dst'); ap.add_argument('--only', nargs='*')
    ap.add_argument('--procs', type=int, default=6); ap.add_argument('--plan')
    a = ap.parse_args()
    plan = json.load(open(os.path.join(REPO, a.plan), encoding='utf-8')) if a.plan else None
    src = os.path.join(REPO, a.src); dst = os.path.join(REPO, a.dst or (plan or {}).get('dst') or a.src.rstrip('/\\') + '_steady')
    if os.path.abspath(src) == os.path.abspath(dst): sys.exit('the source folder is never overwritten')
    rep = os.path.join(REPO, 'runs', 'steady', os.path.basename(dst)); os.makedirs(dst, exist_ok=True); os.makedirs(rep, exist_ok=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(glob.escape(src), '*.mp4')) if os.path.exists(p[:-4] + '.gt.jsonl'))
    if a.only: names = [n for n in names if n in a.only]
    if plan: names = [n for n in names if n not in plan.get('drop', [])]
    from multiprocessing import Pool
    res = []
    with Pool(min(a.procs, len(names))) as pool:
        for r in pool.imap(one, [(src, dst, n, (plan['cut'].get(n) or []) if plan else None) for n in names]):
            res.append(r)
            print('%s: %d -> %d frames%s, %d cut(s): %s' % (r['name'], r['frames'], r['frames_out'], '' if r['ok'] else ' LENGTH WRONG', len(r['cuts']),
                  ', '.join('%d-%d (%d, %s)' % (c['frames'][0], c['frames'][1], c['length'], c['image_event']) for c in r['cuts']) or '-'), flush=True)
    json.dump(res, open(os.path.join(rep, 'summary.json'), 'w'), indent=1)
    print('done: %d videos -> %s, %d cuts, %d frames removed; report %s' % (len(res), dst, sum(len(r['cuts']) for r in res),
          sum(c['length'] for r in res for c in r['cuts']), rep))
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    main()
