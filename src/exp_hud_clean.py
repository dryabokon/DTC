"""Remove the HUD (range scale, numbers, labels, pop-up windows) from videos: a clean copy of a folder of the video store.

    python src/exp_hud_clean.py                              videos/full_truncated -> videos/full_truncated_clean
    python src/exp_hud_clean.py --src A --dst B --only 04 15 --procs 8

Why: the small-object tracker sat on HUD glyphs (bench 0024: 13 % of all target frames); a clean copy shows what the HUD
costs without touching a tracker. The ground truth files are copied as they are: same frames, same boxes.

What is HUD here: thin bright or dark strokes that keep their place AND their brightness in the image for >= 1 s while
the scene behind them does not stand still. It is found per half-second block, not per video, because HUD elements come
and go (a pop-up window, a label that is switched on for some seconds):

  1. detail = max(white top-hat, black top-hat) of the grey frame; per block of BLOCK frames a pixel is a 'still stroke'
     when min(detail) > THR and max(grey) - min(grey) <= RANGE. The target (ground truth box + margin) never counts.
  2. the scene's travel is measured over stretches of 0.5 .. 16 s (phase correlation of the frames without those
     strokes, believed only when the shift really explains the second frame). A still stroke is HUD when the scene
     travelled >= TRAVEL px while it stood: scenery moves with the scene, a glyph does not.
     On a flat sky the travel is unknown; there a text-like group of still strokes (>= 120 px, >= 16 px wide, 1 s) is HUD.
     A stroke over a still textured scene that never saw the scene move is left alone (it may be scenery).
  3. the mask of a frame = HUD of its block and of the blocks +-SPAN around (digits change, elements fade in), grown by
     GROW px, closed and with its holes filled (a pop-up window is erased whole, not only its outline).
  4. the number cut by the right edge of the frame slides up and down and is not still while it moves: in the edge
     strip where the video had HUD, a number-sized group of strokes cut by the edge is erased in every frame.
  5. the masked pixels are inpainted (cv2.INPAINT_TELEA); the ground truth box itself is never touched.

Output: <dst>/<name>.mp4 (H.264, crf 12, same size / fps / number of frames), <name>.gt.jsonl copied, and
runs/hud_clean/<dst name>/: <name>.json (what was erased and when), <name>.jpg (before / after / mask), summary.json."""
import os, sys, json, glob, shutil, argparse, subprocess
import numpy as np
import cv2

BLOCK, THR, RANGE, K = 12, 14, 28, 9
TRAVEL, COVER, SPAN, GROW, EDGE = 8, 0.02, 2, 3, 0.045
BASES = (1, 2, 4, 8, 16, 32)                   # blocks between the two frames that measure the scene's travel
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K, K))
# ----------------------------------------------------------------------------------------------------------------------
def detail(g):
    return np.maximum(cv2.morphologyEx(g, cv2.MORPH_TOPHAT, KER), cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, KER))
# ----------------------------------------------------------------------------------------------------------------------
def gt_boxes(path):
    d = {}
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                if r.get('box'): d[int(r['frame'])] = r['box']
    return d
# ----------------------------------------------------------------------------------------------------------------------
def prepared(g, strokes):
    """the frame for measuring the scene's shift: strokes blurred away, half size"""
    g = np.where(strokes, cv2.medianBlur(g, 2 * K + 1), g)
    return cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
# ----------------------------------------------------------------------------------------------------------------------
def scene_shift(a, b):
    """How far the scene moved between two prepared frames -> (dx, dy) in px of the full frame, flat: no texture to tell"""
    out = (a, b)
    if float(np.std(out[0] - cv2.GaussianBlur(out[0], (0, 0), 6))) < 1.5: return 0.0, 0.0, True
    (dx, dy), resp = cv2.phaseCorrelate(out[0], out[1], cv2.createHanningWindow(out[0].shape[::-1], cv2.CV_32F))
    # believe the shift only when moving the first frame by it really explains the second one (a wrong peak on a still or
    # chaotic scene would 'confirm' scenery as HUD)
    h, w = out[0].shape; m = int(min(max(abs(dx), abs(dy)) + 4, min(h, w) // 3))
    if np.hypot(dx, dy) < 1.0: return 0.0, 0.0, False
    moved = cv2.warpAffine(out[0], np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    e1 = float(np.abs(moved - out[1])[m:h - m, m:w - m].mean()); e0 = float(np.abs(out[0] - out[1])[m:h - m, m:w - m].mean())
    if e1 > 0.7 * e0: return 0.0, 0.0, False
    return 2 * float(dx), 2 * float(dy), False
# ----------------------------------------------------------------------------------------------------------------------
def analyse(video, gt):
    """-> hud (blocks x H x W bool), edge strips, per block info, number of frames"""
    cap = cv2.VideoCapture(video); still = []; firsts = []
    dmin = gmin = gmax = None; n = 0; i = 0
    def close():
        still.append((dmin > THR) & ((gmax.astype(np.int16) - gmin) <= RANGE))
    while True:
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); dt = detail(g)
        b = gt.get(i)
        if b: dt[max(int(b[1]) - 12, 0):int(b[3]) + 13, max(int(b[0]) - 12, 0):int(b[2]) + 13] = 0
        if n == 0: dmin, gmin, gmax = dt, g.copy(), g.copy(); firsts.append(g)
        else: dmin = np.minimum(dmin, dt); gmin = np.minimum(gmin, g); gmax = np.maximum(gmax, g)
        n += 1; i += 1
        if n == BLOCK: close(); n = 0
    if n >= BLOCK // 2: close()
    frames = i; S = np.array(still); nb = len(S); firsts = firsts[:nb]; H, W = S.shape[1:]
    # a stroke is HUD when it stood still over a stretch of blocks during which the scene travelled >= TRAVEL px;
    # stretches of 0.5 .. 16 s: a slow drift adds up only over a long one
    five = np.ones((5, 5), np.uint8); pre = [prepared(firsts[b], cv2.dilate(S[b].astype(np.uint8), five) > 0) for b in range(nb)]
    info = []; travel = {}
    for b in range(nb):
        best = 0.0; flat = True
        for L in BASES:
            if b + L < nb:
                dx, dy, fl = scene_shift(pre[b], pre[b + L]); travel[(L, b)] = float(np.hypot(dx, dy)); best = max(best, travel[(L, b)])
                if L == 1: flat = fl
        if b + 1 >= nb: flat = info[-1]['flat'] if info else True
        info.append({'shift': round(travel.get((1, b), 0.0), 1), 'travel': round(best, 1), 'flat': bool(flat), 'cover': round(float(S[b].mean()), 4)})
    hud = np.zeros_like(S); run = np.zeros((H, W), np.uint16)
    for e in range(nb):
        run = np.where(S[e], run + 1, 0).astype(np.uint16)
        for L in BASES:
            # still in the block before AND after the travel: a jerk between two blocks must not confirm scenery
            if travel.get((L, e - L), 0.0) >= TRAVEL: hud[e] |= run >= L + 1
    for b in range(nb - 2, -1, -1): hud[b] |= S[b] & hud[b + 1]        # the whole life of a confirmed stroke
    for b in range(1, nb): hud[b] |= S[b] & hud[b - 1]
    # flat sky: the scene's travel is unknown; there a text-like group of strokes that lasts 1 s is HUD
    for b in range(nb):
        if info[b]['flat']:
            p = (S[b] & ((S[b - 1] if b else False) | (S[b + 1] if b + 1 < nb else False)) & ~hud[b]).astype(np.uint8)
            if p.any():
                n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((7, 13), np.uint8)))
                keep = [k for k in range(1, n) if st[k][4] >= 120 and st[k][2] >= 16]
                if keep: hud[b] |= (p > 0) & np.isin(lab, keep)
    # HUD is small: a block where it would cover more than COVER of the frame is an explosion or a still textured scene
    # that slipped through - keep there only what the nearest sane block before or after also has
    cover = hud.reshape(nb, -1).mean(1); sane = [b for b in range(nb) if cover[b] <= COVER]; seven = np.ones((7, 7), np.uint8)
    for b in range(nb):
        if cover[b] > COVER:
            ref = np.zeros((H, W), np.uint8)
            for m in ([x for x in sane if x < b][-1:] + [x for x in sane if x > b][:1]): ref |= hud[m].astype(np.uint8)
            hud[b] &= cv2.dilate(ref, seven) > 0
    # the strip at the right edge where the number cut by the edge slides up and down
    e = max(int(W * EDGE), 16); ever = hud.any(0); strips = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ever[:, W - e:].astype(np.uint8), np.ones((31, 5), np.uint8)))
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if x + w == e and area >= 150: strips.append([int(W - e + x), int(max(y - 10, 0)), W, int(min(y + h + 10, H))])
    return hud, strips, info, frames
# ----------------------------------------------------------------------------------------------------------------------
def block_mask(hud, b):
    """the area to erase for the frames of block b"""
    m = hud[max(b - SPAN, 0):b + SPAN + 1].any(0).astype(np.uint8)
    if not m.any(): return m
    m = cv2.dilate(m, np.ones((2 * GROW + 1, 2 * GROW + 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 31), np.uint8))
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnt:
        x, y, w, h = cv2.boundingRect(c)
        if w * h <= 6000 and h <= 40: m[y:y + h, x:x + w] = 1    # a line of text: the whole box (changing digits are never still)
        else: cv2.drawContours(m, [c], -1, 1, -1)                # a window: its outline with the holes filled
    return m
# ----------------------------------------------------------------------------------------------------------------------
def clean(video, dst, gt, hud, strips, report_jpg=None):
    cap = cv2.VideoCapture(video); W, H = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 24
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (W, H), '-r', '%g' % fps, '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-g', '24', '-pix_fmt', 'yuv420p', dst]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    i = 0; cur = -1; base = None; masked = 0; area = 0; on_target = 0; samples = []; nb = len(hud); ker = np.ones((2 * GROW + 1, 2 * GROW + 1), np.uint8)
    pick = set(np.linspace(0, max(nb * BLOCK - 1, 0), 4).astype(int).tolist())
    while True:
        ok, im = cap.read()
        if not ok: break
        b = min(i // BLOCK, nb - 1)
        if b != cur: base = block_mask(hud, b); cur = b
        m = base
        if strips:
            dt = None; m = base.copy()
            for x0, y0, x1, y1 in strips:
                if dt is None: dt = detail(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
                n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((dt[y0:y1, x0:x1] > THR).astype(np.uint8), ker))
                for k in range(1, n):                        # only what is cut by the edge and has the size of a number
                    if st[k][0] + st[k][2] == x1 - x0 and 40 <= st[k][4] and st[k][3] <= 40: m[y0:y1, x0:x1] |= (lab == k).astype(np.uint8)
        box = gt.get(i)
        if box:
            y0, y1, x0, x1 = max(int(box[1]), 0), int(box[3]) + 1, max(int(box[0]), 0), int(box[2]) + 1
            if m[y0:y1, x0:x1].any():
                on_target += 1
                if m is base: m = base.copy()
                m[y0:y1, x0:x1] = 0
        out = im
        if m.any():
            out = cv2.inpaint(im, m, 3, cv2.INPAINT_TELEA); masked += 1; area += int(m.sum())
            out = np.where(m[..., None] > 0, cv2.GaussianBlur(out, (0, 0), 2.5), out)      # no sharp facets inside a filled area
        if i in pick and report_jpg:
            red = im.copy(); red[m > 0] = (0, 0, 255)
            cv2.putText(red, 'f%d: source | clean | erased' % i, (8, 22), 0, 0.6, (0, 255, 255), 2)
            samples.append(np.hstack([im, out, red]))
        ff.stdin.write(out.tobytes()); i += 1
    ff.stdin.close(); ff.wait()
    if report_jpg and samples:
        sheet = np.vstack(samples); s = min(1.0, 2400 / sheet.shape[1])
        cv2.imwrite(report_jpg, cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {'frames': i, 'frames_cleaned': masked, 'mean_area_px': round(area / max(masked, 1)), 'frames_hud_on_target': on_target}
# ----------------------------------------------------------------------------------------------------------------------
def elements(hud):
    """the HUD elements of a video: connected areas of everything ever erased, with the time they were on"""
    ever = cv2.dilate(hud.any(0).astype(np.uint8), np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ever); out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        on = hud[:, y:y + h, x:x + w][:, lab[y:y + h, x:x + w] == k].any(1)
        if on.sum() < 2: continue
        runs = []; b = 0
        while b < len(on):
            if on[b]:
                e = b
                while e + 1 < len(on) and on[e + 1]: e += 1
                runs.append([b * BLOCK, (e + 1) * BLOCK]); b = e
            b += 1
        out.append({'box': [int(x), int(y), int(x + w), int(y + h)], 'on_share': round(float(on.mean()), 3), 'on_frames': runs[:20], 'runs': len(runs)})
    return sorted(out, key=lambda r: -r['on_share'])
# ----------------------------------------------------------------------------------------------------------------------
def one(job):
    src, dst, rep, name = job
    video = os.path.join(src, name + '.mp4'); gtp = os.path.join(src, name + '.gt.jsonl'); gt = gt_boxes(gtp)
    hud, strips, info, frames = analyse(video, gt)
    r = clean(video, os.path.join(dst, name + '.mp4'), gt, hud, strips, os.path.join(rep, name + '.jpg'))
    for f in glob.glob(os.path.join(glob.escape(src), name + '.gt.*')): shutil.copy2(f, dst)
    cap = cv2.VideoCapture(os.path.join(dst, name + '.mp4')); n = 0
    while cap.grab(): n += 1
    r.update({'name': name, 'frames_out': n, 'same_length': n == r['frames'] == frames, 'flat_blocks': round(float(np.mean([x['flat'] for x in info])), 3),
              'edge_strips': strips, 'elements': elements(hud)})
    json.dump({**r, 'blocks': info}, open(os.path.join(rep, name + '.json'), 'w'), indent=1)
    return r
# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default='videos/full_truncated'); ap.add_argument('--dst', default=None)
    ap.add_argument('--only', nargs='*'); ap.add_argument('--procs', type=int, default=max((os.cpu_count() or 4) - 2, 1))
    a = ap.parse_args()
    src = os.path.join(REPO, a.src); dst = os.path.join(REPO, a.dst or a.src.rstrip('/\\') + '_clean')
    if os.path.abspath(src) == os.path.abspath(dst): sys.exit('the source folder is never overwritten')
    rep = os.path.join(REPO, 'runs', 'hud_clean', os.path.basename(dst))
    os.makedirs(dst, exist_ok=True); os.makedirs(rep, exist_ok=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(glob.escape(src), '*.mp4')))
    if a.only: names = [n for n in names if n in a.only]
    jobs = [(src, dst, rep, n) for n in names]; res = []
    if a.procs > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(min(a.procs, len(jobs))) as pool:
            for r in pool.imap_unordered(one, jobs): res.append(r); show(r)
    else:
        for j in jobs: res.append(one(j)); show(res[-1])
    res.sort(key=lambda r: r['name'])
    json.dump(res, open(os.path.join(rep, 'summary.json'), 'w'), indent=1)
    print('done: %d videos -> %s, report %s' % (len(res), dst, rep))
# ----------------------------------------------------------------------------------------------------------------------
def show(r):
    print('%s frames %d%s cleaned %d (%.0f%%) area %d px, HUD on the target %d frames, flat sky %.0f%% of blocks, elements %d, edge strips %d'
          % (r['name'], r['frames'], '' if r['same_length'] else ' LENGTH DIFFERS (%d)' % r['frames_out'], r['frames_cleaned'],
             100 * r['frames_cleaned'] / max(r['frames'], 1), r['mean_area_px'], r['frames_hud_on_target'], 100 * r['flat_blocks'],
             len(r['elements']), len(r['edge_strips'])), flush=True)
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    main()
