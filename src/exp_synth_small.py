# Synthetic one-object videos for the click-to-track (SOT) tests: a small bright blob (~10 px box, like videos/small/*)
# flies and circles over a dark cloudy sky, then the picture is replaced by pure noise (signal loss), then the blob
# flies on from where it would be by then. False candidates (bright blobs of the same size) are present the whole time.
# Output: videos/synth/<name>.mp4 (H.264 via ffmpeg) + <name>.gt.jsonl (exact boxes; 'absent' during the noise).
#
#   python src/exp_synth_small.py            -> all three scenes
#   python src/exp_synth_small.py --seconds 10 --only 1
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

W, H, FPS = 640, 480, 24
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'videos', 'synth')


# ----------------------------------------------------------------------------------------------------------------------
def cloud_texture(rng, w, h, base=55, contrast=12):
    """Low-frequency 'sky with clouds': a few octaves of blurred noise; larger than the frame so it can drift."""
    acc = np.zeros((h, w), np.float32)
    for k, amp in ((96, 1.0), (40, 0.5), (14, 0.2)):
        n = rng.standard_normal((h // k + 3, w // k + 3)).astype(np.float32)
        acc += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    acc = (acc - acc.mean()) / (acc.std() + 1e-6)
    return base + contrast * acc


# ----------------------------------------------------------------------------------------------------------------------
def draw_blob(img, cx, cy, sigma, peak, halo=0.35):
    """Bright core with a faint dark ring (as the sharpened IR blobs in videos/small): DoG stamped at a sub-pixel position."""
    r = int(np.ceil(sigma * 5)) + 2
    x0, y0 = int(cx) - r, int(cy) - r
    xs, ys = np.meshgrid(np.arange(x0, x0 + 2 * r + 1) - cx, np.arange(y0, y0 + 2 * r + 1) - cy)
    d2 = xs ** 2 + ys ** 2
    s2 = sigma * 2.2
    stamp = peak * (np.exp(-d2 / (2 * sigma ** 2)) - halo * np.exp(-d2 / (2 * s2 ** 2)))
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + 2 * r + 1, img.shape[1]), min(y0 + 2 * r + 1, img.shape[0])
    if ax0 >= ax1 or ay0 >= ay1:
        return
    img[ay0:ay1, ax0:ax1] += stamp[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]


# ----------------------------------------------------------------------------------------------------------------------
def smooth_walk(rng, n, scale, smooth):
    """1-D random walk, low-passed: slow irregular wander for trajectories, size and brightness."""
    v = np.cumsum(rng.standard_normal(n + 4 * smooth))
    v = np.convolve(v, np.ones(smooth) / smooth, mode='same')[2 * smooth:2 * smooth + n]
    v -= v.mean()
    return scale * v / (np.abs(v).max() + 1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def target_path(rng, n, style):
    """Circling flight: orbit(s) + slow drift (+ irregular wander for 'erratic'). Kept inside the frame with a margin."""
    t = np.arange(n) / FPS
    if style == 'circles':
        R, per = 130, 7.0
        x = 320 + R * np.cos(2 * np.pi * t / per) + smooth_walk(rng, n, 90, 200)
        y = 240 + 0.7 * R * np.sin(2 * np.pi * t / per) + smooth_walk(rng, n, 50, 200)
    elif style == 'eight':
        R, per = 200, 10.0
        x = 320 + R * np.sin(2 * np.pi * t / per) + smooth_walk(rng, n, 40, 150)
        y = 240 + 110 * np.sin(4 * np.pi * t / per) + smooth_walk(rng, n, 40, 150)
    else:  # erratic: changing orbit radius and speed + wander
        phase = np.cumsum(2 * np.pi / FPS / (5.0 + 2.5 * np.sin(2 * np.pi * t / 23)))
        R = 90 + smooth_walk(rng, n, 60, 120)
        x = 320 + R * np.cos(phase) + smooth_walk(rng, n, 120, 90)
        y = 240 + 0.8 * R * np.sin(phase) + smooth_walk(rng, n, 80, 90)
    return np.clip(x, 25, W - 25), np.clip(y, 25, H - 25)


# ----------------------------------------------------------------------------------------------------------------------
def make_distractors(rng, n, count, tx, ty):
    """False candidates, each a list of (x, y, sigma, peak) or None per frame. Kinds: static hot spot, slow drifter,
    blinker, crosser (passes close to the target at a random moment), dim wide blob, fast streaker."""
    kinds = ['static', 'drifter', 'blinker', 'crosser', 'dim', 'streaker']
    out = []
    t = np.arange(n)
    for k in range(count):
        kind = kinds[k % len(kinds)]
        x0, y0 = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
        sigma = rng.uniform(1.9, 2.9)
        peak = rng.uniform(120, 200)
        if kind == 'static':
            x, y = np.full(n, x0) + 0.3 * rng.standard_normal(n), np.full(n, y0) + 0.3 * rng.standard_normal(n)
            on = np.ones(n, bool)
        elif kind == 'drifter':
            v = rng.uniform(0.2, 0.8, 2) * rng.choice([-1, 1], 2)
            x = 30 + np.abs(((x0 + v[0] * t) - 30) % (2 * (W - 60)) - (W - 60))                             # bounce
            y = 30 + np.abs(((y0 + v[1] * t) - 30) % (2 * (H - 60)) - (H - 60))
            on = np.ones(n, bool)
        elif kind == 'blinker':
            x, y = np.full(n, x0), np.full(n, y0)
            per = int(rng.uniform(0.6, 2.0) * FPS)
            on = (t % per) < per // 2
        elif kind == 'crosser':
            tc = int(rng.uniform(0.1, 0.9) * n)                       # when it meets the target
            v = rng.uniform(1.5, 3.0) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
            x, y = tx[tc] + v[0] * (t - tc) + 8, ty[tc] + v[1] * (t - tc) + 8
            on = (x > -20) & (x < W + 20) & (y > -20) & (y < H + 20)
        elif kind == 'dim':
            x = x0 + smooth_walk(rng, n, 40, 150)
            y = y0 + smooth_walk(rng, n, 30, 150)
            sigma, peak = rng.uniform(3.5, 5.0), rng.uniform(40, 70)
            on = np.ones(n, bool)
        else:  # streaker: appears, crosses the frame fast, gone, again later
            x, y, on = np.zeros(n), np.zeros(n), np.zeros(n, bool)
            i = int(rng.uniform(0, 4) * FPS)
            while i < n:
                dur = int(rng.uniform(1.0, 2.5) * FPS)
                a, b = rng.uniform([0, 0], [W, H]), rng.uniform([0, 0], [W, H])
                s = np.linspace(0, 1, dur)[:min(dur, n - i)]
                x[i:i + len(s)], y[i:i + len(s)] = a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s
                on[i:i + len(s)] = True
                i += dur + int(rng.uniform(3, 8) * FPS)
        pk = peak * (1 + 0.15 * smooth_walk(rng, n, 1, 30))
        out.append((kind, [(x[i], y[i], sigma, pk[i]) if on[i] else None for i in range(n)]))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def make_crossers(rng, n, tx, ty, t_sigma, t_peak, n1, n2, every_s=2.5):
    """Re-identification stress: look-alikes (size / brightness of the target at that moment) that pass right through
    the target's position (0..4 px) every ~every_s seconds of flight, and three traps at the scene's return after the
    noise: a crosser exactly at the return, a 'ghost' parked where the target was last seen before the loss, and a
    'twin' that flies beside the target for ~2 s and then turns away. Returns distractors + a list of events."""
    t = np.arange(n)
    out, events = [], []

    def blob_like(tc):
        return t_sigma[tc] + rng.uniform(-0.2, 0.2), t_peak[tc] + rng.uniform(-15, 15)

    def crosser(tc, kind):
        a, sp, off = rng.uniform(0, 2 * np.pi), rng.uniform(1.2, 3.0), rng.uniform(0, 4) * rng.choice([-1, 1], 2)
        x, y = tx[tc] + off[0] + sp * np.cos(a) * (t - tc), ty[tc] + off[1] + sp * np.sin(a) * (t - tc)
        on = (x > -20) & (x < W + 20) & (y > -20) & (y < H + 20) & (np.abs(t - tc) < 6 * FPS)
        s, p = blob_like(tc)
        out.append((kind, [(x[i], y[i], s, p) if on[i] else None for i in range(n)]))
        events.append({'frame': int(tc), 'kind': kind, 'x': round(float(tx[tc]), 1), 'y': round(float(ty[tc]), 1)})

    back = n1 + n2
    flight = [f for f in range(int(1.5 * FPS), n, int(every_s * FPS)) if not (n1 - FPS < f < back + FPS)]
    for tc in flight:
        crosser(min(tc + int(rng.integers(-12, 12)), n - 1), 'crosser')
    crosser(back + 2, 'crosser@return')
    crosser(back + 14, 'crosser@return')

    gx, gy = tx[n1 - 1], ty[n1 - 1]                                        # last seen before the loss
    s, p = blob_like(n1 - 1)
    ghost = [(gx + 3 * np.sin(i / 9), gy + 3 * np.cos(i / 11), s, p) if back <= i < back + 5 * FPS else None for i in range(n)]
    out.append(('ghost@last_seen', ghost))
    events.append({'frame': back, 'kind': 'ghost@last_seen', 'x': round(float(gx), 1), 'y': round(float(gy), 1)})

    s, p = blob_like(back)
    side = rng.uniform(0, 2 * np.pi)
    dx, dy = 16 * np.cos(side), 16 * np.sin(side)                         # beside the target...
    turn = back + 2 * FPS
    twin = []
    for i in range(n):
        if back <= i < turn:
            twin.append((tx[i] + dx, ty[i] + dy, s, p))
        elif turn <= i < turn + 4 * FPS:                                   # ...then turns away and keeps flying
            k = i - turn + 1
            twin.append((tx[turn] + dx + (tx[turn] - tx[turn - 1]) * k + np.sign(dx) * 1.5 * k,
                         ty[turn] + dy + (ty[turn] - ty[turn - 1]) * k + np.sign(dy) * 1.5 * k, s, p))
        else:
            twin.append(None)
    out.append(('twin@return', twin))
    events.append({'frame': back, 'kind': 'twin@return', 'x': round(float(tx[back]), 1), 'y': round(float(ty[back]), 1)})
    return out, sorted(events, key=lambda e: e['frame'])


# ----------------------------------------------------------------------------------------------------------------------
def render(name, seed, style, n_distractors, seconds=(20, 5, 20), crossings=False):
    rng = np.random.default_rng(seed)
    n1, n2, n3 = (int(s * FPS) for s in seconds)
    n = n1 + n2 + n3
    tx, ty = target_path(rng, n, style)                        # the target keeps flying during the noise
    t_sigma = 2.4 + 0.35 * smooth_walk(rng, n, 1, 60)          # ~2.05..2.75 px -> box ~9..12 px
    t_peak = 170 + 30 * smooth_walk(rng, n, 1, 80)
    distractors = make_distractors(rng, n, n_distractors, tx, ty)
    sky = cloud_texture(rng, W + 400, H + 300, base=rng.uniform(45, 70))
    pan = np.stack([200 + smooth_walk(rng, n, 180, 400), 150 + smooth_walk(rng, n, 130, 400)], 1)
    events = []
    if crossings:                                              # own rng: scenes 1-3 stay bit-identical
        extra, events = make_crossers(np.random.default_rng(seed + 1000), n, tx, ty, t_sigma, t_peak, n1, n2)
        distractors += extra

    os.makedirs(ROOT, exist_ok=True)
    mp4, gt = os.path.join(ROOT, name + '.mp4'), os.path.join(ROOT, name + '.gt.jsonl')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'medium',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4], stdin=subprocess.PIPE)
    rows, objs = [], []                                        # objs: every blob per frame (id 0 = target) for failure analysis
    for i in range(n):
        if n1 <= i < n1 + n2:                                  # signal loss: snow, a few rolling bands, no object
            f = rng.uniform(0, 255, (H, W)).astype(np.float32)
            f = cv2.GaussianBlur(f, (0, 0), 0.7)
            band = (np.arange(H) + 7 * i) % 120 < 6
            f[band] = 0.5 * f[band] + 100
            rows.append({'frame': i, 'box': None, 'src': 'absent'})
            objs.append({'frame': i, 'objs': []})
        else:
            px, py = pan[i]
            f = sky[int(py):int(py) + H, int(px):int(px) + W].copy()
            here = [[0, 'target', round(float(tx[i]), 2), round(float(ty[i]), 2)]]
            for k, (kind, track) in enumerate(distractors, 1):
                if track[i] is not None:
                    draw_blob(f, *track[i])
                    here.append([k, kind, round(float(track[i][0]), 2), round(float(track[i][1]), 2)])
            objs.append({'frame': i, 'objs': here})
            s = t_sigma[i]
            draw_blob(f, tx[i], ty[i], s, t_peak[i])
            f = cv2.GaussianBlur(f, (0, 0), 0.6)
            f += rng.normal(0, 3.5, f.shape).astype(np.float32)
            hw = round(2.2 * s, 1)                             # core visibly above the sky (~1/10 of the peak)
            rows.append({'frame': i, 'box': [round(tx[i] - hw, 1), round(ty[i] - hw, 1), round(tx[i] + hw, 1), round(ty[i] + hw, 1)],
                         'src': 'manual'})
        ff.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    with open(gt, 'w', encoding='utf-8', newline='\n') as fo:
        fo.write('\n'.join(json.dumps(r) for r in rows) + '\n')
    with open(os.path.join(ROOT, name + '.objects.jsonl'), 'w', encoding='utf-8', newline='\n') as fo:
        fo.write('\n'.join(json.dumps(r) for r in objs) + '\n')
    if events:
        with open(os.path.join(ROOT, name + '.events.json'), 'w', encoding='utf-8', newline='\n') as fo:
            json.dump(events, fo, indent=0)
        print('  events:', ', '.join(f"{e['frame']}:{e['kind']}" for e in events))
    print(f'{mp4}: {n} frames, {n / FPS:.0f} s, noise {n1}..{n1 + n2 - 1}, distractors: {", ".join(k for k, _ in distractors)}')


# ----------------------------------------------------------------------------------------------------------------------
SCENES = [('synth_small_01_circles', 1, 'circles', 3),
          ('synth_small_02_eight', 2, 'eight', 6),
          ('synth_small_03_erratic', 3, 'erratic', 10),
          ('synth_small_04_crossings', 4, 'circles', 5, True)]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, default=0, help='1..4: render one scene')
    ap.add_argument('--seconds', type=float, nargs=3, default=(20, 5, 20), help='flight, noise, flight')
    a = ap.parse_args()
    for k, (name, seed, style, nd, *cross) in enumerate(SCENES, 1):
        if not a.only or a.only == k:
            render(name, seed, style, nd, a.seconds, *cross)
