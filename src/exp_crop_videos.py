# Crop every video of a store folder (with its <name>.gt.jsonl) to the region of interest: the ITC videos carry a HUD
# (text, scales, icons) along the edges that the small-object detector takes for hundreds of bright blobs. The boxes are
# shifted into the crop and clipped; a box whose centre leaves the crop becomes 'absent'. Sources are only read.
#
#   python src/exp_crop_videos.py videos/full videos/full_truncated [--lr 0.05] [--tb 0.16]
import argparse
import glob
import json
import os
import subprocess

import cv2


# ----------------------------------------------------------------------------------------------------------------------
def crop_one(video, gt, dst_dir, lr, tb):
    v = cv2.VideoCapture(video)
    W, H = int(v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))
    v.release()
    x0, y0 = int(round(W * lr / 2)) * 2, int(round(H * tb / 2)) * 2          # even offsets and sizes (yuv420)
    w, h = (W - 2 * x0) // 2 * 2, (H - 2 * y0) // 2 * 2
    stem = os.path.splitext(os.path.basename(video))[0]
    out = os.path.join(dst_dir, stem + '.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', video, '-vf', f'crop={w}:{h}:{x0}:{y0}', '-an',
                    '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], check=True)
    rows, kept, lost = [], 0, 0
    for line in open(gt, encoding='utf-8'):
        r = json.loads(line)
        b = r.get('box')
        if b:
            cx, cy = (b[0] + b[2]) / 2 - x0, (b[1] + b[3]) / 2 - y0
            if 0 <= cx < w and 0 <= cy < h:
                r['box'] = [round(max(0.0, b[0] - x0), 1), round(max(0.0, b[1] - y0), 1),
                            round(min(float(w), b[2] - x0), 1), round(min(float(h), b[3] - y0), 1)]
                kept += 1
            else:
                r = {'frame': r['frame'], 'box': None, 'src': 'absent'}
                lost += 1
        rows.append(json.dumps(r, ensure_ascii=False))
    with open(os.path.join(dst_dir, stem + '.gt.jsonl'), 'w', encoding='utf-8', newline='\n') as fo:
        fo.write('\n'.join(rows) + '\n')
    return stem, (W, H), (w, h), kept, lost


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--lr', type=float, default=0.05, help='cut from the left and from the right (fraction of the width)')
    ap.add_argument('--tb', type=float, default=0.16, help='cut from the top and from the bottom (fraction of the height)')
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    K = L = 0
    for gt in sorted(glob.glob(os.path.join(a.src, '*.gt.jsonl'))):
        stem = gt[:-len('.gt.jsonl')]
        vids = [f for f in glob.glob(glob.escape(stem) + '.*') if not f.endswith('.jsonl')]
        if not vids:
            continue
        s, (W, H), (w, h), kept, lost = crop_one(vids[0], gt, a.dst, a.lr, a.tb)
        K, L = K + kept, L + lost
        print(f'{s[:40]:41s} {W}x{H} -> {w}x{h}  boxes kept {kept}  now absent {lost}', flush=True)
    print(f'boxes kept {K}, outside the crop {L} ({100 * L / max(1, K + L):.2f} %)')
