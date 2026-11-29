"""The target detector trained on our labels (journal docs/kin_experiments.md, E19): YOLOv8n with the P2 level, one class,
imgsz 1152. Its input is not the plain frame but the grey frame t + two frame differences (t - (t-1), t - (t-2)): a 10 px target
is found by its motion against the sky (held-out videos: 0.871 with the differences, 0.747 on the plain frame).

Weights are NOT in git (a fold model, experimental): runs/det/train/B_f0_n/weights/best.pt, or the path in DTC_TARGET_DET.
The model of fold 0 has never seen the videos 00, 06, 13, 20 - its numbers count only there.
Needs ultralytics + torch (x86 venv); imported only when a model that uses the detector is started."""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WEIGHTS = os.environ.get('DTC_TARGET_DET') or os.path.join(REPO, 'runs', 'det', 'train', 'B_f0_n', 'weights', 'best.pt')
IMGSZ, CONF, GAIN = 1152, 0.25, 2.0          # as in training (runs/kin_eval/tools/det_data.py, det_eval.py)
_MODELS = {}                                 # one loaded model per process and weights file
# ----------------------------------------------------------------------------------------------------------------------
def dyn(g0, g1, g2):
    """The detector's image from grey frames t, t-1, t-2 (int16 inside, so the differences keep their sign)."""
    a = g0.astype(np.int16)
    d = [np.clip(128 + GAIN * (a - p.astype(np.int16)), 0, 255).astype(np.uint8) for p in (g1, g2)]
    return np.dstack([g0, d[0], d[1]])
# ----------------------------------------------------------------------------------------------------------------------
class TargetDetector:
    def __init__(self, weights=None):
        self.weights = weights or WEIGHTS
        if not os.path.isfile(self.weights):
            raise FileNotFoundError(f'target detector weights not found: {self.weights} (train: runs/kin_eval/tools/det_train.py, or set DTC_TARGET_DET)')
        if self.weights not in _MODELS:
            import torch
            from ultralytics import YOLO
            _MODELS[self.weights] = (YOLO(self.weights), torch.cuda.is_available())
        self.model, self.half = _MODELS[self.weights]
        self.prev = []
# ----------------------------------------------------------------------------------------------------------------------
    def reset(self, frame=None):
        """a new target / a new video: forget the previous frames (frame = the frame of the click, if there is one)"""
        self.prev = [] if frame is None else [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)]
# ----------------------------------------------------------------------------------------------------------------------
    def detect(self, frame):
        """[[x1, y1, x2, y2, conf], ...] in frame pixels, the most confident first. Call on EVERY frame: it keeps the two previous ones."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p = [q for q in self.prev if q.shape == g.shape]
        img = dyn(g, p[-1] if p else g, p[-2] if len(p) > 1 else (p[-1] if p else g))
        self.prev = (p + [g])[-2:]
        r = self.model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False, half=self.half)[0]
        bx, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        return [[float(v) for v in bx[i]] + [float(cf[i])] for i in np.argsort(-cf)]
