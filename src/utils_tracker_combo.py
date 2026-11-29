"""Two click-to-track models run side by side, one box shown (benchmark-only models; journal docs/kin_experiments.md, E10+).

Why: on the 17 videos without HUD (bench 0025) NCCM is precise but silent (precision 0.91, no box on 21 % of the target
frames) and KIN8 hits on 8 % of the target frames where NCCM does not; the two fail in different places (NCCM on dots of
~10 px among look-alikes, KIN on targets with a shape).

    KIN10   NCCM's box; while NCCM shows none - KIN8's box. The two never talk, so its score can be computed exactly from
            a bench run of NCCM and KIN8 (runs/kin_eval/tools/bench_combine.py): F1 0.847 vs NCCM 0.829.
    KIN11   KIN10 + NCCM keeps KIN honest: while NCCM follows the target and KIN8 follows something else (or nothing), KIN8's
            target is moved to its track under NCCM's box (KIN's reference then describes the right object when NCCM goes
            silent - the lever found in the decision data set: with a true reference KIN's switch decision is 0.67, with its
            own 0.18).

    KIN12   KIN10 + a break of the image (a cut, a burst of noise, a camera jerk: correlation with the previous frame
            < BREAK_CORR, or the scene moves > BREAK_JERK px) is told to NCCM: it searches the whole frame at once, without
            its "the target cannot have moved that far" gate (Reacq.on_break). Bench 0028: after the cuts the trackers are
            not on a wrong object, they are silent for 10-80 frames and then find the right one.

    KIN17   KIN14 + the trained target detector (utils_detector_target, E19 / E20) as a judge of the shown box: KIN14's box
            while a detection lies on it; when none does and a confident detection (>= JUDGE_HI) is elsewhere - that detection;
            else KIN14's box as it is. The judge only chooses the box to show, KIN14 inside runs as it did (offline from saved
            boxes, det_combine.py: 0.902 -> 0.934 on the 4 videos the detector has not seen). Needs a GPU and the weights.

Interface as utils_tracker_sot.Tracker_SOT for bench_worker: start, update, is_active, stop_reason, model."""
import cv2
import numpy as np

import utils_tracker_kin
import utils_tracker_reacq

COMBO_MODELS = {'KIN10': {'label': "KIN10: NCCM, and KIN8's box while NCCM shows none", 'pi_ms': 110, 'main': 'NCCM', 'aid': 'KIN8', 'teach': False},
                'KIN11': {'label': 'KIN11: KIN10 + while NCCM follows the target it keeps KIN8 on the same object', 'pi_ms': 110,
                          'main': 'NCCM', 'aid': 'KIN8', 'teach': True},
                'KIN12': {'label': 'KIN12: KIN10 + after a break of the image NCCM searches the whole frame at once', 'pi_ms': 110,
                          'main': 'NCCM', 'aid': 'KIN8', 'teach': False, 'breaks': True},
                'KIN14': {'label': "KIN14: KIN10 with KIN13 in place of KIN8 (NCCM's box, KIN13's while NCCM shows none)", 'pi_ms': 110,
                          'main': 'NCCM', 'aid': 'KIN13', 'teach': False},
                'KIN16': {'label': "KIN16: KIN14 with KIN15 in place of KIN13 (NCCM's box, KIN15's while NCCM shows none)", 'pi_ms': 110,
                          'main': 'NCCM', 'aid': 'KIN15', 'teach': False},
                'KIN17': {'label': "KIN17: KIN14 + the trained target detector as a judge (KIN14's box while a detection lies on it, else a confident detection)",
                          'pi_ms': 140, 'main': 'NCCM', 'aid': 'KIN13', 'teach': False, 'judge': True}}
TEACH_AFTER = 12                     # frames in a row NCCM must have shown a box before it corrects KIN
JUDGE_LO, JUDGE_HI = 0.25, 0.5       # detections that can confirm the box / a detection that can replace it (det_combine.py: 0.933-0.943 over 0.35-0.5)
BREAK_CORR, BREAK_JERK, BREAK_RESP = 0.5, 20.0, 0.15     # as src/exp_steady.image_events: 'broken' and 'jerk' (frames at 1/4 size)
# ----------------------------------------------------------------------------------------------------------------------
class Combo:
    def __init__(self, model, models_dir=None, fps=25.0):
        spec = COMBO_MODELS[model]
        self.model, self.spec = model, spec
        self.main = utils_tracker_reacq.Reacq(spec['main'], models_dir, fps)
        self.aid = utils_tracker_kin.Kin(spec['aid'], models_dir, fps)
        self.stop_reason, self.active, self.shown, self.run = None, False, None, 0
        self.small, self.win, self.breaks = None, None, 0
        self.det, self.judged = None, {'kept': 0, 'det': 0, 'none': 0}
        if spec.get('judge'):
            import utils_detector_target                    # ultralytics + torch: only for the models that use the detector
            self.det = utils_detector_target.TargetDetector()
# ----------------------------------------------------------------------------------------------------------------------
    @property
    def is_active(self):
        return self.active
# ----------------------------------------------------------------------------------------------------------------------
    def start(self, frame, box):
        ok = self.main.start(frame, box)
        self.aid.start(frame, box)
        self._broke(frame)
        if self.det is not None:
            self.det.reset(frame)
        self.active, self.run = bool(ok) or self.aid.is_active, 0
        return self.active
# ----------------------------------------------------------------------------------------------------------------------
    def _broke(self, frame):
        """did the image break between the previous frame and this one"""
        s = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
        p, self.small = self.small, s
        if p is None or p.shape != s.shape:
            return False
        if p.std() < 1e-3 or s.std() < 1e-3 or float(np.corrcoef(p.ravel(), s.ravel())[0, 1]) < BREAK_CORR:
            return True
        if self.win is None:
            self.win = cv2.createHanningWindow(s.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(p, s, self.win)
        return 4 * float(np.hypot(dx, dy)) > BREAK_JERK and resp > BREAK_RESP
# ----------------------------------------------------------------------------------------------------------------------
    def update(self, frame):
        if self.spec.get('breaks') and self._broke(frame) and self.main.is_active:
            self.breaks += 1
            self.main.on_break(frame)
        a, sa = self.main.update(frame) if self.main.is_active else (None, 0.0)
        b, sb = self.aid.update(frame) if self.aid.is_active else (None, 0.0)
        self.run = self.run + 1 if a is not None else 0
        if self.spec['teach'] and a is not None and self.run >= TEACH_AFTER:
            self._teach(a)
        self.shown = self.spec['main'] if a is not None else (self.spec['aid'] if b is not None else None)
        self.stop_reason = self.main.stop_reason if a is None else None
        box, s = (a, sa) if a is not None else (b, sb)
        return self._judge(frame, box, s) if self.det is not None else (box, s)
# ----------------------------------------------------------------------------------------------------------------------
    def _judge(self, frame, box, s):
        """The detector chooses the box to show (the rule JUDGE of det_combine.py, unchanged); the trackers are not told."""
        D = [d for d in self.det.detect(frame) if d[4] >= JUDGE_LO]
        ctr = lambda q: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
        side = lambda q: max(8.0, ((q[2] - q[0]) * (q[3] - q[1])) ** 0.5)
        on = lambda d: np.hypot(ctr(d)[0] - ctr(box)[0], ctr(d)[1] - ctr(box)[1]) <= max(side(box), side(d))
        if box is not None and any(on(d) for d in D):
            self.judged['kept'] += 1
            return box, s
        if D and D[0][4] >= JUDGE_HI:
            self.judged['det'] += 1; self.shown = 'DET'
            return [int(round(v)) for v in D[0][:4]], D[0][4]
        self.judged['none'] += 1
        return box, s
# ----------------------------------------------------------------------------------------------------------------------
    def _teach(self, box):
        """NCCM follows the target: KIN's target becomes its confirmed track inside NCCM's box (nothing to do when it is)."""
        K = self.aid; k = getattr(K, 'k', 1.0)
        x0, y0, x1, y1 = [v / k for v in box]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cur = K.tracks.get(K.target) if K.state == 'track' else None
        inside = lambda t: x0 - 2 <= t.pos[0] <= x1 + 2 and y0 - 2 <= t.pos[1] <= y1 + 2
        if cur is not None and inside(cur):
            return
        c = [t for t in K.tracks.values() if t.miss == 0 and t.hits >= utils_tracker_kin.CONFIRM and inside(t)]
        if not c:
            return
        t = min(c, key=lambda t: np.hypot(t.pos[0] - cx, t.pos[1] - cy))
        K.target, K.state, K.rival = t.id, 'track', (None, 0)
        K.picked_at = K.n                 # a taught pick is on probation like any other: the profile does not learn from it at once
        K.last_pos, K.last_v = t.pos, (t.x[2], t.x[3])
