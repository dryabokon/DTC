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

Interface as utils_tracker_sot.Tracker_SOT for bench_worker: start, update, is_active, stop_reason, model."""
import numpy as np

import utils_tracker_kin
import utils_tracker_reacq

COMBO_MODELS = {'KIN10': {'label': "KIN10: NCCM, and KIN8's box while NCCM shows none", 'pi_ms': 110, 'main': 'NCCM', 'aid': 'KIN8', 'teach': False},
                'KIN11': {'label': 'KIN11: KIN10 + while NCCM follows the target it keeps KIN8 on the same object', 'pi_ms': 110,
                          'main': 'NCCM', 'aid': 'KIN8', 'teach': True}}
TEACH_AFTER = 12                     # frames in a row NCCM must have shown a box before it corrects KIN
# ----------------------------------------------------------------------------------------------------------------------
class Combo:
    def __init__(self, model, models_dir=None, fps=25.0):
        spec = COMBO_MODELS[model]
        self.model, self.spec = model, spec
        self.main = utils_tracker_reacq.Reacq(spec['main'], models_dir, fps)
        self.aid = utils_tracker_kin.Kin(spec['aid'], models_dir, fps)
        self.stop_reason, self.active, self.shown, self.run = None, False, None, 0
# ----------------------------------------------------------------------------------------------------------------------
    @property
    def is_active(self):
        return self.active
# ----------------------------------------------------------------------------------------------------------------------
    def start(self, frame, box):
        ok = self.main.start(frame, box)
        self.aid.start(frame, box)
        self.active, self.run = bool(ok) or self.aid.is_active, 0
        return self.active
# ----------------------------------------------------------------------------------------------------------------------
    def update(self, frame):
        a, sa = self.main.update(frame) if self.main.is_active else (None, 0.0)
        b, sb = self.aid.update(frame) if self.aid.is_active else (None, 0.0)
        self.run = self.run + 1 if a is not None else 0
        if self.spec['teach'] and a is not None and self.run >= TEACH_AFTER:
            self._teach(a)
        self.shown = self.spec['main'] if a is not None else (self.spec['aid'] if b is not None else None)
        self.stop_reason = self.main.stop_reason if a is None else None
        return (a, sa) if a is not None else (b, sb)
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
