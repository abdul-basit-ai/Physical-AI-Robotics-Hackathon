import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "apple_v4_refine"))
from apple_mask import apple_blobs
from tip_model import TipModel

JOINTS = 5
NEAR_PX = 90
STALL_FRAMES = 30
STALL_DEG = 1.5
CONTACT_PX = 12
STEP_DEG = 0.4
MAX_TOTAL_DEG = 12.0
DAMPING = 2.0
FD_DEG = 0.5
MAX_APPROACH_FRAMES = 150
SEAL_FRAMES = 30
RETREAT_FRAMES = 45
RETREAT_MIN_DEG = 10.0
RETREAT_MAX_SCALE = 6.0
CONFIRM_FRAMES = 60
COOLDOWN_FRAMES = 90
MAX_ASSISTS = 3

WATCH = "watch"
APPROACH = "approach"
SEAL = "seal"
RETREAT = "retreat"
CONFIRM = "confirm"
COOLDOWN = "cooldown"
DONE = "done"


class ApproachAssist:
    def __init__(self, tip_model, dry_run=True, log=print):
        self.tip = tip_model if isinstance(tip_model, TipModel) else TipModel.load(tip_model)
        self.dry_run = dry_run
        self.log = log
        self.assists = 0
        self.history = deque(maxlen=STALL_FRAMES)
        self._to(WATCH)

    def _to(self, state):
        self.state = state
        self.frames = 0

    def jacobian(self, q):
        base = self.tip.predict(q)[0]
        jac = np.zeros((2, JOINTS))
        for k in range(JOINTS):
            dq = q.copy()
            dq[k] += FD_DEG
            jac[:, k] = (self.tip.predict(dq)[0] - base) / FD_DEG
        return base, jac

    def step_toward(self, q, target):
        tip, jac = self.jacobian(q)
        err = target - tip
        dq = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING ** 2 * np.eye(2), err)
        peak = np.abs(dq).max()
        if peak > STEP_DEG:
            dq *= STEP_DEG / peak
        return dq, float(np.hypot(*err))

    def stalled_near_apple(self, q, frame_bgr):
        if len(self.history) < STALL_FRAMES:
            return None
        h = np.array(self.history)
        if (h.max(0) - h.min(0)).max() > STALL_DEG:
            return None
        tip = self.tip.predict(q)[0]
        best, best_d = None, NEAR_PX
        for b in apple_blobs(frame_bgr):
            d = float(np.hypot(b["c"][0] - tip[0], b["c"][1] - tip[1]))
            if d < best_d:
                best, best_d = np.array(b["c"]), d
        if best is None or best_d <= CONTACT_PX:
            return None
        return best, best_d

    def abort(self, reason):
        if self.state in (APPROACH, SEAL, RETREAT, CONFIRM):
            self.log(f"[assist] {reason}; control returned to policy")
            self._to(COOLDOWN)

    def update(self, joints, pump_on, frame_bgr):
        q = np.asarray(joints, dtype=np.float64)[:JOINTS]
        self.history.append(q.copy())
        self.frames += 1
        if self.state == DONE:
            return None
        if self.state == COOLDOWN:
            if self.frames >= COOLDOWN_FRAMES:
                self._to(WATCH if self.assists < MAX_ASSISTS else DONE)
            return None
        if self.state == WATCH:
            if pump_on:
                return None
            hit = self.stalled_near_apple(q, frame_bgr)
            if hit is None:
                return None
            self.target, gap = hit
            self.q_start = q.copy()
            self.q_cmd = q.copy()
            self.assists += 1
            self.log(f"[assist] policy stalled {gap:.0f}px from an apple; {'DRY RUN, would approach' if self.dry_run else 'approaching'} (assist {self.assists}/{MAX_ASSISTS})")
            self._to(APPROACH)
        if self.state == APPROACH:
            dq, gap = self.step_toward(self.q_cmd, self.target)
            if gap <= CONTACT_PX:
                self.log(f"[assist] at apple ({gap:.0f}px); {'DRY RUN, would turn pump on' if self.dry_run else 'pump on, sealing'}")
                self._to(SEAL)
            elif self.frames > MAX_APPROACH_FRAMES or np.abs(self.q_cmd + dq - self.q_start).max() > MAX_TOTAL_DEG:
                self.log(f"[assist] gave up approach ({gap:.0f}px left); back to policy")
                self._to(COOLDOWN)
                return None
            else:
                self.q_cmd = self.q_cmd + dq
                return None if self.dry_run else {"joints": self.q_cmd.copy(), "pump": 0.0}
        if self.state == SEAL:
            if self.frames >= SEAL_FRAMES:
                self.log("[assist] sealed; pulling back")
                self._to(RETREAT)
            else:
                return None if self.dry_run else {"joints": self.q_cmd.copy(), "pump": 1.0}
        if self.state == RETREAT:
            d = self.q_start - self.q_cmd
            peak = float(np.abs(d).max())
            scale = min(RETREAT_MAX_SCALE, max(1.5, RETREAT_MIN_DEG / peak)) if peak > 1e-3 else 0.0
            if self.frames >= RETREAT_FRAMES:
                self.q_back = self.q_cmd + d * scale
                self.log("[assist] pulled back; holding while the monitor checks the apple")
                self._to(CONFIRM)
            else:
                a = self.frames / RETREAT_FRAMES
                return None if self.dry_run else {"joints": self.q_cmd + a * d * scale, "pump": 1.0}
        if self.state == CONFIRM:
            if self.frames >= CONFIRM_FRAMES:
                self.log("[assist] control returned to policy")
                self._to(COOLDOWN)
                return None
            return None if self.dry_run else {"joints": self.q_back.copy(), "pump": 1.0}
        return None
