#!/usr/bin/env python3
"""Run one learned policy on the MechArm 270 and, optionally, judge each grasp with an arm-mounted camera.

The policy has full control for the whole rollout, exactly as in a LeLab rollout. Nothing here moves the arm,
switches the pump or retries on its behalf. The pump value from the policy goes straight to the station driver,
which applies its on/off thresholds and the 2 s minimum on-time patch.

The optional wrist camera (a C920 looking along the nozzle) only observes. When the pump switches on it records
how red the area around the nozzle mouth is, and once the arm has moved more than LIFT_DEG away it checks over
CHECK_FRAMES frames whether that area is still red. A sucked-on apple moves with the camera and stays at the
mouth, so a majority of red frames means HELD and otherwise MISSED. Each verdict is saved as an annotated frame
and as a row in results/rollouts/<run>.csv, ready to copy into the trial sheet of ARM_TRIALS.md.

    ../IMECHackathon2026/.venv/bin/python policy_rollout.py ../deploy/smolvla_v4aug_20k --seconds 90
    ../IMECHackathon2026/.venv/bin/python policy_rollout.py ../deploy/smolvla_v4aug_20k --wrist 1
    ../IMECHackathon2026/.venv/bin/python policy_rollout.py --calib --wrist 1

Set MECHARM_PORT to the arm's serial port. Start the OAK-D bridge first (station/README.md) and place the arm
at the demonstration rest pose by hand before starting, since home-before-start is off.
"""
import argparse
import csv
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "rollouts"
TASK = "Pick the apple and place it in the box"
JOINTS = [f"joint{i}.pos" for i in range(1, 7)]
PORT = os.environ.get("MECHARM_PORT", "/dev/ttyUSB0")

TIP = (485, 300)
TIP_R = 110
HELD_MIN_SHARE = 0.25
HELD_KEEP = 0.6
LIFT_DEG = 8.0
CHECK_FRAMES = 5


def red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 150, 140), (8, 255, 255)) | cv2.inRange(hsv, (170, 150, 140), (180, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


_DISK = None


def tip_red_share(bgr):
    global _DISK
    if _DISK is None or _DISK.shape != bgr.shape[:2]:
        _DISK = np.zeros(bgr.shape[:2], np.uint8)
        cv2.circle(_DISK, TIP, TIP_R, 255, -1)
    m = red_mask(bgr)
    return float(((m > 0) & (_DISK > 0)).sum()) / float((_DISK > 0).sum())


def annotate(bgr, text):
    f = bgr.copy()
    cv2.circle(f, TIP, TIP_R, (0, 255, 255), 2)
    cv2.circle(f, TIP, 4, (0, 255, 255), -1)
    cv2.putText(f, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return f


class WristCam:
    def __init__(self, index):
        self.c = cv2.VideoCapture(index)
        self.c.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.c.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        ok, f = self.c.read()
        if not ok:
            raise SystemExit(f"wrist camera not found at index {index}")
        self.frame, self.n, self.stop = cv2.resize(f, (960, 540)), 0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop:
            ok, f = self.c.read()
            if ok:
                self.frame, self.n = cv2.resize(f, (960, 540)), self.n + 1

    def latest(self):
        return self.frame, self.n

    def close(self):
        self.stop = True
        self.t.join(timeout=1)
        self.c.release()


class GraspJudge:
    def __init__(self, run_dir):
        self.dir = run_dir
        self.state, self.q_on, self.share_on, self.t_on = "idle", None, 0.0, 0.0
        self.votes, self.last_n = [], -1
        self.rows = []

    def save(self, frame, tag, text):
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / f"{time.strftime('%H%M%S')}_{tag}.jpg"
        cv2.imwrite(str(p), annotate(frame, text))
        return p.name

    def update(self, t, q, pump_on, frame, n):
        q = np.asarray(q[:5], dtype=float)
        if self.state == "idle":
            if pump_on:
                self.q_on, self.share_on, self.t_on = q, tip_red_share(frame), t
                self.state, self.votes = "sealing", []
                self.save(frame, "pump_on", f"pump on, red at nozzle {self.share_on:.2f}")
                print(f"  [wrist] pump on at {t:.1f} s, red at nozzle {self.share_on:.2f}")
        elif not pump_on:
            if self.state == "held":
                self.rows[-1]["released_s"] = round(t, 1)
                self.save(frame, "released", "released")
                print(f"  [wrist] released at {t:.1f} s")
            elif self.state in ("sealing", "lifting"):
                self.rows.append({"pump_on_s": round(self.t_on, 1), "verdict": "not_judged",
                                  "red_at_pump_on": round(self.share_on, 2), "red_after_lift": "", "released_s": "",
                                  "frame": ""})
            self.state = "idle"
        elif self.state == "sealing":
            if np.abs(q - self.q_on).max() > LIFT_DEG:
                self.state = "lifting"
        elif self.state == "lifting" and n != self.last_n:
            self.last_n = n
            share = tip_red_share(frame)
            self.votes.append(share >= max(HELD_MIN_SHARE, HELD_KEEP * self.share_on))
            if len(self.votes) >= CHECK_FRAMES:
                held = sum(self.votes) > len(self.votes) / 2
                verdict = "held" if held else "missed"
                name = self.save(frame, verdict, f"{verdict.upper()} (red {share:.2f}, at pump-on {self.share_on:.2f})")
                self.rows.append({"pump_on_s": round(self.t_on, 1), "verdict": verdict,
                                  "red_at_pump_on": round(self.share_on, 2), "red_after_lift": round(share, 2),
                                  "released_s": "", "frame": name})
                print(f"  [wrist] {verdict.upper()} at {t:.1f} s")
                self.state = "held" if held else "missed"


def make_robot():
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot_robot_mecharm.config import MechArm270Config
    from lerobot_robot_mecharm.mecharm270 import MechArm270
    cfg = MechArm270Config(
        port=PORT, id="mecharm270", calibration_verified=True, allow_experimental_motion=True,
        pump_enabled=True, policy_control=True, home_on_connect=False,
        cameras={"Main_Camera": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=60)})
    return MechArm270(cfg)


def load_policy(path):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = dev
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(dev).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
    policy.reset(); pre.reset(); post.reset()
    return policy, pre, post, dev, cfg.type


def calib(index):
    cam = WristCam(index)
    time.sleep(1.0)
    f, _ = cam.latest()
    cam.close()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"calib_{time.strftime('%H%M%S')}.jpg"
    share = tip_red_share(f)
    cv2.imwrite(str(p), annotate(f, f"red at nozzle {share:.2f}"))
    print(f"red share around the nozzle mouth {share:.2f}. Check that the yellow circle sits on the mouth in {p}")


def rollout(model, seconds, wrist):
    import torch
    from lerobot.policies.utils import prepare_observation_for_inference
    policy, pre, post, dev, kind = load_policy(model)
    run = f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(model).name}"
    cam = WristCam(wrist) if wrist is not None else None
    judge = GraspJudge(OUT / run) if cam else None
    robot = make_robot()
    robot.connect()
    print(f"{kind} from {Path(model).name} on {dev} for {seconds:.0f} s"
          f"{', wrist camera judging grasps' if cam else ''}. Keep a hand on the power switch.")
    t0, last = time.time(), 0.0
    try:
        while time.time() - t0 < seconds:
            obs = robot.get_observation()
            state = np.array([obs[k] for k in JOINTS] + [obs["pump.pos"]], dtype=np.float32)
            frame = {"observation.state": state, "observation.images.Main_Camera": obs["Main_Camera"]}
            with torch.inference_mode():
                o = prepare_observation_for_inference(frame, torch.device(dev), TASK, "mecharm270")
                act = post(policy.select_action(pre(o))).squeeze(0).cpu().numpy()
            robot.send_action({**dict(zip(JOINTS, act[:6].tolist())), "pump.pos": float(act[6])})
            t = time.time() - t0
            if judge:
                wf, n = cam.latest()
                judge.update(t, state[:6], state[6] > 0.5, wf, n)
            if t - last > 2:
                last = t
                print(f"  t={t:4.0f} s joints {np.round(state[:6]).tolist()} pump {int(state[6])} cmd {act[6]:.2f}")
    finally:
        robot.disconnect()
        if cam:
            cam.close()
    if judge:
        OUT.mkdir(parents=True, exist_ok=True)
        sheet = OUT / f"{run}.csv"
        cols = ["pump_on_s", "verdict", "red_at_pump_on", "red_after_lift", "released_s", "frame"]
        with open(sheet, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(judge.rows)
        held = sum(r["verdict"] == "held" for r in judge.rows)
        print(f"{len(judge.rows)} pump-on events, {held} held. Verdicts in {sheet}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", help="a deploy/ folder holding a pretrained_model")
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--wrist", type=int, default=None, help="camera index of the arm-mounted camera")
    ap.add_argument("--calib", action="store_true", help="only save a wrist-camera frame to check TIP")
    a = ap.parse_args()
    if a.calib:
        calib(1 if a.wrist is None else a.wrist)
    elif a.model:
        rollout(a.model, a.seconds, a.wrist)
    else:
        ap.error("give a model folder, or --calib")


if __name__ == "__main__":
    main()
