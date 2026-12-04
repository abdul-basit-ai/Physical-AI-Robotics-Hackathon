import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REFINE = HERE.parent / "apple_v4_refine"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REFINE))
from apple_mask import AppleMasker
from approach_assist import ApproachAssist
from pick_monitor import PickMonitor

JOINT_KEYS = tuple(f"joint{i}.pos" for i in range(1, 6))


def say(msg):
    print(msg, flush=True)


def install(camera_key, tip_model, use_monitor, use_assist, dry_run, mask_images):
    import lerobot_robot_mecharm.mecharm270 as mech

    robot_cls = mech.MechArm270
    masker = AppleMasker() if mask_images else None
    monitor = PickMonitor(tip_model, log=say) if use_monitor else None
    assist = ApproachAssist(tip_model, dry_run=dry_run, log=say) if use_assist else None
    shared = {"override": None}
    original_obs = robot_cls.get_observation
    original_act = robot_cls.send_action
    original_connect = robot_cls.connect

    def connect(self, *args, **kwargs):
        if masker is not None:
            masker.reset()
        if monitor is not None:
            monitor.reset()
        shared["override"] = None
        return original_connect(self, *args, **kwargs)

    def get_observation(self):
        obs = original_obs(self)
        frame = obs.get(camera_key)
        if frame is None:
            raise KeyError(f"camera '{camera_key}' not in observation; set --pick.camera_key to the camera name used in --robot.cameras")
        bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
        joints = [float(obs[k]) for k in JOINT_KEYS]
        pump = float(obs.get(self._pump_key, 0.0)) > 0.5
        if assist is not None:
            shared["override"] = assist.update(joints, pump, bgr)
        if monitor is not None:
            monitor.update(joints, pump, bgr)
            if assist is not None and monitor.force_pump_off():
                assist.abort("monitor says the apple is not held")
                shared["override"] = None
        if masker is not None:
            obs[camera_key] = cv2.cvtColor(masker(bgr), cv2.COLOR_BGR2RGB)
        return obs

    def send_action(self, action):
        override = shared["override"]
        if override is not None:
            action = dict(action)
            for k, v in zip(JOINT_KEYS, override["joints"]):
                action[k] = float(v)
            if self._pump_key in action:
                action[self._pump_key] = float(override["pump"])
        elif monitor is not None and monitor.force_pump_off() and self._pump_key in action:
            action = dict(action)
            action[self._pump_key] = 0.0
        return original_act(self, action)

    robot_cls.connect = connect
    robot_cls.get_observation = get_observation
    robot_cls.send_action = send_action
    say(f"[pick] monitor={'on' if use_monitor else 'off'} assist={'off' if not use_assist else ('DRY RUN' if dry_run else 'LIVE')} apple_mask={'on' if mask_images else 'off'} camera={camera_key}")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pick.camera_key", dest="camera_key", default="Main_Camera")
    ap.add_argument("--pick.tip_model", dest="tip_model", default=str(REFINE / "tip_model.json"))
    ap.add_argument("--pick.no_monitor", dest="no_monitor", action="store_true")
    ap.add_argument("--pick.no_assist", dest="no_assist", action="store_true")
    ap.add_argument("--pick.assist_live", dest="assist_live", action="store_true")
    ap.add_argument("--pick.apple_mask", dest="apple_mask", action="store_true")
    ours, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    install(ours.camera_key, ours.tip_model, not ours.no_monitor, not ours.no_assist, not ours.assist_live, ours.apple_mask)
    try:
        from lelab.inference_preview import main as preview_main
        preview_main()
    except ImportError:
        from lerobot.scripts.lerobot_rollout import main as rollout_main
        rollout_main()


if __name__ == "__main__":
    main()
