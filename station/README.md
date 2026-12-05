# Robot station setup

This folder holds everything needed to rebuild the robot station we used for recording and rollouts. The station runs LeLab, a web interface for LeRobot, together with the MechArm 270 M5 adapter. Both come from the organisers' station bundle (`IMECHackathon2026`). The bundle itself is not in this repository. This folder adds its locked environment and the two patches we made on top of it.

| Path | Contents |
|---|---|
| [`environment/`](environment) | the bundle's `pyproject.toml` and `uv.lock`, pinning Python 3.12, LeRobot v0.6.0, pymycobot 3.9.7 and DepthAI 2, plus the matching pip and Conda files |
| [`patches/lelab_macos_camera_fps.patch`](patches/lelab_macos_camera_fps.patch) | lets LeLab record on macOS, where the OAK-D webcam bridge always reports 60 fps and LeRobot's strict fps check would abort every recording |
| [`patches/mecharm_pump_min_on.patch`](patches/mecharm_pump_min_on.patch) | keeps the suction pump on for at least 2 s after it switches on, which cut SmolVLA's extra pump switches in replay from 83 to 12 |

## Install

Copy this folder's environment files into the root of the station bundle, then install and apply the patches from there.

```bash
cd IMECHackathon2026
cp ../station/environment/pyproject.toml ../station/environment/uv.lock .
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked
uv pip install -e ./mecharm
patch -p1 < ../station/patches/lelab_macos_camera_fps.patch
patch -p1 < ../station/patches/mecharm_pump_min_on.patch
```

`GIT_LFS_SKIP_SMUDGE=1` is needed because one LeRobot test file is stored in Git LFS and breaks the install otherwise. `uv sync` removes the editable MechArm adapter, so it is installed again afterwards. The bundle's own installer covers Ubuntu and Windows only, and these steps are how we ran it on an M3 Pro Mac.

## Run

On macOS the OAK-D Lite is not a webcam, so start the bridge first and leave it running. It appears as the camera "OAKD-Virtual".

```bash
.venv/bin/python scripts/oakd_uvc_bridge.py --resolution 480p
.venv/bin/python launch.py
```

Launch LeLab with `.venv/bin/python` directly rather than `launch.sh`, because an active Conda base would otherwise supply the wrong Python. In LeLab's camera settings choose backend ANY and 60 fps for the camera, while the dataset itself records at 30 fps.

## Camera placement

The policies see only one fixed camera, so the camera and the tree must be where they were during recording. [`camera_overlay.py`](../apple_il/camera_overlay.py) blends the recorded training view over the live feed, with keys 1 to 9 for the blend strength, `d` for a difference view and `e` for edges. Line the two up before every session. [`view_oakd.py`](../apple_il/view_oakd.py) shows the plain OAK-D feed, and [`camera_reference_v3_start.jpg`](../apple_il/results/camera_reference_v3_start.jpg) is the median rest-pose view of the V3 recordings.

## Settings we used

| Setting | Value | Reason |
|---|---|---|
| Recording | hand-guided, 30 fps, one fixed OAK-D Lite at 640 × 480 | matches every dataset in this study |
| Task text | "Pick the apple and place it in the box" | SmolVLA reads it and ACT ignores it |
| Policy re-planning | `n_action_steps` = 10 in the policy config | scored best in replay and fits SmolVLA's re-plan time |
| Home before start | off | the demonstrations start from a rest pose near `[-91, 55, -35, 29, 65, 0]`, not from all zeros |
| Pump thresholds | on above 0.6, off below 0.4, with the 2 s minimum on-time patch | the adapter's rule plus our patch |

The arm moves at most about 7° per second per joint during rollout, because the adapter sends a joint command at most every 0.3 s and clamps each step to 2°. It stops on its own if a joint lags its command by more than 15°. Keep a hand on the power switch during every rollout.

## Jetson

[`../jetson_lelab`](../jetson_lelab/README.md) packages the same station, with both patches, as a Docker image for a Jetson. Its `src/` folder is a copy of the bundle's LeLab and MechArm adapter and is not in this repository. Copy them from the patched bundle before building.
