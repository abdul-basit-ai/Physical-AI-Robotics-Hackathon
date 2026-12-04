# Pick assist: finish the approach, confirm the suction, retry on a miss

This folder adds run-time help around **any** apple-picking policy for the MechArm 270, including the old v4 policies trained on normal camera images (`hack202612/act_v4_c50_aug_apple_v4`, `smolvla_v4_aug_apple_v4`, `diffusion_v4_apple_v4`). It needs no retraining. It is written for a teammate and their coding agent (Claude): read all of it before running on the robot.

It depends on `../apple_v4_refine/` (apple detection `apple_mask.py`, nozzle-tip model `tip_model.py` / `tip_model.json`, pick monitor `pick_monitor.py`). Keep both folders side by side. Background on the data and the tip model: `../apple_v4_refine/HANDOFF.md`.

---

## 1. The problem it targets

The v4 policies move toward the apple but **stop a few centimetres short** and do not pick it. When they do turn the pump on, nothing checks that the apple was actually sucked.

## 2. What it does

Three run-time pieces, installed by patching the MechArm robot class inside the rollout process (the policy itself is unchanged):

1. **Approach assist** (`approach_assist.py`): if the policy stalls near an apple with the pump off, it moves the nozzle the last few centimetres onto the apple, turns the pump on, holds 1 s to seal, pulls back, and hands control back to the policy. **Starts in dry-run mode** (logs only).
2. **Pick monitor** (`../apple_v4_refine/pick_monitor.py`): about 1 s after a lift starts, it checks whether an apple is at the nozzle tip. If not, it turns the pump off so the policy (or the assist) tries again. Up to 3 retries.
3. **Optional apple-only image filter** (`--pick.apple_mask`): only for policies trained on the refined apple-only dataset. **Never use it with the old v4 policies**; they expect normal images.

## 3. How it works

### 3.1 Nozzle-tip model (shared)

`tip_model.json` maps joints 1–5 to the nozzle tip's pixel position in the 640x480 front camera image (degree-2 polynomial ridge regression, learned from the v4 recordings: at pump-on the apple's centroid is at the tip). Error on held-out episodes: median 23 px, p90 44 px (an apple is about 45–55 px across). **It is only valid for the camera position used on 2026-12-04.** If the camera moves, refit it (see `HANDOFF.md` 8.1).

### 3.2 Approach assist state machine (30 Hz, one update per observation)

| State | What happens | Leaves when |
|---|---|---|
| `watch` | Records joints. Triggers if the pump is off, joints 1–5 moved less than 1.5° over the last 30 frames (stalled), and the predicted tip is 12–90 px from an apple. The target is that apple's centroid, fixed at trigger time (it is about to be covered by the nozzle). | Trigger → `approach` |
| `approach` | Each frame, a damped least-squares step (damping 2.0) on the tip model's numeric Jacobian moves the commanded joints toward the target pixel. Step ≤ 0.4° per joint per frame. Pump off. | Within 12 px → `seal`. More than 12° from the start pose on any joint, or 150 frames → give up → `cooldown` |
| `seal` | Holds the pose, pump on, 30 frames (1 s). | → `retreat` |
| `retreat` | Moves back along the approach path, away from the tree, pump on, 45 frames. Distance: 1.5x the approach, and at least 10° on the largest joint (max 6x the approach), so the monitor can judge the pick. | → `confirm` |
| `confirm` | Holds the pulled-back pose with the pump on for 60 frames (2 s) while the monitor checks for the apple at the nozzle. If the monitor reports a miss, the assist stops at once and the monitor releases the pump. | → `cooldown` |
| `cooldown` | Policy in control, 90 frames. | → `watch` (at most 3 assists per run, then `done`) |

During `approach`/`seal`/`retreat` (live mode only), joints 1–5 and the pump in the policy's action are replaced. Joint6 stays as the policy commands. The robot driver still clips every target to its joint limits and limits each step to `max_relative_target` (≤ 2°), so the assist cannot command large jumps.

The monitor has priority over the assist: a "missed" verdict always forces the pump off and ends the assist. After `confirm`, the policy is back in control with the pump on.

### 3.3 Pick monitor

`idle` → pump on → `sealing` → any joint more than 8° from the pump-on pose → `lifting` → after 30 frames, check 9 frames for an apple within 45 px of the predicted tip → majority yes: `held`; majority no: pump forced off for 20 frames, then the policy/assist can retry (max 3). If the tip has moved less than 30 px in the image since pump-on it cannot judge yet, and after 120 frames it assumes `held`. Details: `HANDOFF.md` section 8.

## 4. Offline validation (recorded held-out episodes; not yet run on the robot)

| Test | Result |
|---|---|
| Assist plan from the human's pose 1 s and 2 s before pump-on | Reached the apple in the image in 26/26 cases. Planned movement points the same way as the human's real approach (median cosine 0.85). Ends a median 4.3° (joint space) from the human's actual contact pose; the human moved 6.4°. 2 of 13 episodes went the wrong way (the human made a large repositioning move there). |
| Assist trigger on full recordings (dry run) | Fired in 9/13 episodes while the human was hovering 26–88 px from the apple, 1–5 s before their pump-on. |
| Full loop in the wrapper (fake robot, frozen camera image with the apple left on the tree) | stall detected → approach to 10 px → pump on → seal → pull back → monitor "missed" → pump released → assist again; repeated as designed, at most 3 times |
| Monitor, real successful picks | 12/12 `held`, no false retries |
| Monitor, apple erased from frames | 12/12 caught, pump released |
| Monitor, apple left on the tree (simulated miss) | 8/12 caught (the 4 misses are very slow pull-offs) |

**Main limitation:** the camera is 2D. "Tip on the apple in the image" usually means contact, but if the nozzle is short of the apple in the direction toward the camera, the image cannot show it. Then the pump turns on slightly in front of the apple, and the monitor should catch the miss and release the pump. Expect to tune `CONTACT_PX` and the approach on the real robot.

## 5. How to run

Use the IMEC bundle's venv and run from the bundle root (`IMECHackathon2026/IMECHackathon2026/`) so `lelab` and `lerobot_robot_mecharm` import. All arguments not starting with `--pick.` go to the normal LeRobot rollout. The camera must be named as the policy expects; for the v4 policies that is `Main_Camera`.

**Step 1: dry run with the old policy (recommended first).** The assist only logs; the monitor is live.

```
.venv\Scripts\python.exe "<path>\Physical AI hackathon\pick_assist\rollout_pick_assist.py" ^
  --strategy.type=base ^
  --policy.path=<old v4 policy, e.g. downloaded hack202612/act_v4_c50_aug_apple_v4> ^
  --policy.device=cuda ^
  --robot.type=mecharm270 --robot.port=COMx --robot.id=mecharm270 ^
  --robot.calibration_verified=true --robot.allow_experimental_motion=true ^
  --robot.pump_enabled=true --robot.policy_control=true ^
  --robot.cameras="{ Main_Camera: {type: opencv, index_or_path: <OAKD-Virtual index>, width: 640, height: 480, fps: 30}}" ^
  --task="Pick the apple and place it in the box" --duration=60
```

Watch the log for `[assist] policy stalled Npx from an apple; DRY RUN, would approach`. If it fires when the policy is stuck near an apple, and not at other times, go to step 2.

**Step 2: live assist.** Add `--pick.assist_live`. Keep a hand near the robot's stop control for the first runs.

Wrapper options:

| Option | Effect |
|---|---|
| `--pick.assist_live` | Assist moves the robot (default: dry run, log only) |
| `--pick.no_assist` | Assist off |
| `--pick.no_monitor` | Monitor off |
| `--pick.apple_mask` | Apple-only image filter, **only** for policies trained on `apple_v4_refined_*` |
| `--pick.camera_key=Main_Camera` | Camera name in `--robot.cameras` |
| `--pick.tip_model=<path>` | Tip model (default `../apple_v4_refine/tip_model.json`) |

The first log line shows the active configuration, e.g. `[pick] monitor=on assist=DRY RUN apple_mask=off camera=Main_Camera`.

**From the LeLab UI:** `lelab/lelab/rollout.py` builds the command as `[sys.executable, "-m", "lelab.inference_preview", ...]`. Replace `"-m", "lelab.inference_preview"` with the path to `rollout_pick_assist.py` (plus any `--pick.*` flags). The wrapper still starts `lelab.inference_preview` itself, so the UI preview keeps working.

## 6. Tuning on the robot

All parameters are constants at the top of `approach_assist.py` and `../apple_v4_refine/pick_monitor.py`. None of them need retraining.

| Symptom | Change |
|---|---|
| Assist never fires although the policy is stuck near the apple | Raise `NEAR_PX` (90 → 120) or `STALL_DEG` (1.5 → 2.5) |
| Assist fires while the policy is still working | Raise `STALL_FRAMES` (30 → 45), lower `STALL_DEG` |
| Pump turns on in front of the apple (no contact) | Lower `CONTACT_PX` (12 → 6). If it is always short in the same direction, the tip model is off: refit it, or add a small pixel offset to the target |
| Approach gives up (`gave up approach`) | Raise `MAX_TOTAL_DEG` (12 → 18) carefully, or `MAX_APPROACH_FRAMES` |
| Approach too slow or too jerky | `STEP_DEG` (0.4°/frame = 12°/s) |
| Apple drops during the pull-back | Raise `SEAL_FRAMES` (longer seal) |
| Pull-back too far or too short | `RETREAT_MIN_DEG` (10°), `RETREAT_MAX_SCALE` |
| Policy drops the apple after the assist hands back | Policy issue; lengthen `RETREAT_FRAMES` or stop the run after a confirmed `held` |
| Monitor retries good picks | Raise `HELD_PX` in `pick_monitor.py` (45 → 60) |
| Nothing detected at all | Check lighting: `apple_mask.py` red thresholds (S ≥ 180, V ≥ 130). Check the camera is 640x480 with the same crop as the recordings (`oakd_uvc_bridge.py --resolution 480p`) |

## 7. Safety

- Dry run is the default; live motion needs `--pick.assist_live`.
- Joint motion per assist is capped at 12° from the stall pose; the driver additionally clips to joint limits and ≤ 2° per step.
- At most 3 assists and 3 monitor retries per run.
- The assist acts only with the pump off at trigger time and an apple within 90 px of the predicted tip.
- First live runs: low `--duration`, someone ready to stop the robot.

## 8. Files

| File | Purpose |
|---|---|
| `approach_assist.py` | Approach, seal, retreat state machine using the tip model |
| `rollout_pick_assist.py` | Rollout entry point: installs assist, monitor and optional apple filter, then starts the LeLab/LeRobot rollout |
| `README.md` | This document |
| `../apple_v4_refine/apple_mask.py`, `tip_model.py`, `tip_model.json`, `pick_monitor.py` | Shared dependencies |
