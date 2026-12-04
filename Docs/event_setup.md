# Event setup

Confirmed hardware, software and data details from the organiser slides `Apple_Picking_Hackathon_Challenge_Introduction.pdf` and the guide `Attendees_guidelines.pdf`, received on 2026-12-03.

## Event

| Item | Value |
|---|---|
| Name | Benelux Robotics Hackathon, Challenge 2, imec and WUR |
| Date and place | 3–4 December 2026, High Tech Campus 31, Eindhoven |
| Mission | Collect demonstrations, train a policy and make the MechArm pick apples while ignoring pears and oranges |
| Mentors | Alberto Zafra Navarro, Bas Boom, Michele Carlo La Greca (imec OnePlanet and WUR) |

## Hardware

| Item | Value |
|---|---|
| Robot | Elephant Robotics MechArm 270 M5, 6 joints |
| Gripper | Vacuum pump with a suction cup, on or off |
| Camera | One OAK-D Lite, fixed on a stand, 640 × 480 at 30 fps |
| Scene | Artificial tree, grid, base plate, 3 3D-printed fruit boxes |
| Station inventory | 2 USB-C cables, 3 boxes, 1 base plate, 1 MechArm, 1 tree, 1 pump, 1 camera with cable, 1 grid |

The team must count the inventory at the start and end of every session. Missing items mean immediate disqualification.

## Software

| Item | Value |
|---|---|
| Bundle | `IMEChackathon2026/`, handed out by the mentors at the venue |
| Stack | Customised LeLab web UI on LeRobot v0.6.0 with a MechArm adapter |
| Python | 3.12, installed with `uv sync --locked` or `conda env create -f environment.yml` |
| Laptop | Ubuntu 24.04 (tested) or Windows, 10–15 GB free disk, internet during install |
| UI | `./launch.sh`, then `http://localhost:8000`; never expose the port |
| Camera device | `OAKD-Virtual` at index 9 on Linux, created by `scripts/oakd_bridge.py` |
| Serial port | `/dev/ttyACM0` on Ubuntu, CH9102 COM port on Windows |
| Robot screen | miniRoboFlow → Transponder → USB UART, must stay on "Atom: ok" |

## Data format

Each frame stores six joint angles plus the pump state in both `observation.state` and `action`, together with the camera images. A dataset therefore has 7-dimensional state and action and one camera, for example `standing_cam`.

Recording happens in LeLab: Dataset → Create new dataset, then teleoperate or hand-guide. Space or → ends an episode, ← discards and retries, Esc stops and keeps saved episodes.

| Teleoperation key | Action |
|---|---|
| W/S, A/D, Q/E | Move or rotate the end effector |
| R | Switch position and orientation mode |
| 1–6, then +/− | Select and step one joint |
| Z / X | Decrease or increase step size |
| P | Toggle the suction pump |
| Esc | Stop and return home |

## MechArm configuration

| Field | Default | Meaning |
|---|---|---|
| `port` | required | Serial port |
| `baudrate` | 115200 | Serial speed |
| `speed` | 5 | Servo speed 1–10 |
| `max_relative_target` | 2.0 | Maximum degrees per command |
| `calibration_verified` | false | Must be true to connect |
| `allow_experimental_motion` | false | Must be true to move |
| `pump_enabled` | false | Adds the pump to action and observation |
| `home_on_connect` | false | Move to the all-zero pose on connect |
| `policy_command_interval_s` | 0.3 | Delay between policy commands, avoids serial stalls |

Joint limits: J1 ±160°, J2 −75…90°, J3 −175…45°, J4 ±155°, J5 ±100°, J6 ±179.9°. There is no acknowledgement for sent angles, inverse kinematics runs in Python and loaded joints can sag about 1°.

## CLI path

```bash
uv pip install -e ./mecharm
lerobot-dataset-viz --repo-id local/my_dataset
lerobot-rollout --policy.path=<checkpoint>/pretrained_model --robot.type=mecharm270 \
    --robot.port=/dev/ttyACM0 --robot.calibration_verified=true --robot.policy_control=true
```

## Safety

| Rule | Detail |
|---|---|
| Roles | A security supervisor holds the arm; a robot controller teleoperates and unplugs |
| Power | The software stop is not an emergency stop; keep the power switch within reach |
| Hold the arm | Releasing servos or hand-guiding makes the arm fall under its own weight |
| Rollout | May move to the all-zero home pose first; keep people out of the workspace |
| Pump | Turning the pump off on connect, stop or exit drops any held fruit |
| Drift | A blocked arm or pose drift is a fault; do not raise speed or force |

## Consequences for our plan

| Finding | Consequence |
|---|---|
| The event stack is LeRobot v0.6.0 | Training uses the `imec` env built from the bundle's `uv.lock`, so checkpoints load on the laptops |
| The policy loop runs at 30 fps, but the adapter sends the latest target at most every 0.3 s, clamped to 2° from the measured pose | Top speed is about 7° per second per joint: record slow, smooth demonstrations and let ACT re-plan often |
| Recordings are encoded as h264 | Datasets from Windows, Mac and Ubuntu decode the same way on SageMaker |
| One fixed camera, name and resolution must match between recording and rollout | Never move the camera stand or rename `standing_cam` after recording starts |
| Datasets are recorded on the laptop under `HF_LEROBOT_HOME` | Push each dataset to the Hugging Face Hub or S3, then train on the A10G here |
| The pump is a binary channel inside the action | Check in the inspection report that the pump toggles at contact and stays on during the pull |
