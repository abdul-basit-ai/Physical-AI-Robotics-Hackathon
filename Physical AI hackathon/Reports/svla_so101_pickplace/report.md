# Dataset inspection: `lerobot/svla_so101_pickplace`

## Overview

| Field | Value |
|---|---|
| Format version | v3.0 |
| Robot type | so100_follower |
| Episodes | 50 |
| Frames | 11939 |
| FPS | 30 |
| Duration | 6.6 min |
| Cameras | `observation.images.up`, `observation.images.side` |

## Features

| Key | Type | Shape |
|---|---|---|
| `action` | float32 | [6] |
| `observation.state` | float32 | [6] |
| `observation.images.up` | video | [480, 640, 3] |
| `observation.images.side` | video | [480, 640, 3] |
| `timestamp` | float32 | [1] |
| `frame_index` | int64 | [1] |
| `episode_index` | int64 | [1] |
| `index` | int64 | [1] |
| `task_index` | int64 | [1] |

## Tasks

- pink lego brick into the transparent box

## Episode lengths

| Min | Median | Max | Std |
|---|---|---|---|
| 6.1 s | 7.7 s | 10.2 s | 1.0 s |

![Episode lengths](episode_lengths.png)

## `action` statistics

| Dim | Min | Max | Mean | Std |
|---|---|---|---|---|
| shoulder_pan.pos | -93.456 | 88.015 | 8.021 | 44.563 |
| shoulder_lift.pos | -100.000 | 8.126 | -55.962 | 36.485 |
| elbow_flex.pos | 12.972 | 100.000 | 65.256 | 29.012 |
| wrist_flex.pos | 33.532 | 99.490 | 69.182 | 13.238 |
| wrist_roll.pos | -92.772 | -20.000 | -53.420 | 17.764 |
| gripper.pos | 0.000 | 32.998 | 6.849 | 8.999 |

## `observation.state` statistics

| Dim | Min | Max | Mean | Std |
|---|---|---|---|---|
| shoulder_pan.pos | -92.655 | 88.104 | 7.987 | 44.492 |
| shoulder_lift.pos | -98.911 | 8.794 | -55.181 | 36.827 |
| elbow_flex.pos | 16.809 | 99.372 | 66.776 | 27.708 |
| wrist_flex.pos | 34.040 | 98.643 | 69.252 | 13.013 |
| wrist_roll.pos | -92.283 | -20.195 | -53.439 | 17.703 |
| gripper.pos | 1.208 | 32.685 | 8.112 | 8.405 |

## How actions relate to state

For each dimension, the lag in frames at which `action[t]` best matches `observation.state[t + lag]`. A consistent small lag means actions are position targets the robot follows. A large error means the robot does not track the command, for example a gripper or suction channel.

| Dim | Best lag (frames) | Best lag (ms) | Error at best lag | Error at lag 0 |
|---|---|---|---|---|
| shoulder_pan.pos | 4 | 133 | 0.261 | 4.140 |
| shoulder_lift.pos | 4 | 133 | 0.888 | 3.834 |
| elbow_flex.pos | 4 | 133 | 1.912 | 3.631 |
| wrist_flex.pos | 4 | 133 | 0.374 | 2.208 |
| wrist_roll.pos | 4 | 133 | 0.178 | 1.659 |
| gripper.pos | 4 | 133 | 1.549 | 2.336 |

## Episode plots

![Episode 0](episode_000.png)

![Episode 1](episode_001.png)

![Episode 2](episode_002.png)

## Possible issues

- None detected by automatic checks. Still watch a few episodes before training.
