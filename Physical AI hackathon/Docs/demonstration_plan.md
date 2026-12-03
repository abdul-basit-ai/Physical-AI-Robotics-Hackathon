# Demonstration plan

How we collect, compare and combine demonstrations for the apple-picking challenge. Demonstration quality decides the result more than the policy choice, so this plan is the main lever we control.

## 1. The physical setup

```text
                 ┌───────────────────────────┐
                 │      Artificial tree      │
                 │  apples, pears, oranges   │
                 │  held on by magnets       │
                 └─────────────┬─────────────┘
                               │
   OAK-D Lite on stand         │           Fruit boxes (3)
   fixed third-person view ──▶ ●  MechArm 270 M5  ──▶  apple box
                               │  suction cup on joint 6
              ─────────────── base plate + grid ───────────────
```

| Element | Fact that matters for demonstrations |
|---|---|
| Robot | 6 joints, absolute joint angles in degrees, joint limits in `event_setup.md` |
| Gripper | Suction pump, on or off, toggled with **P** |
| Camera | One fixed OAK-D Lite, 640 × 480 at 30 fps; the only visual input the policy gets |
| Tree | Fruit is magnetic, so it detaches with a straight pull and can be moved to new positions |
| Boxes | Destination for picked apples; keep one fixed box as the apple box |
| Grid and base plate | Fixed reference to put the tree, boxes and robot in the same place every time |

## 2. What the recording code actually stores

Read from `lelab/record.py` and `mecharm/mecharm270.py` in the organiser bundle.

| Fact | Consequence |
|---|---|
| Every frame at 30 fps stores `observation.state` and `action`, each 6 joints plus pump, plus the camera image | Velocity or end-effector actions are not recorded; anything else we derive on SageMaker |
| **Keyboard mode**: `action` is the last commanded joint target, which jumps in steps (5 mm or 3° in Cartesian mode, 1° in joint mode) and stays constant between key presses | Clean intent signal, operator out of view, but motion is stepwise and slow |
| **Hand-guiding mode**: `action` is the measured joint position of the same frame | `action` equals `observation.state`, so a policy can learn to stand still. We fix this on SageMaker by using a future state as the action |
| Mode can be switched during an episode | Mixed demos are possible: hand for the long move, keyboard for the final alignment |
| Rollout first moves to the all-zero home pose, then sends a target at most every 0.3 s, each clamped to 2° from the measured pose | Every demo must start from home, and robot motion during rollout tops out around 7° per second per joint |
| Rollout turns the pump on above 0.6 and off below 0.4, and stops if a joint is 15° from its command | Pump switches must be clear and deliberate; collisions in demos teach the policy to collide |
| Default episode 30 s, reset 10 s | Set episode time to 60 s and end early with **Space** |

## 3. Demonstration methods

| Id | Method | Recorded action | Strengths | Weaknesses | Our processing |
|---|---|---|---|---|---|
| K | Keyboard, Cartesian position mode (W/S, A/D, Q/E) | Commanded joint target | No human in the image, exact and repeatable, intent leads state | Slow, stepwise, discontinuous motion | Use as recorded; check that step speed stays under the rollout limit |
| H | Hand guiding, servos released | Measured joints, identical to state | Smooth, natural, fast to record, many episodes per hour | Hand and arm of the operator appear in the camera; action has no lead; arm falls when released | Replace `action[t]` with `state[t + k]` for k of about 4 to 10 frames, picked from the data |
| M | Mixed: hand guiding to the fruit, keyboard for final alignment and pump | Measured joints, then commanded targets | Fast approach with a precise and visible final approach | Mode switch must be done safely; two kinds of motion in one episode | Shift only the hand-guided segments |
| R | Recovery, keyboard or mixed | As above | Teaches correction from bad states the policy will reach | Takes thought to set up | Same as the method used |
| D | Correction round after a policy test | As above | Covers the exact states where our policy fails | Needs a trained policy first | Same as the method used |

Velocity or delta actions: the robot only accepts absolute joint targets at rollout, so we record absolute targets and derive deltas on SageMaker for analysis. Training on deltas needs a policy plugin that adds them back to the state, so it is a later experiment, not a recording choice.

## 4. Episode protocol

One apple per episode, with the other fruit always present.

| Step | What the operator does | Why |
|---|---|---|
| 1. Start | Arm within about 5° of the all-zero home pose, set during the reset time; pump off | Rollout starts from home, and episodes do not return home by themselves |
| 2. Approach | Move toward the chosen apple at a calm, steady speed, avoiding other fruit and branches | Speed must be reachable at rollout |
| 3. Align | Point the suction cup straight at the apple centre, a few centimetres away | A straight approach gives a reliable seal |
| 4. Contact | Move in until the cup touches; pause about 1 s | The pause marks the contact state clearly |
| 5. Suction | Press **P**; hold still about 1 s | Gives the policy a clean pump-on moment |
| 6. Detach | Pull straight back along the approach line | The magnet releases cleanly; sideways pulls drop fruit |
| 7. Carry | Move to the apple box along a similar path every time | Consistent paths train faster |
| 8. Release | Pause above the box, press **P**, wait about 1 s | Clean pump-off moment |
| 9. Finish | Move back toward home and press **Space** | Clear episode end |

Discard the episode with **←** if the arm touches a pear or orange, the seal fails, the fruit drops, the arm collides, it pauses for more than about 3 s, or a hand covers the apple in the image.

## 5. Scene variation

| Keep fixed across all sessions | Vary on purpose |
|---|---|
| Camera stand, angle and name `standing_cam` | Which apple is picked: top, bottom, left, right, front, back of the tree |
| Robot base, tree base and box positions, marked with tape on the grid | Apple positions on the tree, using numbered layout cards |
| Resolution 640 × 480 at 30 fps | Distractor placement, including pears and oranges right next to apples |
| Pump enabled, start at home | Number of apples left on the tree, by picking a layout down one apple at a time |
| Task text `Pick the apple and place it in the box` | Operator, once each operator has a few clean practice runs |

Layout cards: photograph and number about 8 layouts before recording. Use 6 for training and keep 2 only for testing, so we can measure generalisation and not memorisation.

## 6. Special demonstration sets

| Set | Size | How to record |
|---|---|---|
| Recovery | 15 to 20 episodes | During the reset, park the arm in an off-nominal pose: next to a pear, slightly misaligned, too close. Start the episode there and show a calm correction and a normal pick |
| Retry | 5 to 10 episodes | Approach, make a deliberate near-miss, back off, re-align and pick |
| Nothing to pick | 5 episodes | Only pears and oranges on the tree; the arm stays at home or returns home; short episodes |
| Correction round | 15 to 30 episodes | After a policy test, recreate the states where it failed and demonstrate the right move from there |

## 7. Datasets and logging

One dataset per method and batch, so each can be inspected and compared on its own, then merged.

| Dataset | Content |
|---|---|
| `apple_pilot_kb` | 5 keyboard episodes to validate the pipeline, see `pilot_recording_guide.md` |
| `apple_pilot_hand` | 5 hand-guided episodes on the same apples, see `pilot_recording_guide.md` |
| `apple_kb_v1` | Keyboard demonstrations |
| `apple_hand_v1` | Hand-guided demonstrations |
| `apple_mix_v1` | Mixed demonstrations |
| `apple_recovery_v1` | Recovery and retry sets |
| `apple_dagger_v1` | Correction round after the first policy test |

Keep a log row per episode and send it with the dataset:

| Column | Example |
|---|---|
| dataset | `apple_kb_v1` |
| episode | 12 |
| method | K, H, M, R, D |
| layout | L3 |
| target apple | top left |
| operator | initials |
| outcome | kept or discarded |
| notes | pear very close, slow seal |

## 8. Experiments

Same training recipe for every comparison: ACT, the same steps, and the same number of episodes per dataset.

| Experiment | Training data | Question it answers |
|---|---|---|
| E1 | `apple_kb_v1` | Baseline from keyboard demos |
| E2 | `apple_hand_v1` as recorded | Does action equal to state make the policy stall? |
| E3 | `apple_hand_v1` with future-state actions | Does shifting fix hand-guided data? |
| E4 | Keyboard plus shifted hand | Does combining methods beat either alone? |
| E5 | E4 plus recovery | Do recovery demos reduce stuck or wrong picks? |
| E6 | E5 plus correction round | Does targeted data fix the remaining failures? |
| E7 | Best data with SmolVLA | Does a vision-language policy improve selectivity? |

Evaluation protocol on the robot, identical for every model:

| Item | Rule |
|---|---|
| Trials | 10 per model: 2 on each of the 3 training layouts and 2 on each of the 2 held-out layouts |
| Success | Apple lands in the apple box |
| Errors | Wrong fruit touched, wrong fruit picked, seal failure, drop, safety stop, timeout |
| Time | Seconds from start to apple in box |
| Video | A phone clip of every trial |

## 9. Session plan

| Phase | Goal | Volume | Send to SageMaker |
|---|---|---|---|
| 0. Pilot | Check the whole loop: record, send, inspect, train, roll out | 5 K and 5 H episodes | Immediately |
| 1. Keyboard baseline | Data for E1 | 40 episodes | As soon as done |
| 2. Hand guiding | Data for E2 and E3 | 40 episodes | As soon as done |
| 3. Mixed and recovery | Data for E4 and E5 | 20 mixed, 20 recovery and retry | As soon as done |
| 4. First robot tests | Run E1 to E5 with the evaluation protocol | 10 trials per model | Results and videos |
| 5. Correction round | Data for E6 | 15 to 30 episodes | As soon as done |

Rough throughput: a keyboard episode with reset takes about 1.5 minutes, a hand-guided one about 1 minute, so a 40-episode batch takes 40 to 60 minutes. Training runs here in parallel while the next batch is recorded.

## 10. Roles during recording

| Role | Job |
|---|---|
| Operator | Drives the arm, keyboard or hand |
| Safety supervisor | Holds the arm whenever servos are released, keeps the power switch in reach |
| Pump and keys | Presses **P**, **Space** and **←** during hand guiding, because the operator's hands are on the arm |
| Scene manager and logger | Resets fruit to the layout card, fills in the log and reviews each episode |

## 11. What SageMaker does with each dataset

1. Inspection report: episode lengths, pump timing, action-to-state lag, joint speed against the 7° per second rollout limit, idle time, discarded-looking episodes.
2. For hand-guided data, choose the future-state shift from the measured motion and build the shifted copy.
3. Train a 1000-step check, then the full run, with the same recipe for every experiment.
4. Return the checkpoint zip and the exact `lerobot-rollout` command.
