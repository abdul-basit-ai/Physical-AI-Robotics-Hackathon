# Pilot recording guide

Step-by-step guide for the first two datasets: 5 keyboard episodes and 5 hand-guided episodes. Print it or keep it open at the station. The wider strategy is in `demonstration_plan.md`.

## 1. Where to place the suction cup

| Do | Avoid |
|---|---|
| Centre of the apple's widest face, on the side facing the robot and the camera | The stem dimple on top, the bottom, and the curved edges, where air leaks |
| Smooth skin with no seams, leaves or stickers under the cup | Pushing the apple: it can knock it off its magnet or trip the 15° safety stop |
| Approach straight at the apple centre, perpendicular to the skin | Approaching from an angle or sliding across the surface |
| Touch gently until the cup just compresses | Apples on the far side of the tree, or hidden behind other fruit, for the pilot |
| Pull back along the same line, away from the tree | Pulling sideways or down, which drops the apple |

Before recording, test each pilot apple once by hand: pull it off to feel which way the magnet releases, and check in Teleoperation that the pump lifts it. Skip apples that do not seal.

## 2. Prepare the station

1. Inventory count, power on, Connect test shows "Atom: ok".
2. Tape marks on the grid for the robot base, tree base and apple box. Take a reference photo of the camera view.
3. Lay out layout card L1 on the tree and photograph it. Number five reachable apples A1 to A5.
4. In Teleoperation, practise one keyboard pick and one hand-guided pick before recording anything.

## 3. Dataset settings in LeLab

| Setting | Keyboard dataset | Hand-guided dataset |
|---|---|---|
| Name | `apple_pilot_kb` | `apple_pilot_hand` |
| Robot | MechArm270 | MechArm270 |
| Task text | `Pick the apple and place it in the box` | `Pick the apple and place it in the box` |
| Episodes | 5 | 5 |
| Episode time | 120 s | 60 s |
| Reset time | 60 s | 60 s |
| Camera | `standing_cam`, 640 × 480, 30 fps | `standing_cam`, 640 × 480, 30 fps |
| Control | Teleoperation | Hand guiding |

The pump is always part of a MechArm recording; LeLab sets `pump_enabled=True` itself, so there is no pump option in the form. The pump starts off in every session. Switch it on with **P** at contact and off with **P** over the box. If **P** gives no suction, check the four pump wires (GND, 5V, G2, G5) against page 11 of `Attendees_guidelines.pdf`.

Episode time is a maximum; press **Space** as soon as the episode is done. During the reset time nothing is recorded, and **Space** skips the rest of the reset.

## 4. Reset between episodes

Nothing is recorded during the reset, so use it to set up the next episode.

1. Put the picked apple back on its exact spot from the L1 photo.
2. Bring the arm back to the home pose, all joints at 0°. Watch the joint gauges and get each joint within about 5° of zero. Hand guiding is the fastest way: the supervisor holds the arm, switch to Hand guiding, move it, then switch back to Teleoperation for keyboard episodes.
3. Check the pump is off and nobody's hand is in the camera view.

## 5. Keyboard episodes, `apple_pilot_kb`

Pick A1, A2, A3, A4, A5, one per episode.

| Phase | Keys | Step size | Notes |
|---|---|---|---|
| 1. Leave home | **Q/E** up, **W** forward | ×1 | Move into the free space in front of the tree |
| 2. Point the cup | **R** to orientation mode, tilt and turn until the cup faces the apple, **R** back | ×1 | In position mode the cup keeps this direction |
| 3. Line up | **A/D** sideways, **Q/E** height | ×1, then ×0.5 | Stop about 3 cm in front of the apple centre |
| 4. Go in | **W** | ×0.5 or ×0.25 | Stop as soon as the cup touches; pause 1 s |
| 5. Suction | **P** | | Hold still 1 s |
| 6. Pull off | **S** | ×0.5 | Straight back about 5 cm |
| 7. Carry | **S**, **A/D**, **Q/E** | ×1 | Same route to the apple box every time |
| 8. Release | **P** above the box | | Wait 1 s |
| 9. End | **Space** | | |

Keyboard rules:

- Hold keys for smooth motion instead of rapid tapping.
- Move one axis at a time and follow the same order every episode.
- Never use ×2 or ×3. The robot cannot move that fast when a policy drives it.

## 6. Hand-guided episodes, `apple_pilot_hand`

Pick the same A1 to A5 in the same order, so the two methods can be compared directly.

| Person | Job |
|---|---|
| Operator | Moves the arm by hand, says "contact" and "box" out loud |
| Supervisor | Ready to catch the arm; the arm goes limp as soon as hand guiding starts |
| Key presser | Presses **P** after "contact" plus 1 s and after "box" plus 1 s, and **Space** at the end |

| Phase | Timing | Notes |
|---|---|---|
| 1. Home to in front of the apple | About 8 to 10 s | Slow and steady, no sudden starts |
| 2. Final approach | About 3 s | Straight in at the apple centre, cup perpendicular to the skin |
| 3. Contact, pump on | Pause 1 s, **P**, hold 1 s | Keep the arm still while the pump grips |
| 4. Pull off | About 2 s | Straight back along the approach line |
| 5. Carry to box | About 6 to 8 s | Same route each time |
| 6. Release | **P**, wait 1 s | |
| 7. Back toward home, end | **Space** | Keep holding the arm |

Hand-guiding rules:

- Hold the forearm or wrist from behind or below, as seen from the camera, and keep your body out of the image.
- Keep your hand away from the apple and the cup so the camera sees the contact.
- Never let go of the arm while the servos are released.

## 7. After each episode

| Check | If it fails |
|---|---|
| Wrong fruit touched? | Press **←** to discard and redo |
| Seal held all the way to the box? | **←** |
| Collision, long hesitation, hand covering the apple? | **←** |
| All good | Note it in the log |

Log one row per kept episode:

| dataset | episode | apple | operator | notes |
|---|---|---|---|---|
| `apple_pilot_kb` | 0 | A1 | AB | slow seal |

## 8. Send the data

1. Find both folders under `HF_LEROBOT_HOME`, by default `~/.cache/huggingface/lerobot/local/`.
2. Zip each folder with its `meta/`, `data/` and `videos/` inside, and send them with the log and the L1 photo.
3. Upload to `s3://sagemaker-us-west-2-905180523122/Physical AI hackathon/Data/`, or push to the Hugging Face Hub from LeLab.
