# Event cheat sheet

Quick reference for the first hours of the apple-picking challenge. Robot, camera, software and data format are confirmed in `event_setup.md`.

## 1. Questions still open for the mentors

| Topic | Ask |
|---|---|
| Scoring | Points per apple? Penalty for picking a pear or orange, dropping fruit or touching the tree? Time limit? Number of attempts? |
| Test conditions | Is the fruit layout changed between runs? Same tree and lighting as practice? |
| macOS | Can teammates record on a Mac? The bundle documents only Ubuntu and Windows |
| Suction | Is there any vacuum or contact feedback, or only the commanded pump state? |
| Existing dataset | Is there an imec dataset recorded elsewhere? Where, which robot and camera, how many episodes? |
| Demo station | How much robot time per team? Can we record our own demonstrations on the event robot? |
| GPU | How do we access the Hugging Face GPUs? Do we upload datasets to the Hub? |

## 2. Dataset checklist, first 30 minutes

Run the inspection script, then watch at least five episodes end to end.

```bash
python "Physical AI hackathon/Scripts/inspect_dataset.py" <repo_id_or_folder> --out "Physical AI hackathon/Reports/<name>"
```

- [ ] Which observations exist: cameras, joint state, suction state?
- [ ] What the action means: joint targets, end-effector poses or velocities, and which channel is suction
- [ ] FPS, episode count and episode lengths; flag very short or very long episodes
- [ ] Action to state lag from the report; a large error on one channel usually marks the gripper or suction
- [ ] Grasp signature in the episode plots: the command closes but the measured value stops early because the object is in the way; look for the matching pattern on the suction or vacuum channel
- [ ] Are pears and oranges visible in the scene, and does the operator avoid them?
- [ ] Are there failed, hesitant or retried demonstrations?
- [ ] Is the camera view close to the event camera view?

## 3. Mismatch check: existing data vs event setup

| Compare | Why it matters |
|---|---|
| Robot model and joint layout | Joint-space actions do not transfer between different arms |
| Action space | Joint targets cannot be mixed with end-effector poses without conversion |
| Camera position, angle and lens | Vision policies are very sensitive to viewpoint |
| Lighting, background, tree and fruit look | Changes appearance, which hurts selectivity |
| FPS and control rate | A policy trained at one rate behaves differently at another |
| Suction hardware and signal | Different timing or thresholds change when the seal forms |

If the robot or action space differs, treat the existing data as a reference and plan to record new demonstrations on the event robot.

## 4. Policy choice

| Policy | Use when | Notes |
|---|---|---|
| ACT | First baseline | Fast to train, works with about 50 demonstrations |
| Diffusion Policy | Demonstrations solve the task in several different ways | Slower to train and run |
| SmolVLA | Selectivity depends on understanding "apple" from vision and language | Fine-tune the pretrained base; heavier than ACT |

Start with ACT, get one apple picked end to end, then decide whether to upgrade.

## 5. Recording good demonstrations

- Always include pears and oranges on the tree, and approach only apples.
- Vary which apple is picked and where it hangs.
- Approach the fruit straight on so the suction cup seals; pause briefly on contact, then pull away cleanly.
- Keep the same start pose and a consistent, smooth speed.
- Discard failed or messy episodes instead of keeping them.
- Record the same camera setup that will be used at test time.

## 6. Failure playbook

| Symptom | Likely cause | Check |
|---|---|---|
| Arm moves, misses the fruit by a constant offset | Camera moved or calibration differs from training | Compare a live frame with a training frame |
| Arm drifts or hesitates | Too few or inconsistent demonstrations, or a rate mismatch | Episode length spread; command rate vs dataset FPS |
| Picks pears or oranges | Not enough distractor examples, or colour change under event lighting | Do the demos show distractors? Compare lighting |
| Reaches the apple but no seal | Approach angle off, or suction timing wrong | Plot the suction channel; watch the final approach |
| Seals but drops the fruit | Pull-away too fast or at the wrong angle versus the magnet | Watch pull-away in the demos and in the policy run |
| Jerky motion | Action chunk boundaries or control lag | Try temporal ensembling or smaller chunks in ACT |
| Works in replay, fails live | Observation preprocessing differs: image size, channel order, normalisation | Log the live observation tensors and compare |
