# Worklog

## Goal

Physical AI & Robotics Hackathon workspace. GitHub exposes the project folders at the repository root. The S3 working store retains its `Physical AI hackathon/` prefix.

Challenge (imec): teach a robot arm with a suction gripper to pick only apples from an artificial tree with magnetically attached apples, pears and oranges, using learning from demonstration. Source: `Docs/challenge_briefing.md`.

## Current instructions

- All agents follow `AGENTS.md` in this folder.
- No comments in any file.
- Keep S3 in sync with every change.
- Push to GitHub only when the user asks.
- Keep the workspace beautiful as it grows; follow the presentation standards in `AGENTS.md`.
- Manage storage: big files on the SageMaker volume, check with `Scripts/check_storage.sh`, warn the user early so they can resize.
- Working loop agreed on 2026-12-03:
  1. The user shares the `IMEChackathon2026` launch bundle so the env can match its requirements.
  2. The user records demonstrations on the robot and sends the dataset.
  3. Claude inspects the dataset, trains a policy on the A10G and hands back a checkpoint.
  4. The user tests the checkpoint on the robot and reports feedback.
  5. Claude adjusts the data advice or the training and repeats from step 2 or 3.

## Owners

- Codex owns the requested GitHub layout update and path verification.

- Manager: Claude (main session)

## Unfinished work

- [x] Record organiser confirmations for robot, camera, software and data format in `Docs/event_setup.md`
- [ ] Record scoring and test conditions when the mentors confirm them
- [x] Receive the `IMEChackathon2026` launch bundle and read its `pyproject.toml`, `uv.lock`, `environment.yml`, `README.md` and MechArm adapter
- [x] Build a LeRobot v0.6.0 env on SageMaker from the bundle's `uv.lock` and pass a 20-step ACT test
- [x] Write the demonstration collection plan in `Docs/demonstration_plan.md`
- [x] Write the station guide for the pilot in `Docs/pilot_recording_guide.md`
- [ ] Receive `apple_pilot_kb` and `apple_pilot_hand`, inspect them and train an ACT check
- [ ] Add future-state action shifting for hand-guided datasets and joint-speed checks to the inspection tooling
- [ ] Run experiments E1 to E7 from the demonstration plan as datasets arrive
- [ ] Ask the mentors whether macOS works for recording; the bundle documents only Ubuntu and Windows
- [ ] Run `Scripts/inspect_dataset.py` on the first recorded MechArm dataset or an existing imec dataset
- [ ] Discuss next steps for the challenge with the user
- [ ] Add subfolders (Data, Model, ...) when the user requests them
- [ ] User to rotate the GitHub and Hugging Face tokens after the event, since both were pasted in chat
- [x] Pre-event prep on 2026-12-03:
  - [x] Install LeRobot 0.7.0 in a Python 3.12 conda env at `/home/ec2-user/SageMaker/envs/lerobot` and confirm GPU
  - [x] Write a dataset inspection script and run it on `lerobot/svla_so101_pickplace`
  - [x] Run a short ACT training test to prove the data to GPU to checkpoint pipeline
  - [x] Write a one-page event cheat sheet in `Docs/`
- [x] Full LeRobot health check and storage management setup

## Decisions

- The user requested that GitHub open directly to the project folders. Move `Docs/`, `Reports/`, `Scripts/` and `pick_assist/` to the root, and preserve the original workspace guide under `Docs/project_workflow.md`. Keep the S3 working-store prefix for SageMaker workflows.

- Main folder is `Physical AI hackathon/`; `AGENTS.md`, `README.md` and `worklog.md` live at its root. Reason: the user wants one organized main directory that all agents follow.
- S3 is the working store, GitHub is updated only on request. Consequence: GitHub may lag behind S3.
- Initial commit was attributed to the unrelated GitHub user `noreply` because of a wrong author email. Rewrote it with `178167554+abdul-basit-ai@users.noreply.github.com` and force-pushed to `main` on user request. Local repo git config now uses this email for all future commits.
- Stale `noreply` and `claude` entries persisted in the old repo's contributor list. User deleted the old repo and recreated it under the same name. Consequence: old commits `1fc28bf` and `7079ec3` no longer exist on GitHub.
- No Co-Authored-By trailers or other identities in commits; author is always `abdul-basit-ai <178167554+abdul-basit-ai@users.noreply.github.com>`. Reason: user does not want any contributor other than themselves.
- Work is committed on top of the user's own `Initial commit` (`c340727`) in the new repo, without force-push. Reason: keep the user's commit and avoid rewriting history.
- User asked that the workspace stays beautiful as content is added. Turned this into concrete presentation standards in `AGENTS.md` and restructured `README.md` with a structure tree, folder table, workflow and locations. Consequence: every new folder needs its own README and a matching update to the main README tree and table.
- Saved the user-pasted briefing verbatim as `Docs/challenge_briefing.md` with a `Docs/README.md`. Reason: the Notion page renders only in a browser and API access was denied, so the pasted text is the canonical copy for all agents.
- Pre-event prep focused on tooling readiness, a reusable inspection script, a pipeline smoke test and a cheat sheet. Simulation training was skipped. Reason: too little time, and the robot and data format will be confirmed at the event.
- LeRobot env, datasets, training outputs and caches live on `/home/ec2-user/SageMaker`, which has 4.6 TB free. Reason: the root disk is about 80% full. LeRobot 0.7.0 needs Python 3.12 or newer, while system Python is 3.10.
- Practice dataset is `lerobot/svla_so101_pickplace`: 50 episodes, 11939 frames, 30 fps, cameras `up` and `side` at 640x480, 6-dim state and action, robot `so100_follower`, 86 MB. Reason: official Hugging Face pick-and-place dataset, closest public match to the challenge.
- Inspection reports are kept in the workspace `Reports/` folder. Reason: keeps S3 and the README tree consistent.
- Training runs with `LD_LIBRARY_PATH` unset. Reason: the SageMaker CUDA 13.2 library path shadows the cuDNN bundled with torch 2.15 and causes `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. Consequence: every training or inference command must use `Scripts/train_policy.sh` or unset the variable itself.
- LeRobot 0.7.0 needs `lerobot[dataset,training]`, and has no `--wandb.*` or `--eval_freq` options. Consequence: older tutorials need adjusting.
- `Scripts/train_policy.sh` defaults to 1000 steps, about 3 minutes on the A10G, at the user's request. Reason: runs are experiments for now. Consequence: real training runs must pass a larger step count explicitly. Environment checks use 20 steps only.
- Hugging Face login is stored in the default token file `~/.cache/huggingface/token` and never written into the workspace. `train_policy.sh` sets `HF_HUB_CACHE` instead of `HF_HOME`. Reason: moving `HF_HOME` hides the token from training jobs.
- Experiment tracking uses `trackio` through the Hugging Face account. Weights & Biases is not needed because LeRobot 0.7.0 has no W&B option.
- Deleted the ACT smoke run (591 MB) on user request. Reason: it only proved the pipeline; real work uses different data.
- Purged the 8.3 GB pip cache from the root disk and pointed pip (env-local `pip.conf`) and torch caches at `/home/ec2-user/SageMaker/cache`. Reason: the installs had pushed the root disk from 84% to 88%. Consequence: root disk is back to 80% and future installs do not grow it.
- User uploaded two organiser PDFs to S3 `Docs/`. Kept them under their original names, mirrored them locally and summarised them in `Docs/event_setup.md`. Reason: original names match what the mentors refer to; the summary is the readable version for all agents.
- Event robot is a MechArm 270 M5 with a binary suction pump and one OAK-D Lite camera at 640 × 480, 30 fps. State and action are 7-dim: six joint angles plus pump. The robot-specific adapter comes only in the mentors' `IMEChackathon2026` bundle. Consequence: no robot extras to install from LeRobot itself.
- The event stack is LeRobot v0.6.0 while the SageMaker env is 0.7.0. Consequence: train with a matching v0.6.0 env once the bundle's `uv.lock` is available, so checkpoints load on the laptop.
- Team workflow: teammates record on their Windows or Mac laptops and send datasets to the user, Claude trains on SageMaker, the user sends checkpoints back and relays robot feedback. Consequence: all recordings must share camera name, resolution, pump setting and task text so they can be merged.
- Rollout behaviour read from `mecharm270.py`: the policy loop runs at 30 fps, but a joint command is sent at most every 0.3 s, each step is clamped to 2° from the measured pose, pump turns on above 0.6 and off below 0.4, and a 15° tracking error stops the arm. Consequence: maximum speed is about 7° per second per joint; teammates should record slow, smooth demonstrations, and ACT should re-plan often instead of executing long chunks.
- LeLab records video with h264. Reason found in `record.py`. Consequence: datasets from any OS decode the same way here.
- Training env `imec` built from the bundle with `uv sync --locked`, uv installed in `/home/ec2-user/SageMaker/cache/uvtool`, uv cache and Python on the SageMaker volume. Reason: checkpoints must load on the event laptops running LeRobot 0.6.0. Consequence: `train_policy.sh` now defaults to `imec`; the 0.7.0 `lerobot` env stays for inspection.
- torchcodec 0.11.1 in `imec` needs FFmpeg 4 to 8, the system has none and the `lerobot` env ships FFmpeg 9. Installed FFmpeg 7.1 alone in `/home/ec2-user/SageMaker/envs/ffmpeg7`; `train_policy.sh` sets `LD_LIBRARY_PATH` to its `lib`. This also keeps the system CUDA path out, so the cuDNN fix still holds.
- Bundle zip stays at `s3://.../Physical AI hackathon/IMECHackathon2026-software.zip` as uploaded by the user, extracted to `/home/ec2-user/SageMaker/bundle`. Reason: the bundle is third-party code full of comments, so it stays outside the workspace. Deleted the `env_check_imec` test run after it passed.
- Demonstration collection is the main focus, at the user's request. `lelab/record.py` shows keyboard actions are commanded targets, while hand-guided actions equal the measured state of the same frame. Consequence: hand-guided data gets future-state actions on SageMaker. Every method gets its own dataset, so methods can be compared and merged. Two layouts are held out for evaluation.
- Pilot is split into `apple_pilot_kb` and `apple_pilot_hand` on the same five apples. Reason: each method can be inspected alone and compared directly. LeLab hard-codes `pump_enabled=True` for MechArm recording, and episodes do not return home by themselves. Consequence: the guide tells operators to toggle the pump with **P** and to bring the arm home during the reset time.
- Storage thresholds: warn at 80%, stop at 95%. `train_policy.sh` refuses to start at the stop level. Reason: the user wants to be warned early so they can resize the volume beyond 4.6 TB.

## State

- Flattened the GitHub project layout and updated relative documentation links and commands. Scripts, reports, and binary assets retain their original contents.

- Working local clone: `~/repos/newcheck/r`. Old local clone `~/repos/hack` is obsolete.
- Workspace contents: `README.md`, `AGENTS.md`, `worklog.md`, `Docs/` (briefing, event setup, cheat sheet, two organiser PDFs), `Reports/` (practice dataset report), `Scripts/` (`check_storage.sh`, `inspect_dataset.py`, `train_policy.sh`). Local and S3 are identical.
- GitHub `main`: `c340727` Initial commit by the user, `d6fb981` with README, AGENTS.md and worklog.md, then a push on 2026-12-03 at the user's request with Docs, Reports, Scripts and all updates. GitHub matches S3 at that point; the bundle zip stays on S3 only.
- GitHub collaborators on the new repo: abdul-basit-ai (admin) only. Mubeen220 is no longer a collaborator because the repo was recreated.
- Compute: NVIDIA A10G 24 GB, 4 vCPU, 15 GB RAM.
- LeRobot env healthy: Python 3.12.16, LeRobot 0.7.0, torch 2.15.0 with CUDA 13.2, torchcodec 0.17.0, FFmpeg 9.1, transformers 5.22.2, datasets 5.2.0. `pip check` clean. Video decoding works. Policies act, diffusion, smolvla, pi0 and pi05 import. Gamepad support (pygame 2.6.1) works. Extras: dataset, training, smolvla, dataset-viz, gamepad, kinematics.
- Practice dataset findings: actions are joint position targets leading state by 4 frames (133 ms) on every joint; grasp shows as gripper command closing while measured position stops at about 7; no automatic issues. Report in `Reports/svla_so101_pickplace/`.
- ACT smoke test passed before deletion: 300 steps, batch 8, loss 13.45 to 3.06, about 6.2 steps per second, 3.7 GB GPU memory.
- Training env `imec` healthy: LeRobot 0.6.0, torch 2.11.0+cu128 with CUDA available, ACT 20-step test saved a full checkpoint. Size 7.9 GB, plus 0.6 GB for `ffmpeg7`.
- PDF reading: PyMuPDF installed separately in `/home/ec2-user/SageMaker/cache/pdftools`, outside the LeRobot env; `pip check` on the env stays clean.
- Hugging Face: logged in as `abdul-basit-ai` with a write token named `physicalai`; visible from the training environment.
- Storage: root disk 80% used, 22 GB free, mostly pre-existing `anaconda3` (29 GB). SageMaker volume 1% used, 18 GB of 4.9 TB, mostly the `imec` and `lerobot` envs. No training runs on disk.
