# Learning to pick apples from human demonstrations

**Apple Picking · Challenge 2, Benelux Robotics Hackathon 2026**  
*imec and Wageningen University & Research · Eindhoven · 3–4 December 2026*

![LeRobot 0.6.0](https://img.shields.io/badge/LeRobot-0.6.0-ffcc4d)
![Robot: MechArm 270 M5](https://img.shields.io/badge/robot-MechArm%20270%20M5-555555)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)

**The challenge.** Pick apples from an artificial tree with a vacuum gripper, place them in a box, and leave the pears and oranges in place. The arm needs to line up the suction cup, make a seal, and detach the apple without disturbing nearby fruit. [Hackathon brief](https://luma.com/hdg4ktrb)

**Our approach.** We guided a MechArm 270 M5 by hand and recorded camera frames, joint angles, and pump state. With around **80 hand-guided demonstrations** for the main study, we used LeRobot to train and compare **SmolVLA, ACT, and Diffusion Policy**. The learned policies use a fixed OAK-D Lite camera and the arm’s joint readings to predict how to move and when to activate the pump.

**Why imitation learning?** Showing the arm a pick gives the policy examples of the approach angle, suction timing, and pull-away motion in one pass. That made it practical to teach and test the behavior with a small dataset during the two-day hackathon.

## At a glance

| | |
|---|---|
| 🏆 **Best policy** | SmolVLA V4 reached **1.16°** mean joint error and **6.4 mm** cup-tip error near the grasp in held-out replay |
| **Dataset** | V4 contains **72 episodes**, with **57** for training and **15** held out |
| **What improved** | Training on V4 cut held-out joint error by roughly half across all three policy families |
| **Compute** | **25 jobs** used **19.3 GPU hours**, including **9.9 hours** on an NVIDIA H200 |

<p align="center">
  <img src="apple_il/results/v4/V4_cup_path.png" width="760" alt="Human and SmolVLA V4 suction-cup paths with pump timing on held-out demonstration N-1">
</p>

**Fig. 4.** SmolVLA V4’s suction-cup path compared with the human demonstration on N-1, its hardest held-out grasp. The lower panel shows pump timing.

## Results on 15 unseen V4 demonstrations

Each checkpoint replayed the same held-out demonstrations. Lower error means the predicted motion followed the demonstration more closely. The robot footage below shows a pick on the physical setup.

| Policy | Trained on | GPU | Joint error | Cup-tip error at grasp |
|---|---|---|---:|---:|
| **SmolVLA** | V4 | H200 | **1.16°** | **6.4 mm** |
| SmolVLA | V10, V3 + corrected V1/V2 | H200 | 1.66° | 8.0 mm |
| ACT, chunk 50 + augmentation | V4 | H200 | 1.68° | 9.5 mm |
| Diffusion, 10 DDIM steps | V4 | H200 | 1.99° | 13.8 mm |
| SmolVLA | V3 | A100 | 2.11° | 9.2 mm |
| ACT, chunk 50 + augmentation | V3 | H200 | 3.58° | 17.0 mm |
| Diffusion, 10 DDIM steps | V3 | A100 | 3.94° | 28.4 mm |

<table>
  <tr>
    <td width="50%"><img src="apple_il/results/v4/V2_heldout_accuracy.png" alt="Held-out joint error by policy family and joint"><br><b>Fig. 1</b> Training on V4 cut joint error by roughly half across all three families.</td>
    <td width="50%"><img src="apple_il/results/v4/V1_validation_curve.png" alt="Held-out error at each saved checkpoint"><br><b>Fig. 2</b> Dashed lines mark the best V3 model in each family.</td>
  </tr>
  <tr>
    <td colspan="2"><img width="720" src="apple_il/results/v4/V3_per_demo.png" alt="Joint and cup-tip error for each held-out demonstration"><br><b>Fig. 3</b> Recording N produced the largest errors across the models.</td>
  </tr>
  <tr>
    <td width="50%"><img src="apple_il/results/v4/V5_transfer.png" alt="Joint error when V3 and V4 models are tested on the other setup"><br><b>Fig. 5</b> V3 models transferred better to V4 than V4 models did to V3.</td>
    <td width="50%"><img src="apple_il/results/v4/V6_gap_speed.png" alt="Training and held-out error alongside inference time"><br><b>Fig. 6</b> SmolVLA stayed within the 333 ms re-planning budget on the station Mac.</td>
  </tr>
</table>

See [full figure captions](apple_il/results/v4/FIGURES.md), [summary metrics](apple_il/results/v4/summary.csv), [per-demonstration scores](apple_il/results/v4/per_episode.csv), and [checkpoint scores](apple_il/results/v4/scores_by_checkpoint.csv).

## Watch the arm pick

<table>
  <tr>
    <th width="34%">Teaching the pick</th>
    <th width="33%">The learned pick</th>
    <th width="33%">The policy’s view</th>
  </tr>
  <tr>
    <td><img src="media/human_demonstration.gif" alt="A teammate guides the arm by hand to pick an apple from the artificial tree"></td>
    <td><img src="media/policy_rollout.gif" alt="The arm uses its suction cup to pull an apple off its magnet"></td>
    <td><img src="media/policy_camera_view.gif" alt="Fixed OAK-D Lite camera view of the same policy rollout"></td>
  </tr>
  <tr>
    <td><sub>A hand-guided V4 demonstration from the OAK-D Lite (2.5×).</sub></td>
    <td><sub>The arm reaches, seals the cup, and pulls the apple off its magnet (1.6× and 2.6×).</sub></td>
    <td><sub>The same pick from the policy’s only camera (1.3×).</sub></td>
  </tr>
</table>

## Method

```mermaid
flowchart LR
    subgraph S1["1 Record"]
        direction TB
        A["Hand-guided<br/>demonstrations"] --> A1["OAK-D Lite camera<br/>joints and pump<br/>30 fps"]
    end
    subgraph S2["2 Prepare"]
        direction TB
        B["8-frame<br/>action lead"] --> B1["Wrist hold<br/>one task text"] --> B2["57 train<br/>15 held out"]
    end
    subgraph S3["3 Train on H200"]
        direction TB
        C1["SmolVLA"]
        C2["ACT"]
        C3["Diffusion Policy"]
    end
    subgraph S4["4 Evaluate"]
        direction TB
        D1["Replay unseen<br/>demonstrations"] --> D2["Joint error<br/>cup-tip error<br/>re-plan time"]
    end
    subgraph S5["5 Deploy"]
        direction TB
        E1["MechArm<br/>270 M5"] --> E2["Re-plan every<br/>10 frames<br/>(0.33 s)"]
    end
    S1 --> S2 --> S3 --> S4 --> S5
    classDef step fill:#ffffff,stroke:#257de0,stroke-width:1.5px,color:#191919
    classDef best fill:#257de0,stroke:#257de0,color:#ffffff
    class A,A1,B,B1,B2,C2,C3,D1,D2,E1,E2 step
    class C1 best
    style S1 fill:#f4f8fd,stroke:#c2c2c2
    style S2 fill:#f4f8fd,stroke:#c2c2c2
    style S3 fill:#f4f8fd,stroke:#c2c2c2
    style S4 fill:#f4f8fd,stroke:#c2c2c2
    style S5 fill:#f4f8fd,stroke:#c2c2c2
```

- **Record.** A teammate guided the arm while LeLab captured six joints, pump state, and a single camera stream at 30 fps. V4 recordings A–K supplied 57 training episodes. L, L1, M, M1, and N supplied 15 held-out episodes. See the [split recipe](apple_il/v4_recipe.json).
- **Prepare.** Hand guiding records the arm’s current pose. We shifted the action labels eight frames ahead so each frame teaches the arm where to move next. See [dataset preparation](apple_il/prepare_dataset.py).
- **Train.** We ran the three policy families as Hugging Face Jobs using the same LeRobot commit as the robot station, so the resulting checkpoints could load there directly. See the [experiment runner](apple_il/run_experiments.py).
- **Evaluate.** We replayed held-out demonstrations with the rollout’s re-planning interval. We measured joint error, calculated cup-tip error from the robot model, and timed re-planning on the station Mac. See [replay evaluation](apple_il/eval_replay.py).

## The path to V4

We used 20 runs on V3 (18 training and 3 held-out demonstrations) to refine the training recipe, then retrained the strongest variant of each policy on V4.

The arm’s joint zero was miscalibrated during V1 and V2, adding a fixed offset to the recorded angles. We used the camera footage to recover those angles and combined the corrected recordings with V3 to build **V10**. See the [V10 dataset builder](apple_il/build_v10.py).

| Step on V3 | Held-out error | Lesson |
|---|---|---|
| First ACT model | 6.31° | Starting point |
| + 8-frame action lead, wrist fix | 4.91° | Targets should lead the motion |
| + ACT chunk 20 instead of 100 | 3.76° | Shorter chunks followed the demonstrations more closely |
| + image augmentation | 3.27° | Augmentation helped on the small dataset |
| SmolVLA instead of ACT | 2.72° | The pretrained model tracked the demonstrations more closely |
| + augmentation, 3 seeds | **2.01° ± 0.02** | Results were consistent across seeds |
| + 45 corrected V1/V2 demos (V10) | 1.42° | Video helped recover miscalibrated recordings |

| GPU | Jobs | GPU hours | Used for |
|---|---|---|---|
| **NVIDIA H200** | 10 | **9.9** | all V4 policies, SmolVLA augmentation runs, recovered-data run |
| NVIDIA A100 | 9 | 7.1 | first SmolVLA and Diffusion runs, 40k-step and resumed runs |
| NVIDIA A10G | 2 | 1.3 | first ACT runs |
| NVIDIA RTX Pro 6000 | 4 | 1.0 | ACT chunk and regularisation sweeps |

A 20k-step run on one H200 took about 70 to 85 minutes for SmolVLA and Diffusion and 38 minutes for ACT.

## What we learned

1. **Eight frames made a difference.** Shifting the labels gave the policy a destination to predict from each observed pose.
2. **SmolVLA tracked the demonstrations most closely.** It led the replay comparison on V3 and V4 and stayed within the 333 ms re-planning budget on the station Mac.
3. **Scene variety matters.** V4 training improved replay accuracy in the V4 setup. On the arm, V4 policies tended to repeat the demonstrated path when the apple moved. Training across more apple and tree placements is the next step toward a more adaptable pick.
4. **Replay and hardware trials answer different questions.** Replay measures how closely a policy follows a demonstration. Physical trials measure whether the arm reaches, grasps, detaches, and places the intended fruit. See the [arm-trial protocol](apple_il/ARM_TRIALS.md).

## Models and datasets

The checkpoints and datasets below are hosted in the private [hack202612 Hugging Face organization](https://huggingface.co/hack202612). The deployment configs are available in this repository.

| Model | V4 joint error | Config |
|---|---|---|
| [`smolvla_v4_aug_apple_v4`](https://huggingface.co/hack202612/smolvla_v4_aug_apple_v4) | **1.16°** at 20k, 1.26° at 10k | [`deploy/smolvla_v4aug_20k`](deploy/smolvla_v4aug_20k/SOURCE.txt) |
| [`act_v4_c50_aug_apple_v4`](https://huggingface.co/hack202612/act_v4_c50_aug_apple_v4) | 1.68° | [`deploy/act_v4_c50aug_20k`](deploy/act_v4_c50aug_20k/SOURCE.txt) |
| [`diffusion_v4_apple_v4`](https://huggingface.co/hack202612/diffusion_v4_apple_v4) | 1.99° | [`deploy/diffusion_v4_ddim10_20k`](deploy/diffusion_v4_ddim10_20k/SOURCE.txt) |

| Dataset | Episodes | Role |
|---|---|---|
| [`apple_v4_train_fix8`](https://huggingface.co/datasets/hack202612/apple_v4_train_fix8) | 57 | training, recordings A to K |
| [`apple_v4_val_fix8`](https://huggingface.co/datasets/hack202612/apple_v4_val_fix8) | 15 | held out, recordings L to N |
| [`apple_v4_all_fix8`](https://huggingface.co/datasets/hack202612/apple_v4_all_fix8) | 72 | all of V4 for continued training |

`fix8` marks actions shifted 8 frames ahead. Each `deploy/` folder holds the policy config with `n_action_steps` = 10 and a `SOURCE.txt` naming its Hub checkpoint.

## Repository layout

| Folder | What you’ll find |
|---|---|
| [`apple_il/`](apple_il/README.md) | The experiment from raw recordings to trained policies, replay scores, and plots. Start here to reproduce the comparison. |
| [`deploy/`](deploy/README.md) | Pick a checkpoint and see which weights to download and how to load it into LeLab. |
| [`jetson_lelab/`](jetson_lelab/README.md) | Build and launch the LeLab station on a Jetson with the Wendy CLI. |
| [`media/`](media/README.md) | Watch a teammate guide the arm, then see the learned pick from two viewpoints. |
| [`station/`](station/README.md) | Set up the hackathon workstation, connect the camera, and line up the scene before a rollout. |

<details>
<summary><b>Reproduce</b></summary>

1. **Station.** Follow [`station/README.md`](station/README.md) to install the locked environment into the organisers' bundle and apply both patches. Scripts run with `IMECHackathon2026/.venv/bin/python`.
2. **Record.** Record hand-guided demonstrations in LeLab with the station settings and add them to [`v4_recipe.json`](apple_il/v4_recipe.json).
3. **Build.** Set `HF_USER` to the namespace holding the raw recordings.
   ```bash
   cd apple_il
   export HF_USER=<your-hf-namespace>
   ../IMECHackathon2026/.venv/bin/python build_v4.py --check
   ../IMECHackathon2026/.venv/bin/python build_v4.py
   ```
4. **Train.** With a Hugging Face token that can run Jobs, submit the three V4 runs.
   ```bash
   ../IMECHackathon2026/.venv/bin/python run_experiments.py smolvla_v4_aug act_v4_c50_aug diffusion_v4
   ../IMECHackathon2026/.venv/bin/python job_status.py
   ```
5. **Evaluate.** Download each checkpoint named in `deploy/<model>/SOURCE.txt`, then rebuild every table and figure.
   ```bash
   ../IMECHackathon2026/.venv/bin/python v4_analysis.py replay
   ../IMECHackathon2026/.venv/bin/python v4_analysis.py figures
   ```
6. **Run on the arm.** Pick a `deploy/` folder in LeLab, set the task to "Pick the apple and place it in the box", turn off "Home before start" and keep a hand on the power switch. For scored trials use [`policy_rollout.py`](apple_il/policy_rollout.py) and log attempts per [`ARM_TRIALS.md`](apple_il/ARM_TRIALS.md). For a Jetson follow [`jetson_lelab/README.md`](jetson_lelab/README.md).

</details>

## Acknowledgements

Thanks to imec OnePlanet and Wageningen University & Research for the challenge, stations and mentoring, Hugging Face for GPU access and LeRobot, and Elephant Robotics for the MechArm 270 M5.
