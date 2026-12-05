# Learning selective apple picking from human demonstrations

**Benelux Robotics Hackathon 2026, Challenge 2 by imec and Wageningen University & Research, Eindhoven, 3 to 4 December 2026**

![LeRobot 0.6.0](https://img.shields.io/badge/LeRobot-0.6.0-ffcc4d)
![Policies](https://img.shields.io/badge/policies-SmolVLA%20%7C%20ACT%20%7C%20Diffusion-257de0)
![Compute](https://img.shields.io/badge/NVIDIA%20H200-9.9%20GPU%20h-76b900)
![Robot](https://img.shields.io/badge/robot-MechArm%20270%20M5-555555)
![Python](https://img.shields.io/badge/python-3.12-3776ab)

We taught a **MechArm 270 M5** with a suction cup to pick apples from an artificial tree by imitation learning alone. From 138 hand-guided demonstrations we trained 25 policies on Hugging Face GPUs and compared ACT, Diffusion Policy and SmolVLA on demonstrations they never saw. The best policy, **SmolVLA trained on V4**, follows the human's joints within **1.16°** and reaches the human's grasp point within **6.4 mm**.

<table>
  <tr>
    <th width="34%">A human demonstrates</th>
    <th width="33%">The policy acts on the arm</th>
    <th width="33%">What the policy sees</th>
  </tr>
  <tr>
    <td><img src="media/human_demonstration.gif" alt="A person guides the arm by hand to an apple and pulls it off the tree"></td>
    <td><img src="media/policy_rollout.gif" alt="The arm reaches the apple on its own, seals the suction cup on it and pulls it off the magnet"></td>
    <td><img src="media/policy_camera_view.gif" alt="The fixed camera's live view of the arm at the apple"></td>
  </tr>
  <tr>
    <td><sub>Hand-guided V4 demonstration from the fixed OAK-D Lite, the only image the policy receives (2.5×)</sub></td>
    <td><sub>The learned policy reaches the apple, seals the cup and pulls it off its magnet (1.6× and 2.6×)</sub></td>
    <td><sub>The same rollout through the policy's camera (1.3×)</sub></td>
  </tr>
</table>

## At a glance

| | |
|---|---|
| 🏆 **Best policy** | SmolVLA V4 with **1.16°** joint error and **6.4 mm** cup-tip error at the grasp |
| 📉 **Study progress** | held-out error fell from **6.31°** for the first ACT model to **1.16°** |
| 📊 **V4 data** | halved the error of every family, SmolVLA 2.11° → 1.16°, ACT 3.58° → 1.68°, Diffusion 3.94° → 1.99° |
| ⚡ **Compute** | **25 jobs** in **19.3 GPU hours**, **9.9 h on NVIDIA H200** |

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

- **Data.** LeLab recorded six joints, the pump and one camera at 30 fps while a teammate guided the arm. V4 recordings A to K (57 episodes) train and L, L1, M, M1 and N (15 episodes) are held out, as defined in [`v4_recipe.json`](apple_il/v4_recipe.json).
- **Action lead.** Hand guiding stores where the arm *is*, so [`prepare_dataset.py`](apple_il/prepare_dataset.py) shifts every action 8 frames ahead to make it a target. This was the largest single gain.
- **Training.** [`run_experiments.py`](apple_il/run_experiments.py) runs each policy as a Hugging Face Job on the exact LeRobot commit of the station, so every checkpoint loads on the robot unchanged.
- **Evaluation.** [`eval_replay.py`](apple_il/eval_replay.py) replays held-out demonstrations exactly as a rollout re-plans and scores joint error, cup-tip error through the URDF and re-plan time on the station Mac.

## Results on 15 unseen V4 demonstrations

| Policy | Trained on | GPU | Joint error | Cup-tip error at grasp |
|---|---|---|---|---|
| 🥇 **SmolVLA** | V4 | H200 | **1.16°** | **6.4 mm** |
| SmolVLA | V10, V3 + corrected V1/V2 | H200 | 1.66° | 8.0 mm |
| ACT, chunk 50, aug | V4 | H200 | 1.68° | 9.5 mm |
| Diffusion, 10 DDIM | V4 | H200 | 1.99° | 13.8 mm |
| SmolVLA | V3 | A100 | 2.11° | 9.2 mm |
| ACT, chunk 50, aug | V3 | H200 | 3.58° | 17.0 mm |
| Diffusion, 10 DDIM | V3 | A100 | 3.94° | 28.4 mm |

<table>
  <tr>
    <td width="50%"><img src="apple_il/results/v4/V2_heldout_accuracy.png" alt="Held-out V4 joint error for V3 and V4 models, overall and per joint"></td>
    <td width="50%"><img src="apple_il/results/v4/V1_validation_curve.png" alt="Held-out V4 error at every checkpoint"></td>
  </tr>
  <tr>
    <td><b>Fig. 1</b> Training on V4 halves the error of every family, SmolVLA is lowest on all five joints.</td>
    <td><b>Fig. 2</b> Held-out error at every checkpoint. Dashed lines mark the best V3 model of each family.</td>
  </tr>
  <tr>
    <td><img src="apple_il/results/v4/V3_per_demo.png" alt="Joint and cup-tip error for every held-out demonstration"></td>
    <td><img src="apple_il/results/v4/V4_cup_path.png" alt="Suction-cup path of the best model against the human"></td>
  </tr>
  <tr>
    <td><b>Fig. 3</b> Error for each held-out demonstration. Recording N is the hardest for every model.</td>
    <td><b>Fig. 4</b> SmolVLA V4 cup path against the human on N-1, the hardest case, with the pump below.</td>
  </tr>
  <tr>
    <td><img src="apple_il/results/v4/V5_transfer.png" alt="Joint error of V3 and V4 models on each other's test sets"></td>
    <td><img src="apple_il/results/v4/V6_gap_speed.png" alt="Training against held-out error, and error against re-plan time"></td>
  </tr>
  <tr>
    <td><b>Fig. 5</b> V3 models carry over to V4 but V4 models do not carry back, since V4 covers a narrower set of poses.</td>
    <td><b>Fig. 6</b> Generalisation gap, and error against re-plan time. SmolVLA stays inside the 333 ms budget.</td>
  </tr>
</table>

Full captions are in [`FIGURES.md`](apple_il/results/v4/FIGURES.md) and the numbers behind them in [`summary.csv`](apple_il/results/v4/summary.csv), [`per_episode.csv`](apple_il/results/v4/per_episode.csv) and [`scores_by_checkpoint.csv`](apple_il/results/v4/scores_by_checkpoint.csv).

## The path to V4

Twenty earlier runs on V3 (18 training and 3 held-out demonstrations) found the recipe, and its three strongest variants were retrained on V4.

The first two rounds, V1 and V2, were recorded with a wrong joint zero on the arm, so every joint reading was off by a fixed angle. Instead of discarding them we recovered the true joint angles from the camera images and merged the corrected V1 and V2 with V3. That merged set is **V10**, built by [`build_v10.py`](apple_il/build_v10.py).

| Step on V3 | Held-out error | Lesson |
|---|---|---|
| First ACT model | 6.31° | baseline |
| + 8-frame action lead, wrist fix | 4.91° | labels must lead the robot |
| + ACT chunk 20 instead of 100 | 3.76° | short chunks track closer |
| + image augmentation | 3.27° | augmentation helps with little data |
| SmolVLA instead of ACT | 2.72° | a pretrained VLA wins on few demos |
| + augmentation, 3 seeds | **2.01° ± 0.02** | the recipe carried into V4 |
| + 45 corrected V1/V2 demos (V10) | 1.42° | mis-calibrated data can be repaired from video |

| GPU | Jobs | GPU hours | Used for |
|---|---|---|---|
| **NVIDIA H200** | 10 | **9.9** | all V4 policies, SmolVLA augmentation runs, recovered-data run |
| NVIDIA A100 | 9 | 7.1 | first SmolVLA and Diffusion runs, 40k-step and resumed runs |
| NVIDIA A10G | 2 | 1.3 | first ACT runs |
| NVIDIA RTX Pro 6000 | 4 | 1.0 | ACT chunk and regularisation sweeps |

A 20k-step run on one H200 took about 70 to 85 minutes for SmolVLA and Diffusion and 38 minutes for ACT.

## What we learned

1. **The action label matters more than the architecture.** An 8-frame lead turned recorded poses into targets.
2. **A pretrained VLA wins with few demonstrations.** SmolVLA was best on V3 and V4 and fits the 333 ms re-plan budget.
3. **More data of one scene halves error but narrows the policy.** The next dataset should vary apple and tree placement.
4. **Replay ranks checkpoints, the arm ranks policies.** On the real arm V4 policies followed the demonstrated path regardless of apple position.

## Models and datasets

Hosted in the [`hack202612`](https://huggingface.co/hack202612) organisation on Hugging Face, private to the team.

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

<details>
<summary><b>Repository layout</b></summary>

| Path | Contents |
|---|---|
| [`apple_il/v4_recipe.json`](apple_il/v4_recipe.json) | V4 recordings, split and data fixes |
| [`build_v4.py`](apple_il/build_v4.py), [`prepare_dataset.py`](apple_il/prepare_dataset.py), [`build_v10.py`](apple_il/build_v10.py) | build the training sets, where V10 is V3 plus V1 and V2 with corrected calibration |
| [`run_experiments.py`](apple_il/run_experiments.py), [`job_status.py`](apple_il/job_status.py) | launch and monitor Hugging Face Jobs |
| [`eval_replay.py`](apple_il/eval_replay.py), [`v4_analysis.py`](apple_il/v4_analysis.py) | held-out replay and analysis |
| [`v4_slide_figs.py`](apple_il/v4_slide_figs.py), [`analysis_plots.py`](apple_il/analysis_plots.py), [`fig_style.py`](apple_il/fig_style.py) | figures |
| [`apple_il/results/v4/`](apple_il/results/v4) | figures, captions, metrics and replay arrays |
| [`camera_overlay.py`](apple_il/camera_overlay.py), [`view_oakd.py`](apple_il/view_oakd.py) | camera assist that blends the training view over the live feed to restore the camera and tree placement |
| [`policy_rollout.py`](apple_il/policy_rollout.py), [`ARM_TRIALS.md`](apple_il/ARM_TRIALS.md), [`arm_trials.py`](apple_il/arm_trials.py) | real-arm trials with optional wrist-camera grasp judging |
| [`deploy/`](deploy/README.md) | configs of the V4 checkpoints and four V3 baselines |
| [`station/`](station/README.md) | locked LeLab environment, our two patches and rollout settings |
| [`jetson_lelab/`](jetson_lelab/README.md) | Docker recipe for running the station on a Jetson |

</details>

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
