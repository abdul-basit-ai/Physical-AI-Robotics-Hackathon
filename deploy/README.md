# Deployable checkpoints

Start with `smolvla_v4aug_20k` to try the checkpoint with the lowest V4 replay error, or use the table to compare it with ACT and Diffusion Policy. Each folder contains a LeLab-ready config that re-plans every 10 frames (0.33 s) with `n_action_steps` set to 10. Download the weights identified in that folder’s `SOURCE.txt` and place them beside `config.json`.

Errors are measured on the 15 held-out V4 demonstrations (recordings L, L1, M, M1 and N), as in [`summary.csv`](../apple_il/results/v4/summary.csv).

| Folder | Policy | Trained on | Joint error | Cup-tip error at grasp | Extra pump switches, rule / 2 s min-on |
|---|---|---|---|---|---|
| **`smolvla_v4aug_20k`** | SmolVLA with image augmentation, 20k steps | V4 | **1.16°** | **6.4 mm** | 83 / 12 |
| `smolvla_v4aug_10k` | the same run at 10k steps | V4 | 1.26° | – | – |
| `act_v4_c50aug_20k` | ACT, chunk 50, image augmentation, 20k steps | V4 | 1.68° | 9.5 mm | 0 / 0 |
| `diffusion_v4_ddim10_20k` | Diffusion Policy sampled with 10 DDIM steps, 20k steps | V4 | 1.99° | 13.8 mm | 40 / 7 |
| `smolvla_v10img_20k` | SmolVLA with image augmentation, 20k steps | V10, V3 plus V1/V2 with corrected calibration | 1.66° | 8.0 mm | 8 / 2 |
| `smolvla_aug_s3_20k` | SmolVLA with image augmentation, seed 3, 20k steps | V3 | 2.11° | 9.2 mm | 0 / 0 |
| `act_c50aug_15k` | ACT, chunk 50, image augmentation, 15k steps | V3 | 3.58° | 17.0 mm | 0 / 0 |
| `diffusion_ddim10_20k` | Diffusion Policy sampled with 10 DDIM steps, 20k steps | V3 | 3.94° | 28.4 mm | 0 / 0 |

The three V3 checkpoints and the V10 checkpoint give [the replay analysis](../apple_il/v4_analysis.py) an earlier-data baseline for comparison with the V4 models.

## Rollout in LeLab

1. Choose one of these folders as a local policy path.
2. Set the task text to exactly "Pick the apple and place it in the box". SmolVLA reads it and ACT ignores it.
3. Turn **Home before start** off and move the arm by hand to the demonstration rest pose near `[-91, 55, -35, 29, 65, 0]`.
4. Put the camera, tree and box where they were during recording, using [`camera_overlay.py`](../apple_il/camera_overlay.py).
5. Apply the 2 s pump minimum on-time from [`station/patches`](../station/patches/mecharm_pump_min_on.patch) before running SmolVLA or Diffusion, since both flicker the pump near first contact.
6. Keep a hand on the power switch. The arm stops on its own if a joint lags its command by more than 15°.

For scored trials use [`policy_rollout.py`](../apple_il/policy_rollout.py) and log every attempt as described in [`ARM_TRIALS.md`](../apple_il/ARM_TRIALS.md).
