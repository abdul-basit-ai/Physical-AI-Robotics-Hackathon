# V4 validation figures

Held-out test set: V4 L, L1, M, M1, N (15 demonstrations, never in training). Training set: V4 A–K (57). Numbers below are from the Mac replay (`summary.csv`, `per_episode.csv`); per-checkpoint GPU scores are in `scores_by_checkpoint.csv`.

| family | V3 model, joint err ° | V4 model, joint err ° | V4 grasp cup-tip mm | V4 extra pump switches (current / 2 s min-on) |
|---|---|---|---|---|
| SmolVLA | 2.11 | 1.16 | 6.4 | 83 / 12 |
| ACT | 3.58 | 1.68 | 9.5 | 0 / 0 |
| Diffusion | 3.94 | 1.99 | 13.8 | 40 / 7 |

## V1
![V1_validation_curve.png](V1_validation_curve.png)

Joint error (J1–J5, mean absolute, degrees) on the 15 held-out V4 demonstrations (L, L1, M, M1, N; never trained on) at every saved checkpoint, re-planning every 10 frames, scored on the training GPU. Models trained on V4 A–K (57 demonstrations). Dashed lines: the best V3 model of each family replayed on the same demonstrations.

## V2
![V2_heldout_accuracy.png](V2_heldout_accuracy.png)

(a) Held-out V4 joint error, V3-trained (grey) vs V4-trained models, frame-by-frame replay on the Mac. (b) Error per joint for the V4 models. (c) Pump switches the demonstrations did not have, with the arm's current hysteresis and with a 2 s minimum on-time. Diffusion is sampled with 10 DDIM steps.

## V3
![V3_per_demo.png](V3_per_demo.png)

Joint error (top) and suction-cup tip error ±0.5 s around the grasp (bottom) for every held-out demonstration. Solid: V4-trained models; dashed: V3-trained; dotted: V3 + recovered V1/V2.

## V4
![V4_cup_path.png](V4_cup_path.png)

Suction-cup tip reach and height from forward kinematics of the commanded joints on held-out demonstration N-1, the one with the largest grasp error for the best V4 model (SmolVLA). Bottom: pump state under the arm's current switching rule.

## V5
![V5_transfer.png](V5_transfer.png)

Joint error of each family's model on its own setup's held-out test and on the other setup's. V3 test = V3 recording D (3 demonstrations), V4 test = V4 L, L1, M, M1, N (15). Checkpoints: SmolVLA 20k, ACT V3 15k / V4 20k, Diffusion 20k (the deploy copies). V3-test numbers come from the training-GPU replay, V4-test numbers from the Mac replay (Diffusion there sampled with 10 DDIM steps).

## V6
![V6_gap_speed.png](V6_gap_speed.png)

(a) Joint error on three training demonstrations (hollow) and on the held-out V4 demonstrations (filled), last checkpoint, training-GPU replay. (b) Held-out error against median re-plan time on the station Mac.
