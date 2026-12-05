# Real-arm trial protocol (apple picking, MechArm 270 + suction)

Offline replay error ranks checkpoints *within* one policy reasonably well, but it is not a reliable way
to pick *between* policies. Cowling (2026, arXiv 2611.00283) tested ACT, Diffusion Policy, SmolVLA and
pi0.5 on an SO-101 arm. The policy with the lowest held-out error succeeded in only 3 of 110 rollouts, and
the cross-policy ranking was inverted. robomimic (Mandlekar et al. 2021) also found that checkpoint choice
changes success a lot and that validation loss is a poor guide to it. So the real-arm trials below decide
which model to use. The offline plots only shortlist candidates.

## Setup (same for every trial)
- LeLab rollout with the model's `pretrained_model/` and `n_action_steps` = 10 in `config.json`.
- **Home before start: off.** Start from the demo rest pose with joint 6 at 0 deg, about
  `[-91, 55, -35, 29, 65, 0]`. The all-zero home pose is not in the training data.
- The camera, board and box must be where they were during recording. Note any change in `notes`.
- Keep a hand on the power switch. If the arm presses into the board or the table, stop it and log
  `safety_stop`.
- Timeout: **90 s**. Rollout moves at most about 6.7 deg/s per joint, so it runs slower than the
  30 s demos.

## Conditions
| condition | what changes | why |
|---|---|---|
| `ID` | apples at positions used in the demos | in-distribution success |
| `new_position` | apple at a board position no demo used | generalisation over position |
| `moved_tree` | board shifted about 5 cm / rotated a little | robustness to scene change |
| `distractor` | a second (non-target) apple nearby | selectivity (`wrong_apple`) |

## How many trials
- At least **10 per model per condition** for screening, and **20** for the final pick.
- With 10 trials, 5/10 successes has a 95% interval of 24–76%. Differences smaller than about 40 points
  can't be told apart from noise, so use 20 trials for the final pick.
- **Interleave** models (A, B, A, B, …) rather than running all of A first. This stops drift in the
  battery, lighting or the magnet board from favouring one model.
- Reset the apple, board and arm the same way each time. Record a video of every trial if you can.

## Running a trial
Start each attempt with `policy_rollout.py`, which gives the policy full control exactly as a LeLab rollout does.
With an arm-mounted camera (`--wrist <index>`) it also judges every grasp as held or missed and writes the verdicts
to `results/rollouts/`, which fills the `grasped` column without guesswork. The other columns are logged by eye.

## What to log (one row per attempt in `results/arm_trials.csv`)
`date, model, checkpoint, condition, trial, target, started, reached, grasped, detached, in_box,
wrong_apple, time_s, failure_mode, notes`. The stage columns are 0/1 and cumulative.

- `started`: the arm left its rest pose within 10 s. Cowling 2026 found "never leaving the rest
  pose" was the most common failure: 96% of rollouts for untrimmed Diffusion Policy and 47% for
  SmolVLA. A replay of demonstrations cannot show it, so it gets its own column, and success is
  also reported among started attempts.
- `reached` → `grasped` → `detached` → `in_box`: how far the attempt got. This follows the
  stage-wise success reporting used for ACT (Zhao et al. 2023).
- `failure_mode`: `none, never_started, missed_apple, no_suction, dropped, wrong_apple, collision,
  timeout, safety_stop, other`.
- `time_s`: time from start to release, for successful picks.

## Analysis
Run `python arm_trials.py summary`. For each model × condition it reports:
- success rate with a 95% Wilson interval
- the started rate, and success among started attempts
- the stage rates and the 0.25-per-stage score
- the wrong-apple rate
- the median time per successful pick
- failure-mode counts

It also plots `plots/arm_trials.png`.
