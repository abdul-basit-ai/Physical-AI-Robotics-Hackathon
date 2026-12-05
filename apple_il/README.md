# Apple-picking experiments

This folder follows the experiment from hand-guided recordings to the replay plots in the project README. To inspect the findings first, open the [V4 figure notes](results/v4/FIGURES.md) and [score summary](results/v4/summary.csv).

| Task | Where to start |
|---|---|
| Prepare the demonstrations | [V4 recording split](v4_recipe.json), [V4 dataset builder](build_v4.py), [action-label preparation](prepare_dataset.py), and [V10 calibration recovery](build_v10.py) |
| Train and compare the models | [Launch training jobs](run_experiments.py), [check job status](job_status.py), and [score demonstrations in replay](eval_replay.py) |
| Rebuild the plots | [V4 analysis](v4_analysis.py), [slide figures](v4_slide_figs.py), [experiment plots](analysis_plots.py), and [shared plot styles](fig_style.py) |
| Try a policy on the arm | [Align the camera](camera_overlay.py), [check the live view](view_oakd.py), [run a policy](policy_rollout.py), and [score the attempts](arm_trials.py) using the [arm-trial protocol](ARM_TRIALS.md) |

Use the [station guide](../station/README.md) to set up LeLab and the [main reproduction steps](../README.md#reproduce) to run the experiment in order.
