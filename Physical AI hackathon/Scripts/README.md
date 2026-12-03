# Scripts

Reusable tools for working with demonstration data and policies.

## Contents

| File | Purpose |
|---|---|
| `inspect_dataset.py` | Inspects a LeRobot-format dataset and writes a markdown report with statistics, action-to-state lag and plots |
| `train_policy.sh` | Trains a LeRobot policy on the GPU with the environment fixes this machine needs |
| `check_storage.sh` | Reports disk usage of the root disk and the SageMaker volume, warns at 80% and stops at 95% |

## Environment

| Environment | Path | Use |
|---|---|---|
| `imec` | `/home/ec2-user/SageMaker/envs/imec` | Training. Built with `uv sync --locked` from the organiser bundle: LeRobot 0.6.0, torch 2.11 with CUDA 12.8, the same versions as the event laptops |
| `ffmpeg7` | `/home/ec2-user/SageMaker/envs/ffmpeg7` | FFmpeg 7.1 libraries only, needed by torchcodec 0.11 in `imec` to decode dataset videos |
| `lerobot` | `/home/ec2-user/SageMaker/envs/lerobot` | Dataset inspection and LeRobot 0.7.0 experiments |

```bash
source /home/ec2-user/anaconda3/etc/profile.d/conda.sh
conda activate /home/ec2-user/SageMaker/envs/lerobot
```

All environments live on the SageMaker volume because the root disk is nearly full.

## Usage

```bash
python "Physical AI hackathon/Scripts/inspect_dataset.py" lerobot/svla_so101_pickplace \
    --out "Physical AI hackathon/Reports/svla_so101_pickplace"
```

The first argument is a Hugging Face dataset repo id or a local dataset folder. Downloads go to `/home/ec2-user/SageMaker/datasets`. The report is `report.md` in the output folder, with plots next to it.

### Training

```bash
bash "Physical AI hackathon/Scripts/train_policy.sh" <dataset_repo_id> <run_name> [policy_type] [steps] [batch_size]
```

Defaults are `act`, 1000 steps and batch size 8, sized for quick experiments. Pass a larger step count for a real training run. Checkpoints go to `/home/ec2-user/SageMaker/runs/<run_name>` and the log to `/home/ec2-user/SageMaker/logs/<run_name>.log`. Extra `lerobot-train` options can follow the first five arguments. Training uses the `imec` env so checkpoints load on the event laptops; set `LEROBOT_ENV=/home/ec2-user/SageMaker/envs/lerobot` to train with LeRobot 0.7.0 instead.

Measured on the A10G with ACT at batch size 8: about 6 steps per second, 3.7 GB of GPU memory, so the default 1000 steps take about 3 minutes and 20000 steps about 55 minutes.

### Storage

```bash
bash "Physical AI hackathon/Scripts/check_storage.sh"
```

Exit code 0 means OK, 1 means a disk is above the warning level, 2 means a disk is above the stop level. Override the levels with `STORAGE_WARN_PCT` and `STORAGE_STOP_PCT`. `train_policy.sh` runs this check first and refuses to start at the stop level.

| Location | Disk | Holds |
|---|---|---|
| `/home/ec2-user/SageMaker/envs` | SageMaker volume | Python environments |
| `/home/ec2-user/SageMaker/bundle` | SageMaker volume | Extracted organiser bundle, kept outside the workspace |
| `/home/ec2-user/SageMaker/datasets` | SageMaker volume | Downloaded and recorded datasets |
| `/home/ec2-user/SageMaker/runs` | SageMaker volume | Training checkpoints |
| `/home/ec2-user/SageMaker/hf_cache`, `cache/` | SageMaker volume | Hugging Face, pip and torch caches |
| `/home/ec2-user/.cache/huggingface/token` | Root disk | Hugging Face login only |

### Known pitfalls on this machine

| Problem | Fix, already handled by `train_policy.sh` |
|---|---|
| `'datasets' is required but not installed` | Install `lerobot[dataset,training]`, not plain `lerobot` |
| `unrecognized arguments: --wandb.enable --eval_freq` | These options do not exist in LeRobot 0.7.0; leave them out |
| `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` | The system CUDA path shadows the cuDNN bundled with PyTorch; replace `LD_LIBRARY_PATH` instead of extending it |
| `libavutil.so.56: cannot open shared object file` | torchcodec 0.11 needs FFmpeg 4 to 8; `LD_LIBRARY_PATH` points only at the `ffmpeg7` env libraries |
