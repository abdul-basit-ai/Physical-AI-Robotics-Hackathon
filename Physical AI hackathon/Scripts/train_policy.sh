#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <dataset_repo_id> <run_name> [policy_type] [steps] [batch_size] [extra lerobot-train args...]"
    echo "Example: $0 lerobot/svla_so101_pickplace act_experiment act 1000 8"
    exit 1
fi

DATASET="$1"
RUN_NAME="$2"
POLICY="${3:-act}"
STEPS="${4:-1000}"
BATCH="${5:-8}"
shift $(( $# < 5 ? $# : 5 ))

ENV_BIN="${LEROBOT_ENV:-/home/ec2-user/SageMaker/envs/imec}/bin"
RUNS=/home/ec2-user/SageMaker/runs
LOGS=/home/ec2-user/SageMaker/logs
mkdir -p "$RUNS" "$LOGS"

STORAGE_STATUS=0
bash "$(dirname "$0")/check_storage.sh" --quiet || STORAGE_STATUS=$?
if [ "$STORAGE_STATUS" -ge 2 ]; then
    echo "Training not started: not enough disk space."
    exit 2
fi

export HF_HUB_CACHE=/home/ec2-user/SageMaker/hf_cache/hub
export HF_LEROBOT_HOME=/home/ec2-user/SageMaker/datasets/lerobot_home
export TORCH_HOME=/home/ec2-user/SageMaker/cache/torch
export PATH="$ENV_BIN:$PATH"
export LD_LIBRARY_PATH="${LEROBOT_FFMPEG_LIB:-/home/ec2-user/SageMaker/envs/ffmpeg7/lib}"

exec "$ENV_BIN/lerobot-train" \
    --dataset.repo_id="$DATASET" \
    --policy.type="$POLICY" \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir="$RUNS/$RUN_NAME" \
    --job_name="$RUN_NAME" \
    --steps="$STEPS" \
    --batch_size="$BATCH" \
    --log_freq=100 \
    --save_freq=$(( STEPS / 5 > 0 ? STEPS / 5 : STEPS )) \
    --num_workers=4 \
    "$@" 2>&1 | tee "$LOGS/$RUN_NAME.log"
