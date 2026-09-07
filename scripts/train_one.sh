#!/usr/bin/env bash
# Train LOM on a single D4RL task.
#
# Usage:
#   pixi run train <env_name> [seed] [gpu_id]
#   e.g.  pixi run train halfcheetah-full-replay-v2 0 0
#
# Datasets and logs go to $MBORL_DATA_ROOT (default: ~/mborl-data). Point this at
# your NAS mount, e.g.  export MBORL_DATA_ROOT=/mnt/nas/$USER/mborl-data
set -euo pipefail

ENV_NAME="${1:?usage: train_one.sh <env_name> [seed] [gpu_id]}"
SEED="${2:--1}"
GPU_ID="${3:-0}"

# Fail fast on typos: LOM only raises an opaque TypeError for unknown envs.
valid_envs=(
    halfcheetah-medium-v2 hopper-medium-v2 walker2d-medium-v2
    halfcheetah-medium-replay-v2 hopper-medium-replay-v2 walker2d-medium-replay-v2
    halfcheetah-medium-expert-v2 hopper-medium-expert-v2 walker2d-medium-expert-v2
    halfcheetah-expert-v2 hopper-expert-v2 walker2d-expert-v2
    halfcheetah-full-replay-v2 hopper-full-replay-v2 walker2d-full-replay-v2
)
if [[ ! " ${valid_envs[*]} " == *" $ENV_NAME "* ]]; then
    echo "ERROR: unknown env name '$ENV_NAME' (typo?). Valid options:" >&2
    printf '  %s\n' "${valid_envs[@]}" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAS_ROOT="${MBORL_DATA_ROOT:-${LOM_NAS_ROOT:-$HOME/mborl-data}}"

export D4RL_DATASET_DIR="$NAS_ROOT/datasets"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

# Run from a per-experiment working dir on the NAS: LOM writes the pretrained
# GMM checkpoint (gmm_<env>.pth) into the current working directory.
RUN_DIR="$NAS_ROOT/runs/${ENV_NAME}_seed${SEED}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR" "$D4RL_DATASET_DIR"
cd "$RUN_DIR"

echo ">>> env=$ENV_NAME seed=$SEED gpu=$GPU_ID"
echo ">>> logs + checkpoints: $RUN_DIR"

exec python "$REPO_ROOT/LOM/train.py" \
    --env_name "$ENV_NAME" \
    --seed "$SEED" \
    --log_path "$RUN_DIR/experiments/" \
    "${@:4}"
