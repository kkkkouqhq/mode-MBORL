#!/usr/bin/env bash
# Train MOPO (OfflineRL-Kit PyTorch implementation) on a single D4RL task.
#
# Usage:
#   pixi run train-mopo <env_name> [seed] [gpu_id] [extra args...]
#   e.g.  pixi run train-mopo halfcheetah-medium-replay-v2 1 0
#
# Per-task hyperparameters (rollout-length, penalty-coef) follow the values
# recommended by OfflineRL-Kit, which reproduce its published D4RL v2 results.
# Datasets and logs go to $MBORL_DATA_ROOT (default: ~/mborl-data).
set -euo pipefail

ENV_NAME="${1:?usage: train_mopo.sh <env_name> [seed] [gpu_id]}"
SEED="${2:-1}"
GPU_ID="${3:-0}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAS_ROOT="${MBORL_DATA_ROOT:-${LOM_NAS_ROOT:-$HOME/mborl-data}}"

export D4RL_DATASET_DIR="$NAS_ROOT/datasets"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

# rollout-length / penalty-coef per task (from OfflineRL-Kit's run_mopo.py)
case "$ENV_NAME" in
    halfcheetah-medium-v2)         HP="--rollout-length 5 --penalty-coef 0.5" ;;
    hopper-medium-v2)              HP="--rollout-length 5 --penalty-coef 5.0" ;;
    walker2d-medium-v2)            HP="--rollout-length 5 --penalty-coef 0.5" ;;
    halfcheetah-medium-replay-v2)  HP="--rollout-length 5 --penalty-coef 0.5" ;;
    hopper-medium-replay-v2)       HP="--rollout-length 5 --penalty-coef 2.5" ;;
    walker2d-medium-replay-v2)     HP="--rollout-length 1 --penalty-coef 2.5" ;;
    halfcheetah-medium-expert-v2)  HP="--rollout-length 5 --penalty-coef 2.5" ;;
    hopper-medium-expert-v2)       HP="--rollout-length 5 --penalty-coef 5.0" ;;
    walker2d-medium-expert-v2)     HP="--rollout-length 1 --penalty-coef 2.5" ;;
    *)
        echo ">>> WARNING: no tuned MOPO hypers for $ENV_NAME, using defaults" >&2
        HP="" ;;
esac

# OfflineRL-Kit writes logs to ./log/<task>/<algo>/... relative to the cwd,
# so run from a NAS-backed working directory.
RUN_DIR="$NAS_ROOT/mopo-runs"
mkdir -p "$RUN_DIR" "$D4RL_DATASET_DIR"
cd "$RUN_DIR"

echo ">>> MOPO env=$ENV_NAME seed=$SEED gpu=$GPU_ID hypers: $HP"
echo ">>> logs: $RUN_DIR/log/$ENV_NAME/mopo/"

exec python "$REPO_ROOT/OfflineRL-Kit/run_example/run_mopo.py" \
    --task "$ENV_NAME" \
    --seed "$SEED" \
    $HP \
    "${@:4}"
