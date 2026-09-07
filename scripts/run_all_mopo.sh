#!/usr/bin/env bash
# Reproduce the MOPO benchmark: 9 D4RL locomotion tasks x N seeds,
# distributed round-robin over all visible GPUs.
#
# Usage:
#   pixi run train-all-mopo
#   GPUS="0 2 5" pixi run train-all-mopo   # only use these (idle) GPUs; default: all
#   SEEDS="1 2 3 4" MAX_PARALLEL_PER_GPU=2 pixi run train-all-mopo
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAS_ROOT="${MBORL_DATA_ROOT:-${LOM_NAS_ROOT:-$HOME/mborl-data}}"
SEEDS="${SEEDS:-0 1 2 3}"                 # 4 seeds, same protocol as the LOM runs
MAX_PARALLEL_PER_GPU="${MAX_PARALLEL_PER_GPU:-1}"
STDOUT_DIR="$NAS_ROOT/launcher-logs"
mkdir -p "$STDOUT_DIR"

# Tasks with validated MOPO hyperparameters in OfflineRL-Kit.
envs=(
    'halfcheetah-medium-v2'
    'hopper-medium-v2'
    'walker2d-medium-v2'

    'halfcheetah-medium-replay-v2'
    'hopper-medium-replay-v2'
    'walker2d-medium-replay-v2'

    'halfcheetah-medium-expert-v2'
    'hopper-medium-expert-v2'
    'walker2d-medium-expert-v2'
)

if [ -n "${GPUS:-}" ]; then
    read -ra gpu_list <<< "$GPUS"
else
    mapfile -t gpu_list < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
num_gpus=${#gpu_list[@]}
if [ "$num_gpus" -eq 0 ]; then
    echo "No GPU found (set GPUS=\"0 1 ...\" or check nvidia-smi)." >&2
    exit 1
fi
max_jobs=$((num_gpus * MAX_PARALLEL_PER_GPU))
echo ">>> using GPU(s): ${gpu_list[*]}, max $max_jobs concurrent jobs, seeds: $SEEDS"

i=0
for seed in $SEEDS; do
    for env in "${envs[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
            sleep 30
        done
        gpu=${gpu_list[$((i % num_gpus))]}
        echo ">>> launching MOPO $env (seed $seed) on GPU $gpu"
        bash "$REPO_ROOT/scripts/train_mopo.sh" "$env" "$seed" "$gpu" \
            > "$STDOUT_DIR/mopo_${env}_seed${seed}.log" 2>&1 &
        i=$((i + 1))
        sleep 2
    done
done

wait
echo ">>> All MOPO runs finished."
