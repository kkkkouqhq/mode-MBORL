#!/usr/bin/env bash
# Batch entry point: several D4RL tasks x several pipeline seeds, distributed
# round-robin over GPUs. Per (task, seed) this runs exactly what run_d4rl.sh
# runs (prepare -> train -> evaluate), then summarizes each task over seeds.
#
# Must run inside an existing compatible Gym/D4RL/MuJoCo environment, e.g. with
# PROBE_PYTHON pointing at the pixi environment of the LOM/MOPO reproduction.
#
# Usage (from the repository root):
#   PROBE_PYTHON=/path/to/.pixi/envs/default/bin/python \
#     bash experiments/mode_probe/run_all_d4rl.sh
#
# Knobs (environment variables):
#   RUN_ROOT              output root (default: $MBORL_DATA_ROOT/mode-probe-runs)
#   ENVS                  space-separated D4RL task ids (default: 6 medium-expert/medium-replay tasks)
#   SEEDS                 pipeline seeds (default: "0 1 2 3 4")
#   GPUS                  GPU ids to use (default: all from nvidia-smi)
#   MAX_PARALLEL_PER_GPU  concurrent jobs per GPU (default: 2)
#   EVAL_ARGS             evaluate options (default: --horizons 0 1 3 5 --candidates 20 --particles 4 --eval-episodes 20)
#   TRAIN_ARGS            extra train options, e.g. "--modes 5"
#
# Re-running is safe: finished stages (data.npz, bundle.pt, episodes.jsonl)
# are skipped, so an interrupted batch can be resumed with the same command.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${MBORL_DATA_ROOT:-${LOM_NAS_ROOT:-$HOME/mborl-data}}"
RUN_ROOT="${RUN_ROOT:-$DATA_ROOT/mode-probe-runs}"
export D4RL_DATASET_DIR="${D4RL_DATASET_DIR:-$DATA_ROOT/datasets}"

PROBE_PYTHON="${PROBE_PYTHON:-python}"
PROBE_DEVICE="${PROBE_DEVICE:-cuda}"
ENVS="${ENVS:-halfcheetah-medium-expert-v2 hopper-medium-expert-v2 walker2d-medium-expert-v2 halfcheetah-medium-replay-v2 hopper-medium-replay-v2 walker2d-medium-replay-v2}"
SEEDS="${SEEDS:-0 1 2 3 4}"
MAX_PARALLEL_PER_GPU="${MAX_PARALLEL_PER_GPU:-2}"
EVAL_ARGS="${EVAL_ARGS:---horizons 0 1 3 5 --candidates 20 --particles 4 --eval-episodes 20}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
LOG_DIR="$RUN_ROOT/launcher-logs"
mkdir -p "$RUN_ROOT" "$LOG_DIR" "$D4RL_DATASET_DIR"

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

env_key() {
    case "$1" in
        hopper-*) echo hopper ;;
        walker2d-*) echo walker2d ;;
        halfcheetah-*) echo halfcheetah ;;
        *) echo "Unsupported environment: $1" >&2; return 2 ;;
    esac
}

echo ">>> output root : $RUN_ROOT"
echo ">>> python      : $PROBE_PYTHON"
echo ">>> GPUs        : ${gpu_list[*]} (max $max_jobs concurrent jobs)"
echo ">>> tasks       : $ENVS"
echo ">>> seeds       : $SEEDS"
echo ">>> eval args   : $EVAL_ARGS"

# Stage 1: dataset import, once per task. Loads the D4RL dataset through
# Gym/D4RL, so it is CPU-only and quick; run sequentially to avoid several
# processes downloading the same hdf5 at once.
for env in $ENVS; do
    env_key "$env" > /dev/null || exit 2
    data="$RUN_ROOT/$env/data.npz"
    if [ -f "$data" ]; then
        echo ">>> [$env] data.npz exists, skipping prepare"
        continue
    fi
    echo ">>> [$env] preparing dataset -> $data"
    "$PROBE_PYTHON" -m experiments.mode_probe prepare --env "$env" --output "$data" \
        > "$LOG_DIR/${env}_prepare.log" 2>&1 \
        || { echo ">>> [$env] prepare FAILED, see $LOG_DIR/${env}_prepare.log" >&2; exit 1; }
done

# Stage 2: train + evaluate one pipeline seed on one GPU.
run_seed() {
    local env="$1" seed="$2" gpu="$3"
    local key seed_dir data
    key="$(env_key "$env")"
    data="$RUN_ROOT/$env/data.npz"
    seed_dir="$RUN_ROOT/$env/seed_$seed"
    export CUDA_VISIBLE_DEVICES="$gpu"
    mkdir -p "$seed_dir"
    rm -f "$seed_dir/FAILED"

    if [ -f "$seed_dir/bundle.pt" ]; then
        echo ">>> bundle.pt exists, skipping train"
    else
        "$PROBE_PYTHON" -m experiments.mode_probe train \
            --data "$data" --env-key "$key" \
            --output "$seed_dir/bundle.pt" --seed "$seed" --device "$PROBE_DEVICE" \
            $TRAIN_ARGS || { echo "train failed" > "$seed_dir/FAILED"; return 1; }
    fi

    if [ -f "$seed_dir/evaluation/episodes.jsonl" ]; then
        echo ">>> episodes.jsonl exists, skipping evaluate"
    else
        # evaluate refuses to overwrite; clear a half-written directory first
        rm -rf "$seed_dir/evaluation"
        if ! "$PROBE_PYTHON" -m experiments.mode_probe evaluate \
                --checkpoint "$seed_dir/bundle.pt" --env "$env" --device "$PROBE_DEVICE" \
                --output "$seed_dir/evaluation" $EVAL_ARGS; then
            # episodes.jsonl is flushed per episode, so a crash mid-way leaves a
            # partial file. Keep it for inspection but never summarize/resume it.
            mv "$seed_dir/evaluation" "$seed_dir/evaluation.failed.$(date +%Y%m%d_%H%M%S)"
            echo "evaluate failed" > "$seed_dir/FAILED"
            return 1
        fi
    fi
}

i=0
for seed in $SEEDS; do
    for env in $ENVS; do
        if [ -f "$RUN_ROOT/$env/seed_$seed/evaluation/episodes.jsonl" ]; then
            echo ">>> $env seed $seed already evaluated, skipping"
            continue
        fi
        while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
            sleep 30
        done
        gpu=${gpu_list[$((i % num_gpus))]}
        echo ">>> launching $env (seed $seed) on GPU $gpu"
        run_seed "$env" "$seed" "$gpu" > "$LOG_DIR/${env}_seed${seed}.log" 2>&1 &
        i=$((i + 1))
        sleep 2
    done
done
wait

failed=()
for env in $ENVS; do
    for seed in $SEEDS; do
        [ -f "$RUN_ROOT/$env/seed_$seed/FAILED" ] && failed+=("$env seed $seed ($(cat "$RUN_ROOT/$env/seed_$seed/FAILED"))")
    done
done
if [ "${#failed[@]}" -gt 0 ]; then
    echo ">>> ${#failed[@]} job(s) FAILED (see $LOG_DIR/<task>_seed<k>.log):" >&2
    printf '    %s\n' "${failed[@]}" >&2
fi

# Stage 3: paired per-task summary over all seeds that finished.
for env in $ENVS; do
    inputs=()
    for seed in $SEEDS; do
        f="$RUN_ROOT/$env/seed_$seed/evaluation/episodes.jsonl"
        [ -f "$f" ] && inputs+=("$f")
    done
    if [ "${#inputs[@]}" -eq 0 ]; then
        echo ">>> [$env] no finished seeds, check $LOG_DIR/${env}_seed*.log" >&2
        continue
    fi
    echo ">>> [$env] summarizing ${#inputs[@]} seed(s) -> $RUN_ROOT/$env/summary"
    rm -rf "$RUN_ROOT/$env/summary"
    "$PROBE_PYTHON" -m experiments.mode_probe summarize \
        --inputs "${inputs[@]}" --output "$RUN_ROOT/$env/summary" \
        > "$LOG_DIR/${env}_summary.log" 2>&1 \
        || echo ">>> [$env] summarize FAILED, see $LOG_DIR/${env}_summary.log" >&2
done
echo ">>> All done. Results under $RUN_ROOT/<task>/{seed_*,summary}"
