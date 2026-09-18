#!/usr/bin/env bash
# Gate 1: does an uncertainty penalty make H-step model evaluation at least as
# good as the model-free H=0 control?
#
# Planning-time sweep only: reuses the bundle.pt files trained by
# run_all_d4rl.sh (nothing is retrained), evaluates ONE method
# (mixture_action, the best plain baseline) at H=0 once and at H=$HORIZON for
# every penalty coefficient in $PENALTIES. Same evaluation seeds across arms,
# so per-seed differences are paired.
#
# Usage (repository root, inside the D4RL pixi environment, PROBE_PYTHON=python):
#   bash experiments/mode_probe/gates/run_penalty_sweep.sh
#   PENALTIES="0 1 3 10 30 100" SEEDS="0 1 2" GPUS="2 3" bash experiments/mode_probe/gates/run_penalty_sweep.sh
#
# Knobs:
#   RUNS_ROOT     where run_all_d4rl.sh wrote <task>/seed_<k>/bundle.pt (default $MBORL_DATA_ROOT/mode-probe-runs)
#   SWEEP_ROOT    output root (default $MBORL_DATA_ROOT/mode-probe-gates/penalty-sweep)
#   ENVS, SEEDS   tasks / pipeline seeds to evaluate (default: 6 tasks, seeds "0 1 2")
#   PENALTIES     coefficients (default "0 0.3 1 3 10 30", log-spaced; see gate-2 uncertainty scale)
#   PENALTY_KIND  state | reward  (which planner penalty the coefficient applies to; default state)
#   HORIZON       model horizon for the penalized arm (default 5)
#   EVAL_ARGS     shared evaluate options (default: --candidates 20 --particles 4 --eval-episodes 20)
#   GPUS, MAX_PARALLEL_PER_GPU, PROBE_PYTHON, PROBE_DEVICE   as in run_all_d4rl.sh
#
# Re-running skips finished arms; a failed arm is renamed *.failed.<ts> and listed at the end.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${MBORL_DATA_ROOT:-${LOM_NAS_ROOT:-$HOME/mborl-data}}"
RUNS_ROOT="${RUNS_ROOT:-$DATA_ROOT/mode-probe-runs}"
SWEEP_ROOT="${SWEEP_ROOT:-$DATA_ROOT/mode-probe-gates/penalty-sweep}"
export D4RL_DATASET_DIR="${D4RL_DATASET_DIR:-$DATA_ROOT/datasets}"

PROBE_PYTHON="${PROBE_PYTHON:-python}"
PROBE_DEVICE="${PROBE_DEVICE:-cuda}"
ENVS="${ENVS:-halfcheetah-medium-expert-v2 hopper-medium-expert-v2 walker2d-medium-expert-v2 halfcheetah-medium-replay-v2 hopper-medium-replay-v2 walker2d-medium-replay-v2}"
SEEDS="${SEEDS:-0 1 2}"
PENALTIES="${PENALTIES:-0 0.3 1 3 10 30}"
PENALTY_KIND="${PENALTY_KIND:-state}"
HORIZON="${HORIZON:-5}"
METHOD="${METHOD:-mixture_action}"
EVAL_ARGS="${EVAL_ARGS:---candidates 20 --particles 4 --eval-episodes 20}"
MAX_PARALLEL_PER_GPU="${MAX_PARALLEL_PER_GPU:-2}"
LOG_DIR="$SWEEP_ROOT/launcher-logs"
mkdir -p "$SWEEP_ROOT" "$LOG_DIR"

case "$PENALTY_KIND" in
    state)  PENALTY_FLAG="--state-penalty" ;;
    reward) PENALTY_FLAG="--reward-penalty" ;;
    *) echo "PENALTY_KIND must be state or reward" >&2; exit 2 ;;
esac

if [ -n "${GPUS:-}" ]; then
    read -ra gpu_list <<< "$GPUS"
else
    mapfile -t gpu_list < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
num_gpus=${#gpu_list[@]}
[ "$num_gpus" -gt 0 ] || { echo "No GPU found (set GPUS=\"0 1 ...\")." >&2; exit 1; }
max_jobs=$((num_gpus * MAX_PARALLEL_PER_GPU))

echo ">>> bundles from : $RUNS_ROOT"
echo ">>> output root  : $SWEEP_ROOT"
echo ">>> arms         : h0 (control) + h${HORIZON}_${PENALTY_KIND}{$PENALTIES}  method=$METHOD"
echo ">>> tasks        : $ENVS"
echo ">>> seeds        : $SEEDS"
echo ">>> GPUs         : ${gpu_list[*]} (max $max_jobs concurrent jobs)"

# One arm = one evaluate call into its own directory.
run_arm() {
    local bundle="$1" env="$2" out="$3"; shift 3
    if [ -f "$out/episodes.jsonl" ]; then
        echo ">>> $(basename "$out") exists, skipping"
        return 0
    fi
    rm -rf "$out"
    if ! "$PROBE_PYTHON" -m experiments.mode_probe evaluate \
            --checkpoint "$bundle" --env "$env" --device "$PROBE_DEVICE" \
            --output "$out" --methods "$METHOD" $EVAL_ARGS "$@"; then
        mv "$out" "$out.failed.$(date +%Y%m%d_%H%M%S)" 2>/dev/null
        echo "$(basename "$out")" >> "$(dirname "$out")/FAILED"
        return 1
    fi
}

run_seed() {
    local env="$1" seed="$2" gpu="$3"
    local bundle="$RUNS_ROOT/$env/seed_$seed/bundle.pt"
    local seed_dir="$SWEEP_ROOT/$env/seed_$seed"
    export CUDA_VISIBLE_DEVICES="$gpu"
    if [ ! -f "$bundle" ]; then
        echo "missing bundle $bundle" | tee "$seed_dir/FAILED" >&2
        return 1
    fi
    mkdir -p "$seed_dir"
    rm -f "$seed_dir/FAILED"
    run_arm "$bundle" "$env" "$seed_dir/h0" --horizons 0
    for p in $PENALTIES; do
        run_arm "$bundle" "$env" "$seed_dir/h${HORIZON}_${PENALTY_KIND}${p}" --horizons "$HORIZON" "$PENALTY_FLAG" "$p"
    done
}

i=0
for seed in $SEEDS; do
    for env in $ENVS; do
        while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do sleep 30; done
        gpu=${gpu_list[$((i % num_gpus))]}
        echo ">>> launching $env seed $seed on GPU $gpu"
        run_seed "$env" "$seed" "$gpu" > "$LOG_DIR/${env}_seed${seed}.log" 2>&1 &
        i=$((i + 1))
        sleep 2
    done
done
wait

failed=$(find "$SWEEP_ROOT" -name FAILED 2>/dev/null)
if [ -n "$failed" ]; then
    echo ">>> FAILED arms (see $LOG_DIR):" >&2
    for f in $failed; do echo "    $(dirname "$f" | sed "s|$SWEEP_ROOT/||"): $(tr '\n' ' ' < "$f")" >&2; done
fi

echo ">>> summary:"
"$PROBE_PYTHON" -m experiments.mode_probe.gates.summarize_sweep --sweep-root "$SWEEP_ROOT" --horizon "$HORIZON" \
    | tee "$SWEEP_ROOT/summary.txt"
