#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root, inside an existing compatible D4RL environment.
PROBE_PYTHON="${PROBE_PYTHON:-python}"
PROBE_DEVICE="${PROBE_DEVICE:-cuda}"
ENV_ID="${1:-hopper-medium-expert-v2}"
RUN_DIR="${2:-runs/d4rl-hopper-me}"
case "$ENV_ID" in
  hopper-*) ENV_KEY=hopper ;;
  walker2d-*) ENV_KEY=walker2d ;;
  halfcheetah-*) ENV_KEY=halfcheetah ;;
  *) echo "Unsupported environment: $ENV_ID" >&2; exit 2 ;;
esac

"$PROBE_PYTHON" -m experiments.mode_probe prepare --env "$ENV_ID" --output "$RUN_DIR/data.npz"
RESULTS=()
for PROBE_SEED in 0 1 2 3 4; do
  SEED_DIR="$RUN_DIR/seed_$PROBE_SEED"
  "$PROBE_PYTHON" -m experiments.mode_probe train \
    --data "$RUN_DIR/data.npz" --env-key "$ENV_KEY" \
    --output "$SEED_DIR/bundle.pt" --seed "$PROBE_SEED" --device "$PROBE_DEVICE"
  "$PROBE_PYTHON" -m experiments.mode_probe evaluate \
    --checkpoint "$SEED_DIR/bundle.pt" --env "$ENV_ID" --device "$PROBE_DEVICE" \
    --output "$SEED_DIR/evaluation" --horizons 0 1 3 5 \
    --candidates 20 --particles 4 --eval-episodes 20
  RESULTS+=("$SEED_DIR/evaluation/episodes.jsonl")
done
"$PROBE_PYTHON" -m experiments.mode_probe summarize --inputs "${RESULTS[@]}" --output "$RUN_DIR/summary"
