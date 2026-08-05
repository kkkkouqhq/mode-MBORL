#!/usr/bin/env bash
# One-time setup: MuJoCo 2.1.0 binaries + LOM source + d4rl.
# Run inside the pixi environment:  pixi run setup
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Pinned for reproducibility (LOM master as of 2025-02-23).
LOM_COMMIT="e7cf8a37b05adeb983af8c288abd06f1c37e9f40"

# ---------------------------------------------------------------------------
# 1. MuJoCo 2.1.0 binaries (required by mujoco-py 2.1.2.14)
# ---------------------------------------------------------------------------
MUJOCO_DIR="${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}"
if [ ! -f "$MUJOCO_DIR/bin/libmujoco210.so" ]; then
    echo ">>> Downloading MuJoCo 2.1.0 to $MUJOCO_DIR ..."
    mkdir -p "$(dirname "$MUJOCO_DIR")"
    tmp_tar="$(mktemp --suffix=.tar.gz)"
    curl -fL -o "$tmp_tar" https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz
    tar -xzf "$tmp_tar" -C "$(dirname "$MUJOCO_DIR")"
    rm -f "$tmp_tar"
else
    echo ">>> MuJoCo 2.1.0 already present at $MUJOCO_DIR"
fi

# ---------------------------------------------------------------------------
# 2. LOM source code
# ---------------------------------------------------------------------------
if [ ! -d "$REPO_ROOT/LOM/.git" ]; then
    echo ">>> Cloning LOM ..."
    git clone https://github.com/MianchuWang/LOM.git "$REPO_ROOT/LOM"
fi
git -C "$REPO_ROOT/LOM" fetch --quiet origin
git -C "$REPO_ROOT/LOM" checkout --quiet "$LOM_COMMIT"
echo ">>> LOM pinned at $LOM_COMMIT"

# ---------------------------------------------------------------------------
# 3. d4rl (no-deps: dm_control / mjrl / carla are not needed for locomotion)
# ---------------------------------------------------------------------------
if ! python -c "import mjrl" >/dev/null 2>&1; then
    echo ">>> Installing mjrl (needed for d4rl env registration) ..."
    pip install --no-deps "git+https://github.com/aravindr93/mjrl@master"
fi
if ! python -c "import d4rl" >/dev/null 2>&1; then
    echo ">>> Installing d4rl ..."
    pip install --no-deps "git+https://github.com/Farama-Foundation/D4RL.git"
else
    echo ">>> d4rl already installed"
fi

# ---------------------------------------------------------------------------
# 4. Trigger the mujoco-py cython build (one-off, takes a few minutes)
# ---------------------------------------------------------------------------
echo ">>> Compiling mujoco-py (first import) ..."
python -c "import mujoco_py; print('mujoco-py OK:', mujoco_py.__version__)"

echo ">>> Setup complete. Next: pixi run check"
