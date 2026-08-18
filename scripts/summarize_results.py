"""Aggregate LOM reproduction results and compare against the paper.

Scans $LOM_NAS_ROOT/runs/*/ for progress.csv files, computes each run's
final score (mean of the last 10 evaluations), aggregates mean +- std across
seeds per task, and prints a table next to the paper's Table 1 values.

Usage:  pixi run summarize
"""
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

# LOM column of Table 1 (ICLR 2025, mean +- std over 4 seeds)
PAPER = {
    "halfcheetah-medium-v2": (51.0, 0.7),
    "hopper-medium-v2": (100.8, 1.4),
    "walker2d-medium-v2": (85.1, 0.7),
    "halfcheetah-medium-replay-v2": (48.8, 0.7),
    "hopper-medium-replay-v2": (99.2, 1.1),
    "walker2d-medium-replay-v2": (84.8, 1.0),
    "halfcheetah-medium-expert-v2": (92.7, 1.3),
    "hopper-medium-expert-v2": (110.1, 1.4),
    "walker2d-medium-expert-v2": (111.3, 0.8),
    "halfcheetah-expert-v2": (95.2, 0.4),
    "hopper-expert-v2": (111.0, 0.8),
    "walker2d-expert-v2": (109.3, 1.1),
    "halfcheetah-full-replay-v2": (76.6, 1.2),
    "hopper-full-replay-v2": (102.0, 2.7),
    "walker2d-full-replay-v2": (97.9, 0.9),
}

FULL_RUN_EVALS = 100  # 1M steps / eval_every 10k
RUN_DIR_RE = re.compile(r"^(?P<env>.+)_seed(?P<seed>-?\d+)_\d{8}_\d{6}$")

nas_root = os.environ.get("LOM_NAS_ROOT", os.path.expanduser("~/lom-data"))
runs_root = os.path.join(nas_root, "runs")

# env -> {seed: (score, n_evals)}; keep only the latest run per (env, seed)
results = defaultdict(dict)
incomplete = []

for csv_path in sorted(glob.glob(os.path.join(runs_root, "*", "**", "progress.csv"),
                                 recursive=True)):
    run_dir = os.path.relpath(csv_path, runs_root).split(os.sep)[0]
    m = RUN_DIR_RE.match(run_dir)
    if not m:
        continue
    env, seed = m.group("env"), int(m.group("seed"))
    try:
        df = pd.read_csv(csv_path)
        scores = df["eval/normalized_score"].dropna()
    except Exception as e:
        print(f"skip {run_dir}: {e}")
        continue
    if len(scores) == 0:
        continue
    final = scores.tail(10).mean()
    # sorted glob means later timestamps overwrite earlier ones
    results[env][seed] = (final, len(scores))
    if len(scores) < FULL_RUN_EVALS:
        incomplete.append(f"{env} seed {seed}: {len(scores)}/{FULL_RUN_EVALS} evals")

print(f"{'task':<30} {'ours (mean+-std)':>18} {'seeds':>6} {'paper':>14} {'diff':>7}")
print("-" * 80)
ours_all, paper_all = [], []
for env in PAPER:
    paper_mean, paper_std = PAPER[env]
    if env in results:
        finals = [v[0] for v in results[env].values()]
        mean, std = np.mean(finals), np.std(finals)
        diff = mean - paper_mean
        ours_all.append(mean)
        paper_all.append(paper_mean)
        print(f"{env:<30} {mean:>10.1f} +- {std:<5.1f} {len(finals):>5} "
              f"{paper_mean:>8.1f} +- {paper_std:<4.1f} {diff:>+6.1f}")
    else:
        print(f"{env:<30} {'no runs':>18} {'-':>6} {paper_mean:>8.1f} +- {paper_std:<4.1f}")

if ours_all:
    print("-" * 80)
    print(f"{'average over ' + str(len(ours_all)) + ' tasks':<30} "
          f"{np.mean(ours_all):>10.1f} {'':>8} {np.mean(paper_all):>14.1f} "
          f"{np.mean(ours_all) - np.mean(paper_all):>+7.1f}")

if incomplete:
    print("\nIncomplete runs (excluded nothing, but interpret with care):")
    for line in incomplete:
        print("  " + line)
