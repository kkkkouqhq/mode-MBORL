"""Aggregate offline-RL results across seeds and compare against reference scores.

Supports two log layouts:
  * LOM (official code):      $LOM_NAS_ROOT/runs/<env>_seed<k>_<ts>/**/progress.csv
                               metric column: eval/normalized_score
  * OfflineRL-Kit (any algo): $LOM_NAS_ROOT/mopo-runs/log/<env>/<algo>&.../seed_<k>&.../record/policy_training_progress.csv
                               metric column: eval/normalized_episode_reward

Final score of one run = mean of its last 10 evaluations (the convention used
by both LOM and OfflineRL-Kit). Per task we report mean +- std over seeds.

Usage:
    pixi run summarize                 # LOM vs. paper Table 1
    pixi run summarize-mopo            # MOPO vs. OfflineRL-Kit reference
    python scripts/summarize_results.py --algo combo --log-dir /path/to/log
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

# LOM, ICLR 2025 Table 1 (mean +- std over 4 seeds)
LOM_PAPER = {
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

# OfflineRL-Kit README benchmark (4 seeds, D4RL v2). The original MOPO paper
# reports on D4RL v0, so these re-runs are the right v2 reference.
ORLKIT_REF = {
    "mopo": {
        "halfcheetah-medium-v2": (72.4, 4.2),
        "hopper-medium-v2": (62.8, 38.1),
        "walker2d-medium-v2": (84.1, 3.2),
        "halfcheetah-medium-replay-v2": (72.1, 3.8),
        "hopper-medium-replay-v2": (92.7, 20.7),
        "walker2d-medium-replay-v2": (85.9, 5.3),
        "halfcheetah-medium-expert-v2": (83.6, 12.5),
        "hopper-medium-expert-v2": (74.6, 44.2),
        "walker2d-medium-expert-v2": (108.2, 4.3),
    },
    "combo": {
        "halfcheetah-medium-v2": (71.9, 8.5),
        "hopper-medium-v2": (84.7, 9.3),
        "walker2d-medium-v2": (83.9, 2.0),
        "halfcheetah-medium-replay-v2": (66.5, 6.5),
        "hopper-medium-replay-v2": (90.1, 25.2),
        "walker2d-medium-replay-v2": (89.4, 6.4),
        "halfcheetah-medium-expert-v2": (98.2, 0.2),
        "hopper-medium-expert-v2": (108.8, 2.6),
        "walker2d-medium-expert-v2": (110.0, 0.2),
    },
    "mobile": {
        "halfcheetah-medium-v2": (75.8, 0.8),
        "hopper-medium-v2": (103.6, 1.0),
        "walker2d-medium-v2": (88.3, 2.5),
        "halfcheetah-medium-replay-v2": (71.9, 3.2),
        "hopper-medium-replay-v2": (105.1, 1.3),
        "walker2d-medium-replay-v2": (90.5, 1.7),
        "halfcheetah-medium-expert-v2": (100.9, 1.5),
        "hopper-medium-expert-v2": (112.5, 0.2),
        "walker2d-medium-expert-v2": (114.5, 2.2),
    },
}

TASK_ORDER = list(LOM_PAPER)
LAST_K = 10


def collect_lom(runs_root, full_evals=100):
    """Return {env: {seed: (final_score, n_evals)}} for LOM runs."""
    run_re = re.compile(r"^(?P<env>.+)_seed(?P<seed>-?\d+)_\d{8}_\d{6}$")
    results = defaultdict(dict)
    pattern = os.path.join(runs_root, "*", "**", "progress.csv")
    for csv_path in sorted(glob.glob(pattern, recursive=True)):
        run_dir = os.path.relpath(csv_path, runs_root).split(os.sep)[0]
        m = run_re.match(run_dir)
        if not m:
            continue
        scores = _read_scores(csv_path, "eval/normalized_score")
        if scores is not None:
            # sorted glob => later timestamps overwrite earlier ones
            results[m["env"]][int(m["seed"])] = (scores.tail(LAST_K).mean(), len(scores))
    return results, full_evals


def collect_orlkit(log_root, algo, full_evals=None):
    """Return {env: {seed: (final_score, n_evals)}} for OfflineRL-Kit runs."""
    seed_re = re.compile(r"seed_(?P<seed>-?\d+)&timestamp_(?P<ts>[\d-]+)")
    results = defaultdict(dict)
    for env in sorted(os.listdir(log_root)) if os.path.isdir(log_root) else []:
        env_dir = os.path.join(log_root, env)
        for algo_dir in sorted(os.listdir(env_dir)):
            if algo_dir.split("&")[0] != algo:
                continue
            pattern = os.path.join(env_dir, algo_dir, "*", "record", "policy_training_progress.csv")
            for csv_path in sorted(glob.glob(pattern)):
                m = seed_re.search(csv_path)
                if not m:
                    continue
                scores = _read_scores(csv_path, "eval/normalized_episode_reward")
                if scores is not None:
                    results[env][int(m["seed"])] = (scores.tail(LAST_K).mean(), len(scores))
    if full_evals is None:  # infer expected length from the longest run
        lengths = [n for s in results.values() for _, n in s.values()]
        full_evals = max(lengths) if lengths else 0
    return results, full_evals


def _read_scores(csv_path, column):
    try:
        df = pd.read_csv(csv_path)
        scores = df[column].dropna()
    except Exception as e:
        print(f"skip {csv_path}: {e}")
        return None
    return scores if len(scores) else None


def print_table(results, reference, full_evals, title):
    print(f"\n=== {title} ===")
    print(f"{'task':<30} {'ours (mean+-std)':>18} {'seeds':>6} {'reference':>14} {'diff':>7}")
    print("-" * 80)
    ours_all, ref_all, incomplete = [], [], []
    tasks = TASK_ORDER + sorted(set(results) - set(TASK_ORDER))
    for env in tasks:
        ref = reference.get(env)
        ref_str = f"{ref[0]:>8.1f} +- {ref[1]:<4.1f}" if ref else f"{'n/a':>14}"
        if env not in results:
            if ref:
                print(f"{env:<30} {'no runs':>18} {'-':>6} {ref_str}")
            continue
        runs = results[env]
        finals = [v[0] for v in runs.values()]
        mean, std = np.mean(finals), np.std(finals)
        diff_str = f"{mean - ref[0]:>+6.1f}" if ref else ""
        if ref:
            ours_all.append(mean)
            ref_all.append(ref[0])
        print(f"{env:<30} {mean:>10.1f} +- {std:<5.1f} {len(finals):>5} {ref_str} {diff_str}")
        for seed, (_, n) in sorted(runs.items()):
            if full_evals and n < full_evals:
                incomplete.append(f"{env} seed {seed}: {n}/{full_evals} evals")
    if ours_all:
        print("-" * 80)
        print(f"{'average over ' + str(len(ours_all)) + ' tasks':<30} {np.mean(ours_all):>10.1f} "
              f"{'':>8} {np.mean(ref_all):>14.1f} {np.mean(ours_all) - np.mean(ref_all):>+7.1f}")
    if incomplete:
        print("\nIncomplete runs (interpret with care):")
        for line in incomplete:
            print("  " + line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="lom",
                        help="'lom' or an OfflineRL-Kit algo name (mopo, combo, mobile, ...)")
    parser.add_argument("--log-dir", default=None,
                        help="override the log root (default: derived from $LOM_NAS_ROOT)")
    args = parser.parse_args()

    # MBORL_DATA_ROOT is the generic name; LOM_NAS_ROOT is kept for backwards compatibility.
    nas_root = (os.environ.get("MBORL_DATA_ROOT")
                or os.environ.get("LOM_NAS_ROOT")
                or os.path.expanduser("~/mborl-data"))
    algo = args.algo.lower()
    if algo == "lom":
        root = args.log_dir or os.path.join(nas_root, "runs")
    else:
        root = args.log_dir or os.path.join(nas_root, "mopo-runs", "log")
    print(f"reading logs from: {root}")
    if not os.path.isdir(root):
        print(f"WARNING: {root} does not exist. Results are written to the data root that was\n"
              "         exported when training was launched (MBORL_DATA_ROOT / LOM_NAS_ROOT).\n"
              "         Export the same value here, or pass --log-dir explicitly.")

    if algo == "lom":
        results, full = collect_lom(root)
        print_table(results, LOM_PAPER, full, "LOM vs. paper Table 1 (ICLR 2025)")
    else:
        results, full = collect_orlkit(root, algo)
        ref = ORLKIT_REF.get(algo, {})
        note = "OfflineRL-Kit README benchmark" if ref else "no reference available"
        print_table(results, ref, full, f"{algo.upper()} vs. {note}")


if __name__ == "__main__":
    main()
