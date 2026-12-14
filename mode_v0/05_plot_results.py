"""阶段 5: 汇总并绘制 H=0 (LOM 基线) 与 H>0 (多步评估) 的学习曲线对比。

自动收集 results/mombo_H*_seed*.npy, 按 horizon 分组, 画均值 ± 标准差。
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    results_dir = Path("results")
    pattern = re.compile(r"mombo_H(\d+)_seed(\d+)\.npy")

    groups: dict[int, list[np.ndarray]] = defaultdict(list)
    for path in sorted(results_dir.glob("mombo_H*_seed*.npy")):
        match = pattern.match(path.name)
        if match:
            groups[int(match.group(1))].append(np.load(path))

    if not groups:
        print("No results found in results/. Run 04_train_policy.py first.")
        return

    plt.figure(figsize=(8, 5))
    for horizon in sorted(groups):
        runs = groups[horizon]
        min_len = min(len(r) for r in runs)
        stacked = np.stack([r[:min_len] for r in runs])   # [n_seeds, T, 2]
        steps = stacked[0, :, 0]
        scores = stacked[:, :, 1]
        mean = scores.mean(axis=0)
        std = scores.std(axis=0)

        label = "LOM-style (H=0)" if horizon == 0 else f"MoMBO (H={horizon})"
        plt.plot(steps, mean, label=f"{label}, {len(runs)} seed(s)")
        plt.fill_between(steps, mean - std, mean + std, alpha=0.2)

        print(f"H={horizon}: final = {mean[-1]:.1f} ± {std[-1]:.1f} "
              f"({len(runs)} seeds)")

    plt.xlabel("training steps")
    plt.ylabel("normalized score")
    plt.title("Multi-step mode evaluation vs one-step (LOM-style) baseline")
    plt.legend()
    plt.grid(alpha=0.3)
    out = results_dir / "comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    main()
