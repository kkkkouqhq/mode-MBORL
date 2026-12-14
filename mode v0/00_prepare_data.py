"""阶段 0: 下载 Minari 数据集并混合成异质数据集。

多模态数据的构造方式: 把不同水平策略采的数据混合 (如 medium + expert),
等价于 D4RL 的 medium-expert —— 同一状态附近存在来自不同策略的冲突动作。

用法:
  python 00_prepare_data.py --dataset_ids mujoco/hopper/medium-v0 mujoco/hopper/expert-v0
"""
from __future__ import annotations

import argparse

import minari
import numpy as np

from common import ARTIFACT_DIR
from data_utils import build_transitions_from_minari, save_mixed_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_ids", type=str, nargs="+",
        default=["mujoco/hopper/medium-v0", "mujoco/hopper/expert-v0"],
        help="要混合的 Minari 数据集 (同一环境的不同来源)",
    )
    parser.add_argument("--output", type=str, default=str(ARTIFACT_DIR / "data.npz"))
    args = parser.parse_args()

    parts = []
    for source_id, dataset_id in enumerate(args.dataset_ids):
        print(f"[{source_id}] Loading Minari dataset: {dataset_id}")
        dataset = minari.load_dataset(dataset_id, download=True)
        transitions = build_transitions_from_minari(dataset, source_id)
        parts.append(transitions)

        n = transitions["states"].shape[0]
        n_episodes = int((1.0 - transitions["not_dones"]).sum())
        avg_return = transitions["rewards"].sum() / max(n_episodes, 1)
        print(f"    transitions={n}, episodes~{n_episodes}, "
              f"avg_episode_return={avg_return:.1f}")

    save_mixed_dataset(args.output, parts, args.dataset_ids)

    total = sum(p["states"].shape[0] for p in parts)
    print(f"\nSaved mixed dataset to {args.output}")
    print(f"total transitions: {total}")
    print(f"state_dim={parts[0]['states'].shape[1]}, "
          f"action_dim={parts[0]['actions'].shape[1]}")


if __name__ == "__main__":
    main()
