from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def build_transitions_from_minari(dataset, source_id: int) -> dict[str, np.ndarray]:
    """把一个 Minari 数据集展开成 transition 数组。

    额外保存 next_actions (SARSA 学 Q^{pi_b} 需要 a_{t+1}) 和 source_ids
    (记录该 transition 来自哪个数据集, 后续做模式-来源对应分析用)。
    episode 最后一步的 next_action 用当前动作占位, 因为 done=1 时 TD 目标
    不会用到它。截断(truncation)也按 done 处理, 与 TD3+BC_minari 的做法一致。
    """
    states, actions, rewards, next_states, next_actions, not_dones = [], [], [], [], [], []

    for episode in dataset.iterate_episodes():
        obs = np.asarray(episode.observations, dtype=np.float32)
        act = np.asarray(episode.actions, dtype=np.float32)
        rew = np.asarray(episode.rewards, dtype=np.float32)
        term = np.asarray(episode.terminations)
        trunc = np.asarray(episode.truncations)
        T = act.shape[0]

        states.append(obs[:T])
        actions.append(act)
        rewards.append(rew.reshape(-1, 1))
        next_states.append(obs[1 : T + 1])
        # 下一动作在 episode 内平移一位, 最后一步用当前动作占位 (done=1 时不会被用到)
        next_actions.append(np.concatenate([act[1:], act[-1:]], axis=0))
        done = np.logical_or(term, trunc).astype(np.float32).reshape(-1, 1)
        not_dones.append(1.0 - done)

    merged = {
        "states": np.concatenate(states, axis=0),
        "actions": np.concatenate(actions, axis=0),
        "rewards": np.concatenate(rewards, axis=0),
        "next_states": np.concatenate(next_states, axis=0),
        "next_actions": np.concatenate(next_actions, axis=0),
        "not_dones": np.concatenate(not_dones, axis=0),
    }
    n = merged["states"].shape[0]
    merged["source_ids"] = np.full((n, 1), source_id, dtype=np.int64)
    return merged


def save_mixed_dataset(path: str | Path, parts: list[dict[str, np.ndarray]],
                       dataset_ids: list[str]) -> None:
    merged = {
        key: np.concatenate([p[key] for p in parts], axis=0)
        for key in parts[0]
    }
    # 状态标准化统计量在混合后的全体数据上计算 (原始数据保存, 各阶段加载时再标准化)
    mean = merged["states"].mean(axis=0, keepdims=True)
    std = merged["states"].std(axis=0, keepdims=True) + 1e-3
    merged["state_mean"] = mean.astype(np.float32)
    merged["state_std"] = std.astype(np.float32)
    merged["dataset_ids_json"] = np.asarray(json.dumps(dataset_ids))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **merged)


class TransitionBuffer:
    """加载 00_prepare_data.py 的产物, 状态在加载时统一标准化。"""

    def __init__(self, path: str | Path, device: torch.device):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}. Run 00_prepare_data.py first.")

        with np.load(path, allow_pickle=False) as archive:
            self.dataset_ids = json.loads(str(archive["dataset_ids_json"].item()))
            self.mean = archive["state_mean"]
            self.std = archive["state_std"]
            states = (archive["states"] - self.mean) / self.std
            next_states = (archive["next_states"] - self.mean) / self.std

            self.device = device
            self.states = torch.tensor(states, dtype=torch.float32, device=device)
            self.actions = torch.tensor(archive["actions"], dtype=torch.float32, device=device)
            self.rewards = torch.tensor(archive["rewards"], dtype=torch.float32, device=device)
            self.next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
            self.next_actions = torch.tensor(archive["next_actions"], dtype=torch.float32, device=device)
            self.not_dones = torch.tensor(archive["not_dones"], dtype=torch.float32, device=device)
            self.source_ids = torch.tensor(archive["source_ids"], device=device)

        self.size = self.states.shape[0]
        self.state_dim = self.states.shape[1]
        self.action_dim = self.actions.shape[1]

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "next_actions": self.next_actions[idx],
            "not_dones": self.not_dones[idx],
        }

    def train_val_split(self, val_ratio: float = 0.05, seed: int = 0):
        """给模型训练用的固定训练/验证划分 (返回索引张量)。"""
        generator = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(self.size, generator=generator).to(self.device)
        n_val = max(1, int(self.size * val_ratio))
        return perm[n_val:], perm[:n_val]
