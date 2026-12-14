from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

ARTIFACT_DIR = Path("artifacts")

# D4RL 的参考分数 (random / expert), 用于计算 0-100 的归一化分数。
# 注意: Minari 的 mujoco 数据集基于 gymnasium v5 环境, 与老 D4RL (v2) 不完全一致,
# 归一化分数只能作为近似参考, 论文对比时需注明。
D4RL_REF_SCORES = {
    "halfcheetah": (-280.178953, 12135.0),
    "hopper": (-20.272305, 3234.3),
    "walker2d": (1.629008, 4592.3),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(requested)


def infer_env_key(dataset_id: str) -> str | None:
    for key in D4RL_REF_SCORES:
        if key in dataset_id:
            return key
    return None


def normalized_score(env_key: str | None, episode_return: float) -> float:
    """把原始回报换算成 D4RL 风格的 0-100 归一化分数。未知环境时原样返回。"""
    if env_key is None or env_key not in D4RL_REF_SCORES:
        return episode_return
    lo, hi = D4RL_REF_SCORES[env_key]
    return (episode_return - lo) / (hi - lo) * 100.0


def termination_fn(env_key: str | None, next_obs_unnorm: torch.Tensor) -> torch.Tensor:
    """模型 rollout 时判断是否终止。输入未标准化的观测 [B, S], 返回 done [B, 1] (0/1)。

    规则与 gymnasium mujoco 环境的 healthy 条件一致:
      hopper:   z > 0.7 且 |angle| < 0.2 且各维有限且 |.| < 100
      walker2d: 0.8 < z < 2.0 且 |angle| < 1.0
      halfcheetah: 永不终止
    """
    B = next_obs_unnorm.shape[0]
    device = next_obs_unnorm.device
    if env_key == "hopper":
        height = next_obs_unnorm[:, 0]
        angle = next_obs_unnorm[:, 1]
        rest = next_obs_unnorm[:, 1:]
        healthy = (
            torch.isfinite(next_obs_unnorm).all(dim=-1)
            & (rest.abs() < 100.0).all(dim=-1)
            & (height > 0.7)
            & (angle.abs() < 0.2)
        )
        return (~healthy).float().unsqueeze(-1)
    if env_key == "walker2d":
        height = next_obs_unnorm[:, 0]
        angle = next_obs_unnorm[:, 1]
        healthy = (height > 0.8) & (height < 2.0) & (angle.abs() < 1.0)
        return (~healthy).float().unsqueeze(-1)
    # halfcheetah 或未知环境: 不终止
    return torch.zeros(B, 1, device=device)
