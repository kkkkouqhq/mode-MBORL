"""阶段 4: 模式评估 + 策略学习 (本课题的核心)。

hyper Q 的两种估计方式, 由 --horizon 切换:
  --horizon 0 : LOM 式一步评估 Q_H(s,u) = E_{a~phi_u}[Q^{pi_b}(s,a)] (对照基线)
  --horizon H : H 步提交式 rollout —— 提交到模式 u, 在动态模型集成中按 phi_u
                连续行动 H 步, 累积惩罚后奖励, 末端用 Q^{pi_b} 截断。
                惩罚 = penalty_coef * 集成分歧度 (固定系数, 最小版本)。

策略提取与 LOM 一致: 在选中模式内做 advantage 加权模仿 (LOM Eq. 18)。

用法示例:
  python 04_train_policy.py --horizon 5 --seed 0
  python 04_train_policy.py --horizon 0 --seed 0     # LOM 基线
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import minari
import numpy as np
import torch

from common import (ARTIFACT_DIR, infer_env_key, normalized_score,
                    resolve_device, set_seed, termination_fn)
from data_utils import TransitionBuffer
from networks import EnsembleDynamics, GaussianPolicy, MDNBehavior, QNetwork


class HyperQEvaluator:
    """给一个 batch 的状态计算每个模式的 hyper Q 值 [B, M]。"""

    def __init__(self, mdn: MDNBehavior, dynamics: EnsembleDynamics,
                 q_net: QNetwork, state_mean: torch.Tensor, state_std: torch.Tensor,
                 env_key: str | None, args):
        self.mdn = mdn
        self.dynamics = dynamics
        self.q_net = q_net
        self.state_mean = state_mean
        self.state_std = state_std
        self.env_key = env_key
        self.horizon = args.horizon
        self.gamma = args.gamma
        self.penalty_coef = args.penalty_coef
        self.num_action_samples = args.num_action_samples
        self.max_action = args.max_action
        self.num_modes = mdn.num_modes

    @torch.no_grad()
    def terminal_value(self, states: torch.Tensor) -> torch.Tensor:
        """V(s) ~= sum_u alpha_u(s) Q(s, mu_u(s)), 混合加权的分量均值 Q。[B,1]"""
        alpha, mu, _ = self.mdn.mode_components(states)
        B, M, A = mu.shape
        flat_states = states.repeat_interleave(M, dim=0)
        q = self.q_net(flat_states, mu.reshape(B * M, A)).view(B, M)
        return (alpha * q).sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        B = states.shape[0]
        M = self.num_modes

        if self.horizon == 0:
            # LOM 式一步评估 (Eq. 17 的蒙特卡洛近似)
            alpha, mu, sigma = self.mdn.mode_components(states)
            A = mu.shape[-1]
            flat_states = states.repeat_interleave(M, dim=0)
            q_sum = torch.zeros(B, M, device=states.device)
            for _ in range(self.num_action_samples):
                a = (mu + sigma * torch.randn_like(mu)).clamp(
                    -self.max_action, self.max_action)
                q_sum += self.q_net(flat_states, a.reshape(B * M, A)).view(B, M)
            return q_sum / self.num_action_samples

        # H 步提交式 rollout: 第 i*M+u 行表示 "从 states[i] 出发提交到模式 u"
        x = states.repeat_interleave(M, dim=0)                       # [B*M, S]
        mode_idx = torch.arange(M, device=states.device).repeat(B)   # [B*M]
        rows = torch.arange(B * M, device=states.device)

        ret = torch.zeros(B * M, 1, device=states.device)
        alive = torch.ones(B * M, 1, device=states.device)
        disc = 1.0

        for _ in range(self.horizon):
            _, mu, sigma = self.mdn.mode_components(x)
            mu_u = mu[rows, mode_idx]                                # [B*M, A]
            sigma_u = sigma[rows, mode_idx]
            a = (mu_u + sigma_u * torch.randn_like(mu_u)).clamp(
                -self.max_action, self.max_action)

            delta, reward, penalty = self.dynamics.predict(x, a)
            ret += disc * alive * (reward - self.penalty_coef * penalty)

            x = x + delta
            x_unnorm = x * self.state_std + self.state_mean
            done = termination_fn(self.env_key, x_unnorm)
            alive = alive * (1.0 - done)
            disc *= self.gamma

        ret += disc * alive * self.terminal_value(x)
        return ret.view(B, M)


@torch.no_grad()
def evaluate(policy: GaussianPolicy, env, mean: np.ndarray, std: np.ndarray,
             env_key: str | None, device: torch.device,
             seed: int, eval_episodes: int = 10):
    returns = []
    for ep in range(eval_episodes):
        obs, _ = env.reset(seed=seed + 1000 + ep)
        done = False
        episode_return = 0.0
        while not done:
            obs_norm = (np.asarray(obs, dtype=np.float32).reshape(1, -1) - mean) / std
            action = policy.act(
                torch.tensor(obs_norm, device=device)).cpu().numpy().flatten()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += float(reward)
        returns.append(episode_return)

    raw = float(np.mean(returns))
    norm = float(np.mean([normalized_score(env_key, r) for r in returns]))
    return raw, norm, float(np.std(returns))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(ARTIFACT_DIR / "data.npz"))
    parser.add_argument("--horizon", type=int, default=5,
                        help="0 = LOM 式一步评估基线; H>0 = H 步提交式 rollout")
    parser.add_argument("--penalty_coef", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=5.0, help="advantage 温度 (LOM: 5)")
    parser.add_argument("--weight_clip", type=float, default=50.0, help="权重上限 C (LOM: 50)")
    parser.add_argument("--num_action_samples", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eval_freq", type=int, default=10_000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--eval_dataset_id", type=str, default=None,
                        help="用于恢复评估环境的数据集 (默认取混合数据的第一个)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    print("device:", device)

    buffer = TransitionBuffer(args.data, device)
    state_mean = torch.tensor(buffer.mean, dtype=torch.float32, device=device)
    state_std = torch.tensor(buffer.std, dtype=torch.float32, device=device)

    # ---- 加载前置阶段产物 ----
    mdn_ckpt = torch.load(ARTIFACT_DIR / "mdn.pt", map_location=device, weights_only=False)
    mdn = MDNBehavior(mdn_ckpt["state_dim"], mdn_ckpt["action_dim"],
                      mdn_ckpt["num_modes"]).to(device)
    mdn.load_state_dict(mdn_ckpt["state_dict"])
    mdn.eval()

    dyn_ckpt = torch.load(ARTIFACT_DIR / "dynamics.pt", map_location=device, weights_only=False)
    dynamics = EnsembleDynamics(dyn_ckpt["state_dim"], dyn_ckpt["action_dim"],
                                dyn_ckpt["ensemble_size"]).to(device)
    dynamics.load_state_dict(dyn_ckpt["state_dict"])
    dynamics.elite_indices = dyn_ckpt["elite_indices"]
    dynamics.eval()

    critic_ckpt = torch.load(ARTIFACT_DIR / "critic.pt", map_location=device, weights_only=False)
    q_net = QNetwork(critic_ckpt["state_dim"], critic_ckpt["action_dim"]).to(device)
    q_net.load_state_dict(critic_ckpt["state_dict"])
    q_net.eval()

    # ---- 评估环境 ----
    eval_dataset_id = args.eval_dataset_id or buffer.dataset_ids[0]
    env_key = infer_env_key(eval_dataset_id)
    print(f"eval dataset: {eval_dataset_id} (env_key={env_key})")
    eval_dataset = minari.load_dataset(eval_dataset_id, download=True)
    try:
        env = eval_dataset.recover_environment(eval_env=True)
    except (TypeError, ValueError):
        env = eval_dataset.recover_environment()

    assert isinstance(env.action_space, gym.spaces.Box)
    args.max_action = float(env.action_space.high[0])

    # ---- 组装 hyper Q 评估器与策略 ----
    hyper_q = HyperQEvaluator(mdn, dynamics, q_net, state_mean, state_std,
                              env_key, args)
    policy = GaussianPolicy(buffer.state_dim, buffer.action_dim,
                            max_action=args.max_action).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    tag = f"H{args.horizon}_seed{args.seed}"
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    evaluations = []

    raw, norm, std_ret = evaluate(policy, env, buffer.mean, buffer.std,
                                  env_key, device, args.seed, args.eval_episodes)
    print(f"Initial eval: return={raw:.1f}, normalized={norm:.1f} ± {std_ret:.1f}")
    evaluations.append((0, norm))

    mode_usage = torch.zeros(mdn.num_modes, device=device)

    for step in range(1, args.steps + 1):
        batch = buffer.sample(args.batch_size)
        states = batch["states"]

        # 1) 模式评估与选择
        q_modes = hyper_q(states)                       # [B, M]
        best_mode = q_modes.argmax(dim=-1)              # [B]
        mode_usage += torch.bincount(best_mode, minlength=mdn.num_modes).float()

        # 2) 从最优模式采样动作, 计算 advantage (基线 = 模式均值动作的 Q, LOM 5.3 节)
        with torch.no_grad():
            _, mu, sigma = mdn.mode_components(states)
            rows = torch.arange(states.shape[0], device=device)
            mu_u = mu[rows, best_mode]
            sigma_u = sigma[rows, best_mode]
            sampled = (mu_u + sigma_u * torch.randn_like(mu_u)).clamp(
                -args.max_action, args.max_action)
            advantage = q_net(states, sampled) - q_net(states, mu_u)
            weight = torch.exp(advantage / args.beta).clamp(max=args.weight_clip)

        # 3) 加权模仿
        log_prob = policy.log_prob(states, sampled).unsqueeze(-1)
        loss = -(weight * log_prob).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % args.eval_freq == 0:
            raw, norm, std_ret = evaluate(policy, env, buffer.mean, buffer.std,
                                          env_key, device, args.seed,
                                          args.eval_episodes)
            usage = (mode_usage / mode_usage.sum()).cpu().numpy().round(3)
            mode_usage.zero_()
            print(f"step {step}: return={raw:.1f}, normalized={norm:.1f} ± {std_ret:.1f}, "
                  f"loss={loss.item():.4f}, mode_usage={usage}")
            evaluations.append((step, norm))
            np.save(results_dir / f"mombo_{tag}.npy", np.asarray(evaluations))

    torch.save({
        "state_dict": policy.state_dict(),
        "args": vars(args),
    }, results_dir / f"mombo_policy_{tag}.pt")

    with open(results_dir / f"mombo_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "final_normalized": evaluations[-1][1]},
                  f, indent=2, ensure_ascii=False)

    print(f"\nDone. Results: results/mombo_{tag}.npy, "
          f"policy: results/mombo_policy_{tag}.pt")


if __name__ == "__main__":
    main()
