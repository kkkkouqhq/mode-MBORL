"""阶段 2: 训练概率动态模型集成 (MOPO/MOBILE 配方)。

模型在标准化状态空间中预测 (delta_s_norm, reward)。
训练结束后按验证 MSE 选 elite, rollout 阶段只用 elite。
"""
from __future__ import annotations

import argparse

import torch

from common import ARTIFACT_DIR, resolve_device, set_seed
from data_utils import TransitionBuffer
from networks import EnsembleDynamics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(ARTIFACT_DIR / "data.npz"))
    parser.add_argument("--ensemble_size", type=int, default=7)
    parser.add_argument("--num_elites", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    buffer = TransitionBuffer(args.data, device)

    ensemble = EnsembleDynamics(
        buffer.state_dim, buffer.action_dim, args.ensemble_size).to(device)
    optimizers = [
        torch.optim.Adam(member.parameters(), lr=args.lr)
        for member in ensemble.members
    ]

    train_idx, val_idx = buffer.train_val_split(seed=args.seed)
    val_states = buffer.states[val_idx]
    val_actions = buffer.actions[val_idx]
    val_targets = torch.cat(
        [buffer.next_states[val_idx] - buffer.states[val_idx],
         buffer.rewards[val_idx]], dim=-1)

    for step in range(1, args.steps + 1):
        # 每个成员用独立的 bootstrap 采样, 保证集成多样性
        for member, optimizer in zip(ensemble.members, optimizers):
            idx = train_idx[torch.randint(0, len(train_idx), (args.batch_size,), device=device)]
            targets = torch.cat(
                [buffer.next_states[idx] - buffer.states[idx], buffer.rewards[idx]],
                dim=-1)
            loss = member.loss(buffer.states[idx], buffer.actions[idx], targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if step % 5000 == 0:
            with torch.no_grad():
                val_mses = []
                for member in ensemble.members:
                    mean, _ = member(val_states, val_actions)
                    val_mses.append(((mean - val_targets) ** 2).mean().item())
            print(f"step {step}: val_mse per member = "
                  f"{[round(v, 5) for v in val_mses]}")

    # 选 elite
    with torch.no_grad():
        val_mses = []
        for member in ensemble.members:
            mean, _ = member(val_states, val_actions)
            val_mses.append(((mean - val_targets) ** 2).mean().item())
    order = sorted(range(len(val_mses)), key=lambda i: val_mses[i])
    ensemble.elite_indices = order[: args.num_elites]
    print(f"Elite members: {ensemble.elite_indices} "
          f"(val MSE: {[round(val_mses[i], 5) for i in ensemble.elite_indices]})")

    out_path = ARTIFACT_DIR / "dynamics.pt"
    torch.save({
        "state_dict": ensemble.state_dict(),
        "ensemble_size": args.ensemble_size,
        "elite_indices": ensemble.elite_indices,
        "state_dim": buffer.state_dim,
        "action_dim": buffer.action_dim,
    }, out_path)
    print(f"Saved dynamics ensemble to {out_path}")


if __name__ == "__main__":
    main()
