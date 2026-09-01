"""阶段 3: SARSA 式训练行为策略的 Q 函数 Q^{pi_b} (LOM Eq. 16)。

TD 目标里的下一动作直接取数据集中的 a_{t+1}, 不做任何 max —— 学到的是
"之后按数据平均行为走"的价值, 这正是 LOM 短视性的来源, 也是我们
H 步 rollout 要改进的对象 (rollout 只用它做末端截断)。
"""
from __future__ import annotations

import argparse

import torch

from common import ARTIFACT_DIR, resolve_device, set_seed
from data_utils import TransitionBuffer
from networks import QNetwork


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(ARTIFACT_DIR / "data.npz"))
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--polyak", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    buffer = TransitionBuffer(args.data, device)

    q_net = QNetwork(buffer.state_dim, buffer.action_dim).to(device)
    q_target = QNetwork(buffer.state_dim, buffer.action_dim).to(device)
    q_target.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        batch = buffer.sample(args.batch_size)
        with torch.no_grad():
            target = batch["rewards"] + args.gamma * batch["not_dones"] * q_target(
                batch["next_states"], batch["next_actions"])
        q = q_net(batch["states"], batch["actions"])
        loss = ((q - target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for p, p_targ in zip(q_net.parameters(), q_target.parameters()):
                p_targ.mul_(args.polyak).add_(p, alpha=1 - args.polyak)

        if step % 10000 == 0:
            print(f"step {step}: td_loss={loss.item():.4f}, "
                  f"q_mean={q.mean().item():.2f}")

    out_path = ARTIFACT_DIR / "critic.pt"
    torch.save({
        "state_dict": q_net.state_dict(),
        "state_dim": buffer.state_dim,
        "action_dim": buffer.action_dim,
        "gamma": args.gamma,
    }, out_path)
    print(f"Saved critic to {out_path}")


if __name__ == "__main__":
    main()
