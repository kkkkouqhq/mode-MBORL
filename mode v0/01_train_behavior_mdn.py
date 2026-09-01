"""阶段 1: 训练 MDN 行为模型 (LOM 的第一步, 训练后冻结)。

验收: 验证集 NLL 收敛; 混合系数不塌缩 (打印每个分量的平均权重,
若某分量权重恒为 ~0 说明 M 偏大, 若 avg alpha 集中在单分量说明模式没分开)。
"""
from __future__ import annotations

import argparse

import torch

from common import ARTIFACT_DIR, resolve_device, set_seed
from data_utils import TransitionBuffer
from networks import MDNBehavior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(ARTIFACT_DIR / "data.npz"))
    parser.add_argument("--num_modes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    buffer = TransitionBuffer(args.data, device)

    train_idx, val_idx = buffer.train_val_split(seed=args.seed)
    mdn = MDNBehavior(buffer.state_dim, buffer.action_dim, args.num_modes).to(device)
    optimizer = torch.optim.Adam(mdn.parameters(), lr=args.lr)

    best_val = float("inf")
    best_state = None

    for step in range(1, args.steps + 1):
        idx = train_idx[torch.randint(0, len(train_idx), (args.batch_size,), device=device)]
        loss = mdn.nll_loss(buffer.states[idx], buffer.actions[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 5000 == 0:
            mdn.eval()
            with torch.no_grad():
                val_nll = -mdn.log_prob(
                    buffer.states[val_idx], buffer.actions[val_idx]).mean().item()
                alpha, _, _ = mdn.mode_components(buffer.states[val_idx])
                avg_alpha = alpha.mean(dim=0).cpu().numpy().round(3)
            mdn.train()

            print(f"step {step}: train_nll={loss.item():.4f}, val_nll={val_nll:.4f}, "
                  f"avg_alpha={avg_alpha}")

            if val_nll < best_val:
                best_val = val_nll
                best_state = {k: v.clone() for k, v in mdn.state_dict().items()}

    if best_state is not None:
        mdn.load_state_dict(best_state)

    out_path = ARTIFACT_DIR / "mdn.pt"
    torch.save({
        "state_dict": mdn.state_dict(),
        "num_modes": args.num_modes,
        "state_dim": buffer.state_dim,
        "action_dim": buffer.action_dim,
        "best_val_nll": best_val,
    }, out_path)
    print(f"Saved MDN to {out_path} (best val NLL {best_val:.4f})")


if __name__ == "__main__":
    main()
