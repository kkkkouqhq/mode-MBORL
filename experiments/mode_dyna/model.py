"""Probabilistic ensemble dynamics for phase 2, with the same step interface as ForkEnv.

Predicts Gaussian (delta x, delta y, delta vx, delta vy, reward) from (s, a). The mud bits are
copied through; termination uses the known goal rule and adds the goal bonus (termination
function given, as in MOPO). `step` samples a random member per row and a Gaussian sample, and
returns the ensemble disagreement (norm of the member-mean standard deviation in normalised
units) as `unc` for penalties.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .fork_env import ForkEnv


def mlp(n_in, n_out, hidden, layers=3):
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, n_out))


class Member(nn.Module):
    def __init__(self, n_in, n_out, hidden):
        super().__init__()
        self.net = mlp(n_in, 2 * n_out, hidden)

    def forward(self, x):
        mu, raw = self.net(x).chunk(2, -1)
        return mu, -6. + 8. * torch.sigmoid(raw)   # bounded log-variance


class Ensemble(nn.Module):
    def __init__(self, state_dim, action_dim, members, hidden, in_mean, in_std, out_mean, out_std):
        super().__init__()
        self.members = nn.ModuleList([Member(state_dim + action_dim, 5, hidden) for _ in range(members)])
        for name, v in (('in_mean', in_mean), ('in_std', in_std), ('out_mean', out_mean), ('out_std', out_std)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32))

    def predict(self, s, a):
        x = (torch.cat([s, a], -1) - self.in_mean) / self.in_std
        outs = [m(x) for m in self.members]
        mu = torch.stack([o[0] for o in outs]) * self.out_std + self.out_mean          # (M, N, 5)
        std = torch.stack([(.5 * o[1]).exp() for o in outs]) * self.out_std
        return mu, std


class LearnedDynamics:
    """Step function over a trained ensemble; mirrors ForkEnv.step's signature and return values."""
    def __init__(self, env: ForkEnv, ensemble: Ensemble, device, sample=True):
        self.env, self.net, self.device, self.sample = env, ensemble.to(device).eval(), device, sample

    @torch.no_grad()
    def step(self, s, a, rng=None):
        st = torch.as_tensor(np.asarray(s, np.float32), device=self.device)
        at = torch.as_tensor(np.clip(np.asarray(a, np.float32), -1, 1), device=self.device)
        mu, std = self.net.predict(st, at)
        M, N, _ = mu.shape
        member = torch.randint(M, (N,), device=self.device)
        rows = torch.arange(N, device=self.device)
        pick_mu, pick_std = mu[member, rows], std[member, rows]
        out = pick_mu + pick_std * torch.randn_like(pick_mu) if self.sample else pick_mu
        unc = (mu[:, :, :4].std(0, unbiased=False) / self.net.out_std[:4]).norm(dim=-1)
        out, unc = out.cpu().numpy(), unc.cpu().numpy()
        nxt = s.copy()
        nxt[:, :4] = s[:, :4] + out[:, :4]
        nxt[:, 0] = np.clip(nxt[:, 0], 0., self.env.length)
        nxt[:, 1] = np.clip(nxt[:, 1], 0., 1.)
        nxt[:, 2:4] = np.clip(nxt[:, 2:4], -self.env.vlim, self.env.vlim)
        done = nxt[:, 0] >= self.env.goal_x
        r = out[:, 4] + self.env.r_goal * done
        collided = out[:, 4] < -2.                                   # predicted step reward below -1 - c_wall/2
        return nxt.astype(np.float32), r.astype(np.float32), done, dict(collided=collided, mud=np.zeros(N, bool), unc=unc)


def targets(data, env):
    s, s2, r = data['observations'], data['next_observations'], data['rewards'].astype(np.float32)
    delta = (s2[:, :4] - s[:, :4]).astype(np.float32)
    step_r = r - env.r_goal * data['terminals'].astype(np.float32)   # learn the per-step part only
    return np.concatenate([delta, step_r[:, None]], 1)


def train_ensemble(data, env, device, *, members=5, hidden=200, steps=20000, batch=512, lr=1e-3, holdout=.1, seed=0, log_every=2000):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    episodes = np.unique(data['episode_ids'])
    rng.shuffle(episodes)
    val_eps = episodes[:max(1, int(len(episodes) * holdout))]
    val = np.isin(data['episode_ids'], val_eps)
    X = np.concatenate([data['observations'], data['actions']], 1).astype(np.float32)
    Y = targets(data, env)
    in_mean, in_std = X[~val].mean(0), X[~val].std(0) + 1e-6
    out_mean, out_std = Y[~val].mean(0), Y[~val].std(0) + 1e-6
    net = Ensemble(X.shape[1] - 2, 2, members, hidden, in_mean, in_std, out_mean, out_std).to(device)
    Xt, Yt = torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device)
    train_idx = torch.as_tensor(np.flatnonzero(~val), device=device)
    val_idx = torch.as_tensor(np.flatnonzero(val), device=device)
    boots = [train_idx[torch.randint(len(train_idx), (len(train_idx),), device=device)] for _ in range(members)]
    opts = [torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5) for m in net.members]
    yn = lambda idx: (Yt[idx] - net.out_mean) / net.out_std
    xn = lambda idx: (Xt[idx] - net.in_mean) / net.in_std
    best, best_state, history = [float('inf')] * members, [None] * members, []
    for step in range(1, steps + 1):
        for j, (m, opt) in enumerate(zip(net.members, opts)):
            idx = boots[j][torch.randint(len(train_idx), (batch,), device=device)]
            mu, logvar = m(xn(idx))
            loss = (((mu - yn(idx)) ** 2) * (-logvar).exp() + logvar).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                row = dict(step=step)
                for j, m in enumerate(net.members):
                    mu, logvar = m(xn(val_idx))
                    nll = float((((mu - yn(val_idx)) ** 2) * (-logvar).exp() + logvar).mean())
                    mse = ((mu * net.out_std + net.out_mean - Yt[val_idx]) ** 2).mean(0)
                    row[f'val_nll_{j}'] = nll
                    if nll < best[j]:
                        best[j], best_state[j] = nll, copy.deepcopy(m.state_dict())
                row['val_rmse_state'] = float(mse[:4].sqrt().mean())
                row['val_rmse_reward'] = float(mse[4].sqrt())
                history.append(row)
                print(f'  model step {step}: val nll {np.mean([row[f"val_nll_{j}"] for j in range(members)]):.3f} '
                      f'state rmse {row["val_rmse_state"]:.4f} reward rmse {row["val_rmse_reward"]:.3f}', flush=True)
    for m, state in zip(net.members, best_state):
        m.load_state_dict(state)
    return net.eval(), dict(history=history, validation_episodes=int(len(val_eps)), members=members, hidden=hidden,
                            in_mean=in_mean.tolist(), in_std=in_std.tolist(), out_mean=out_mean.tolist(), out_std=out_std.tolist())


def save_ensemble(net, meta, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), meta=meta, members=len(net.members),
                    hidden=net.members[0].net[0].out_features, state_dim=net.in_mean.shape[0] - 2), path)


def load_ensemble(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ck['meta']
    net = Ensemble(ck['state_dim'], 2, ck['members'], ck['hidden'], m['in_mean'], m['in_std'], m['out_mean'], m['out_std'])
    net.load_state_dict(ck['state'])
    return net.to(device).eval(), m
