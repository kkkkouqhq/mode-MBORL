"""Mode-chunk model: predict the n-step OUTCOME of committing to a behaviour mode, p(s_{t+n}, R_n | s_t, k).

MAC (Park et al., ICLR 2026) replaces the one-step model with an action-chunk model p(s_{t+n} | s_t, a_{t:t+n})
to cut compounding error. Here the chunk is indexed by the MODE instead of by raw actions: the mode controller
closes the loop inside the chunk, so the n-step outcome is a function of (s_t, k) only. The question this script
answers is whether such a model ranks modes better than autoregressive one-step rollouts (mode_ranking_fidelity
of the ensemble is ~0.5 at h=5 on this task), and how its n-step state error compares with (i) the autoregressive
ensemble and (ii) an open-loop action-chunk model (MAC style) fit on the same windows.

Usage:
    python -m experiments.mode_dyna.chunk_model --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz \
        --model $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --chunk 5 20 --device cuda
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn

from .behaviors import make_choice, policy_from_choice
from .model import LearnedDynamics, load_ensemble, mlp
from .run_phase1 import env_from_meta, load_dataset


def windows(data, n, gamma):
    """(s_t, k_t, a_{t:t+n}, s_{t+n}, R_n, alive) for windows inside one episode with a constant mode label."""
    ep, lab = data['episode_ids'], data['mode_labels']
    N = len(ep)
    idx = np.arange(N - n)
    ok = (ep[idx] == ep[idx + n]) & np.all(np.stack([lab[idx + j] == lab[idx] for j in range(n)]), 0)
    # Windows that reach the goal before n steps are kept with the terminal state repeated and the bonus included.
    idx = idx[ok]
    disc = gamma ** np.arange(n)
    R = np.stack([data['rewards'][idx + j] for j in range(n)], 1) @ disc
    A = np.concatenate([data['actions'][idx + j] for j in range(n)], 1)
    return dict(s=data['observations'][idx], k=lab[idx], a=A, s2=data['next_observations'][idx + n - 1], R=R.astype(np.float32))


class ChunkNet(nn.Module):
    def __init__(self, n_in, n_out, hidden=256):
        super().__init__()
        self.net = mlp(n_in, n_out, hidden)
        self.register_buffer('in_mean', torch.zeros(n_in)); self.register_buffer('in_std', torch.ones(n_in))
        self.register_buffer('out_mean', torch.zeros(n_out)); self.register_buffer('out_std', torch.ones(n_out))

    def forward(self, x):
        return self.net((x - self.in_mean) / self.in_std) * self.out_std + self.out_mean


def fit(X, Y, device, steps, seed, holdout=.1):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    perm = rng.permutation(len(X)); nv = int(len(X) * holdout)
    val, tr = perm[:nv], perm[nv:]
    net = ChunkNet(X.shape[1], Y.shape[1]).to(device)
    net.in_mean.copy_(torch.as_tensor(X[tr].mean(0))); net.in_std.copy_(torch.as_tensor(X[tr].std(0) + 1e-6))
    net.out_mean.copy_(torch.as_tensor(Y[tr].mean(0))); net.out_std.copy_(torch.as_tensor(Y[tr].std(0) + 1e-6))
    Xt, Yt = torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    tr_t = torch.as_tensor(tr, device=device)
    for step in range(steps):
        b = tr_t[torch.randint(len(tr_t), (512,), device=device)]
        loss = ((net(Xt[b]) - Yt[b]) ** 2 / net.out_std ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        err = ((net(Xt[val]) - Yt[val]) ** 2).mean(0).sqrt().cpu().numpy()
    return net.eval(), err


def rollout_gaps(sim, env, s0, noise, rng, n, gamma, repeats=8):
    """Mode gaps (up - down) of the n-step return AND of the n-step forward progress x_{t+n} - x_t.

    With a constant -1 step reward, the n-step return only differs between modes when the goal is reached
    inside the window, so the return gap is ~0 almost everywhere for small n; the mode-relevant quantity
    (time lost in mud) shows up as forward progress. Progress is what a value function would convert into
    time-to-goal, so it is the fair ranking target at any n."""
    rep = np.repeat(s0, repeats, 0)
    q, prog = [], []
    for pid in (0, 1):
        pol = policy_from_choice(env, make_choice(pid, len(rep), env.k, rng), noise)
        st, ret, alive, disc = rep.copy(), np.zeros(len(rep)), np.ones(len(rep), bool), 1.
        for t in range(n):
            nxt, r, done, _ = sim.step(st, pol(st, t, rng), rng)
            ret += disc * np.where(alive, r, 0.); alive &= ~done; st = np.where(alive[:, None], nxt, st); disc *= gamma
        q.append(ret.reshape(len(s0), repeats).mean(1))
        prog.append((st[:, 0] - rep[:, 0]).reshape(len(s0), repeats).mean(1))
    return q[0] - q[1], prog[0] - prog[1]


def fidelity(t, m):
    nz = np.abs(t) > .5
    top = np.abs(t) > np.quantile(np.abs(t), .75)
    agree = lambda mask: float((np.sign(t[mask]) == np.sign(m[mask])).mean()) if mask.any() else float('nan')
    return dict(sign_agreement=agree(nz), sign_agreement_top_quartile=agree(top), gap_correlation=float(np.corrcoef(t, m)[0, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', default=None, help='one-step ensemble for the autoregressive comparison')
    parser.add_argument('--chunk', nargs='+', type=int, default=[5, 20])
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--states', type=int, default=512)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    data, meta = load_dataset(args.data)
    env = env_from_meta(meta)
    device = torch.device(args.device)
    gamma, noise = .99, meta['noise']
    rng = np.random.default_rng(args.seed)
    auto = None
    if args.model:
        net, _ = load_ensemble(args.model, device)
        auto = LearnedDynamics(env, net, device)
    report = {}
    X = data['observations']
    pool = np.flatnonzero(env.in_fork(X[:, 0]))
    s0 = X[rng.choice(pool, min(args.states, len(pool)), replace=False)].astype(np.float32)
    scale = np.array([env.length, 1., 1., env.vy_max], np.float32)
    for n in args.chunk:
        w = windows(data, n, gamma)
        onehot = np.eye(2, dtype=np.float32)[w['k']]
        Y = np.concatenate([w['s2'][:, :4] - w['s'][:, :4], w['R'][:, None]], 1).astype(np.float32)
        mode_net, mode_err = fit(np.concatenate([w['s'], onehot], 1).astype(np.float32), Y, device, args.steps, args.seed)
        act_net, act_err = fit(np.concatenate([w['s'], w['a']], 1).astype(np.float32), Y, device, args.steps, args.seed)
        t_ret, t_prog = rollout_gaps(env, env, s0, noise, rng, n, gamma)
        with torch.no_grad():
            st = torch.as_tensor(s0, device=device)
            out = [mode_net(torch.cat([st, torch.as_tensor(np.tile(np.eye(2, dtype=np.float32)[k], (len(s0), 1)), device=device)], 1)).cpu().numpy() for k in (0, 1)]
        row = dict(windows=int(len(w['s'])),
                   mode_chunk_val_rmse_state=float((mode_err[:4] / scale).mean()), mode_chunk_val_rmse_return=float(mode_err[4]),
                   action_chunk_val_rmse_state=float((act_err[:4] / scale).mean()), action_chunk_val_rmse_return=float(act_err[4]),
                   true_return_gap_sd=float(t_ret.std()), true_progress_gap_sd=float(t_prog.std()),
                   mode_chunk_return_fidelity=fidelity(t_ret, out[0][:, 4] - out[1][:, 4]),
                   mode_chunk_progress_fidelity=fidelity(t_prog / max(t_prog.std(), 1e-6) * 2, (out[0][:, 0] - out[1][:, 0]) / max(t_prog.std(), 1e-6) * 2))
        if auto is not None:
            a_ret, a_prog = rollout_gaps(auto, env, s0, noise, rng, n, gamma)
            row['autoregressive_return_fidelity'] = fidelity(t_ret, a_ret)
            row['autoregressive_progress_fidelity'] = fidelity(t_prog / max(t_prog.std(), 1e-6) * 2, a_prog / max(t_prog.std(), 1e-6) * 2)
        report[str(n)] = row
        print(f"n={n}: {row['windows']} windows | n-step state RMSE (range units): mode-chunk {row['mode_chunk_val_rmse_state']:.4f}, "
              f"action-chunk {row['action_chunk_val_rmse_state']:.4f} | true gap sd: return {row['true_return_gap_sd']:.2f}, progress {row['true_progress_gap_sd']:.3f}")
        for what in ('return', 'progress'):
            f = row[f'mode_chunk_{what}_fidelity']
            line = f"      {what:>8} gap fidelity   mode-chunk: sign {f['sign_agreement']:.2f} (top quartile {f['sign_agreement_top_quartile']:.2f}), corr {f['gap_correlation']:.2f}"
            if auto is not None:
                g = row[f'autoregressive_{what}_fidelity']
                line += f"   | autoregressive 1-step: sign {g['sign_agreement']:.2f} (top {g['sign_agreement_top_quartile']:.2f}), corr {g['gap_correlation']:.2f}"
            print(line)
    if args.output:
        open(args.output, 'w').write(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
