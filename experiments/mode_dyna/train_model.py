"""Train the phase-2 ensemble dynamics on the fork dataset and report its errors.

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.train_model \
        --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/fork_k3/model.pt --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .hyper import generate_hyper
from .model import LearnedDynamics, save_ensemble, train_ensemble
from .rollouts import ModeFrequencyTable, diagnostics, generate
from .run_phase1 import env_from_meta, load_dataset


def open_loop_error(model, env, data, rng, horizon=20, n=1000):
    """Teacher-forced replay of recorded action sequences in the model (mean prediction) vs the recorded states."""
    ep = data['episode_ids']
    starts = np.flatnonzero((np.arange(len(ep)) + horizon < len(ep)) & (ep == np.roll(ep, -horizon)))
    pick = rng.choice(starts, min(n, len(starts)), replace=False)
    s = data['observations'][pick].astype(np.float32)
    scale = data['observations'][:, :4].std(0) + 1e-6
    errs, naive = {}, {}
    mean_model = LearnedDynamics(env, model.net, model.device, sample=False)
    for t in range(1, horizon + 1):
        s, _, _, _ = mean_model.step(s, data['actions'][pick + t - 1])
        truth = data['next_observations'][pick + t - 1]
        if t in (1, 5, 10, 20):
            errs[t] = float(np.linalg.norm((s[:, :4] - truth[:, :4]) / scale, axis=1).mean())
            naive[t] = float(np.linalg.norm((data['observations'][pick][:, :4] - truth[:, :4]) / scale, axis=1).mean())
    return dict(open_loop_error={str(k): v for k, v in errs.items()}, naive_error={str(k): v for k, v in naive.items()})


def per_dim_error(model, data, rng, n=20000):
    """One-step RMSE of the ensemble mean relative to the target std, per output (dx, dy, dvx, dvy, r)."""
    idx = rng.choice(len(data['observations']), min(n, len(data['observations'])), replace=False)
    s, a, s2 = data['observations'][idx], data['actions'][idx], data['next_observations'][idx]
    with torch.no_grad():
        mu, _ = model.net.predict(torch.as_tensor(s, device=model.device), torch.as_tensor(a, device=model.device))
    pred = mu.mean(0).cpu().numpy()
    r = data['rewards'][idx] - model.env.r_goal * data['terminals'][idx]
    true = np.concatenate([s2[:, :4] - s[:, :4], r[:, None]], 1)
    rel = np.sqrt(((pred - true) ** 2).mean(0)) / np.maximum(true.std(0), 1e-6)
    return dict(zip(('dx', 'dy', 'dvx', 'dvy', 'r'), [float(x) for x in rel]))


class _RandomModes:
    modes = 2

    def greedy(self, s):
        return np.zeros(len(s), np.int64)


def rollout_error_by_arm(model, env, data, rng, horizons=(5, 20), n_starts=2000):
    """Closed-loop model error of the synthetic rollouts each arm would generate (no learner involved):
    the arm's action sequence is replayed in the true env from the same starts. This is the
    accuracy side of H1, independent of any policy learning."""
    table = ModeFrequencyTable(env, data)
    pos = data['observations'][rng.choice(len(data['observations']), 20000, replace=False), :2]
    rows = []
    for h in horizons:
        batches = {arm: generate(arm, env, data, n_starts, h, rng, table=table, sim=model) for arm in ('C', 'D', 'E')}
        batches['M1r-b1'] = generate_hyper(env, data, _RandomModes(), n_starts, h, rng, beta=1., switch_rule='any',
                                           epsilon=0., random_modes=True, sim=model)
        batches['random-actions'] = generate('B', env, data, n_starts, h, rng, sim=model,
                                             actor_policy=lambda s, t, g: g.uniform(-1, 1, (len(s), 2)).astype(np.float32))
        for arm, b in batches.items():
            d = diagnostics(env, b, pos, replay=True)
            rows.append(dict(arm=arm, horizon=h, **{k: d[k] for k in ('replay_state_error', 'replay_true_collision_rate',
                                                                     'replay_reward_gap_mean', 'ood_distance_p90', 'mean_unc')},
                             fork_entry_switch_rate=d.get('fork_entry_switch_rate')))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--members', type=int, default=5)
    parser.add_argument('--hidden', type=int, default=200)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    data, meta = load_dataset(args.data)
    env = env_from_meta(meta)
    device = torch.device(args.device)
    net, info = train_ensemble(data, env, device, members=args.members, hidden=args.hidden, steps=args.steps, seed=args.seed)
    model = LearnedDynamics(env, net, device)
    rng = np.random.default_rng(args.seed)
    info.update(open_loop_error(model, env, data, rng))
    info['per_dim_relative_rmse'] = per_dim_error(model, data, rng)
    info['rollout_error_by_arm'] = rollout_error_by_arm(model, env, data, rng)
    save_ensemble(net, info, args.output)
    Path(args.output).with_suffix('.json').write_text(json.dumps(info, indent=1))
    print('teacher-forced open-loop error (state-std units) at k=1/5/10/20:', {k: round(v, 3) for k, v in info['open_loop_error'].items()})
    print('naive (no-change) error                          at k=1/5/10/20:', {k: round(v, 3) for k, v in info['naive_error'].items()})
    print('one-step RMSE / target std per output:', {k: round(v, 3) for k, v in info['per_dim_relative_rmse'].items()},
          '(r is meaningless when the data has no collisions: the step reward is constant)')
    print(f"\nclosed-loop model error of each arm's own rollouts (state-range units; replayed in the true env):")
    print(f"  {'arm':<15}{'h':>3} {'err@1':>6} {'err@5':>6} {'err@20':>7} {'trueColl':>9} {'rGap':>6} {'ood':>6} {'unc':>6} {'switch':>7}")
    for r in info['rollout_error_by_arm']:
        e = r['replay_state_error']
        sw = r['fork_entry_switch_rate']
        print(f"  {r['arm']:<15}{r['horizon']:>3} {e.get('1', float('nan')):6.3f} {e.get('5', float('nan')):6.3f} {e.get('20', float('nan')):7.3f} "
              f"{r['replay_true_collision_rate']:9.4f} {r['replay_reward_gap_mean']:6.3f} {r['ood_distance_p90']:6.3f} {r['mean_unc']:6.3f} "
              f"{(f'{sw:7.3f}' if sw is not None and sw == sw else f'{chr(45):>7}')}")
    print(f'saved {args.output}')


if __name__ == '__main__':
    main()
