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

from .model import LearnedDynamics, save_ensemble, train_ensemble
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
    info.update(open_loop_error(model, env, data, np.random.default_rng(args.seed)))
    save_ensemble(net, info, args.output)
    Path(args.output).with_suffix('.json').write_text(json.dumps(info, indent=1))
    print('open-loop error (normalised state norm) at k=1/5/10/20:', {k: round(v, 3) for k, v in info['open_loop_error'].items()})
    print('naive (no-change) error            at k=1/5/10/20:', {k: round(v, 3) for k, v in info['naive_error'].items()})
    print(f'saved {args.output}')


if __name__ == '__main__':
    main()
