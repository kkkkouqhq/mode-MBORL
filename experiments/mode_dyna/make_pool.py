"""Step 1a of the data-value study: build ONE fixed, annotated synthetic pool from the recipe that worked.

Recipe (phase-2 fourth batch, h=5, IQL 82.5 -> ~95): a hyper-Q trained on REAL transitions only with sarsa
bootstrap selects the mode; the learned one-step ensemble executes it for `--horizon` steps from real data
states; a support penalty is applied. Here the selector is trained once (no refresh) so that every downstream
run sees exactly the same transitions.

Every synthetic transition is annotated so that later ablations can delete subsets:
  rid, t              rollout id and step within the rollout
  start_decision      start state is a data decision state (local minority-mode weight >= tau)
  cross_mode          the mode executed differs from the locally dominant mode at the start state
  sup                 data-support occupancy of the next state (what the penalty uses)
  shadow_idx          index of the nearest REAL transition (state space) -- a real-data "shadow pool" with
                      the same state distribution, for the resampling control
Also stores the predicted-vs-replayed error of each rollout (true env), for the target-error analysis.

Usage:
    python -m experiments.mode_dyna.make_pool --data .../data.npz --model .../model.pt --output .../pool_h5.npz --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .hyper import HyperQ, generate_hyper
from .learners import Buffer, Normalizer, real_transitions
from .model import LearnedDynamics, load_ensemble
from .rollouts import ModeFrequencyTable, SupportTable
from .run_phase1 import env_from_meta, load_dataset


def train_real_selector(data, env, device, table, steps, batch, bootstrap, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    buffer = Buffer(real_transitions(data), device, synthetic_capacity=0)
    hyper = HyperQ(Normalizer(data['observations'].mean(0), data['observations'].std(0)).to(device),
                   data['observations'].shape[1], 2, device, bootstrap=bootstrap, table=table)
    for step in range(1, steps + 1):
        info = hyper.update(buffer.sample(batch, 0., g))
        if step % 10000 == 0:
            print(f'  selector step {step}: {info}', flush=True)
    return hyper


def replay_errors(env, batch):
    """Per-transition |model s' - true s'| (range units) by replaying each rollout's actions in the true env."""
    seq, s0 = batch['seq'], batch['s0']
    T, n = seq['a'].shape[:2]
    st, alive = s0.copy(), np.ones(n, bool)
    scale = np.array([env.length, 1., 1., env.vy_max], np.float32)
    err = np.full((T, n), np.nan, np.float32)
    true_r = np.full((T, n), np.nan, np.float32)
    for t in range(T):
        nxt, r, done, _ = env.step(st, seq['a'][t], None)
        m = seq['alive'][t] & alive
        err[t, m] = np.linalg.norm((nxt[m, :4] - seq['s2'][t][m, :4]) / scale, axis=1)
        true_r[t, m] = r[m] - env.r_goal * done[m]
        alive &= ~done
        st = np.where(alive[:, None], nxt, st)
    m = seq['alive']
    return err[m], true_r[m]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--size-ratio', type=float, default=1., help='pool size as a multiple of the real data')
    parser.add_argument('--switch-rule', default='fork', choices=('any', 'fork'))
    parser.add_argument('--epsilon', type=float, default=.1)
    parser.add_argument('--bootstrap', default='sarsa', choices=('sarsa', 'masked', 'max'))
    parser.add_argument('--selector-steps', type=int, default=100000)
    parser.add_argument('--penalty', default='support', choices=('none', 'support', 'step'))
    parser.add_argument('--penalty-coef', type=float, default=1.)
    parser.add_argument('--tau', type=float, default=.05, help='decision-state threshold for the start_decision flag')
    parser.add_argument('--random-modes', action='store_true', help='ignore the selector: draw the mode uniformly (branch-coverage pool)')
    args = parser.parse_args()
    data, meta = load_dataset(args.data)
    env = env_from_meta(meta)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    net, _ = load_ensemble(args.model, device)
    sim = LearnedDynamics(env, net, device)
    table, support = ModeFrequencyTable(env, data), SupportTable(env, data)
    hyper = train_real_selector(data, env, device, table, args.selector_steps, 256, args.bootstrap, args.seed)
    n_starts = int(args.size_ratio * len(data['observations']) / args.horizon)
    # Generate in chunks so the replay arrays stay small.
    chunks, errs, true_rs = [], [], []
    per = 20000
    for i in range(0, n_starts, per):
        b = generate_hyper(env, data, hyper, min(per, n_starts - i), args.horizon, rng, beta=1., switch_rule=args.switch_rule,
                           epsilon=args.epsilon, noise=meta['noise'], sim=sim, penalty=args.penalty, lam=args.penalty_coef,
                           support=support, table=table, random_modes=args.random_modes)
        e, tr = replay_errors(env, b)
        errs.append(e); true_rs.append(tr)
        b['rid'] = b['rid'] + i
        chunks.append({k: b[k] for k in ('s', 'a', 'r', 's2', 'done', 'mode', 'unc', 'sup', 'rid')} | {'s0': b['s0']})
    pool = {k: np.concatenate([c[k] for c in chunks]) for k in ('s', 'a', 'r', 's2', 'done', 'mode', 'unc', 'sup', 'rid')}
    s0_all = np.concatenate([c['s0'] for c in chunks])
    pool['replay_err'] = np.concatenate(errs)
    pool['true_r'] = np.concatenate(true_rs)
    # Step index within rollout.
    _, first = np.unique(pool['rid'], return_index=True)
    t = np.zeros(len(pool['s']), np.int64)
    for a, b_ in zip(first, list(first[1:]) + [len(t)]):
        t[a:b_] = np.arange(b_ - a)
    pool['t'] = t
    # Annotations from the start state of each rollout.
    p_lower = table.p_lower[table.cell(s0_all)]
    minority = np.minimum(p_lower, 1 - p_lower)
    dominant = (p_lower > .5).astype(np.int64)
    start_decision = minority >= args.tau
    pool['start_decision'] = start_decision[pool['rid']]
    pool['cross_mode'] = pool['mode'] != dominant[pool['rid']]
    pool['start_minority'] = minority[pool['rid']].astype(np.float32)
    # Shadow pool: nearest real transition in (normalised) state space, per synthetic transition.
    X = data['observations'][:, :4]
    scale = X.std(0) + 1e-6
    Xn = torch.as_tensor(X / scale, device=device)
    S = torch.as_tensor(pool['s'][:, :4] / scale, device=device)
    bits = torch.as_tensor(data['observations'][:, 4:], device=device)
    sb = torch.as_tensor(pool['s'][:, 4:], device=device)
    idx = np.zeros(len(S), np.int64)
    for i in range(0, len(S), 2048):
        d = torch.cdist(S[i:i + 2048], Xn)
        d = d + 10. * (sb[i:i + 2048, None, :] != bits[None]).any(-1)          # same mud layout only
        idx[i:i + 2048] = d.argmin(1).cpu().numpy()
    pool['shadow_idx'] = idx
    summary = dict(transitions=int(len(pool['s'])), rollouts=int(n_starts), horizon=args.horizon, switch_rule=args.switch_rule,
                   bootstrap=args.bootstrap, penalty=args.penalty, penalty_coef=args.penalty_coef, tau=args.tau, random_modes=args.random_modes, seed=args.seed,
                   start_decision_fraction=float(pool['start_decision'].mean()), cross_mode_fraction=float(pool['cross_mode'].mean()),
                   mean_support=float(pool['sup'].mean()), mean_replay_err=float(np.nanmean(pool['replay_err'])),
                   goal_rate=float(pool['done'].mean()))
    print(json.dumps(summary, indent=1))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **pool, metadata=np.asarray(json.dumps(summary)))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
