"""Generate the heterogeneous fork-corridor dataset and check the four phase-1 criteria.

Dataset: trajectories from P_up / P_down / P_rand (default mix 0.5 / 0.4 / 0.1), uniform starts,
random mud layout per episode. Every transition carries the trajectory's policy id and the
behaviourally relevant mode label (passage the trajectory takes at the next wall).

Criteria (phase1-design.md section 4), each reported with its statistic and pass/fail:
  (a) >= 2 clusters at the same state   mode weights at decision instants + action separation
  (b) clusters persist along trajectories   label persistence (1 by construction; MDN version in phase 3)
  (c) averaging is harmful                   episodes under the mean of the two controllers
  (d) best cluster depends on the state      oracle Q^{P_up} vs Q^{P_down} at bimodal states

Usage:
    python -m experiments.mode_dyna.make_dataset --output $MBORL_DATA_ROOT/mode-dyna/fork_k3 [--trajectories 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .behaviors import controller_action, make_choice, mode_label, policy_from_choice
from .fork_env import ForkEnv

GAMMA = 0.99


def generate(env, n_traj, mix, noise, rng):
    policy_ids = rng.choice(3, n_traj, p=mix)
    choice = np.zeros((n_traj, env.k), np.int64)
    for pid in range(3):
        m = policy_ids == pid
        choice[m] = make_choice(pid, int(m.sum()), env.k, rng)
    s0 = env.reset(n_traj, rng)
    out = env.rollout(s0, policy_from_choice(env, choice, noise), rng, record=True)
    tr = out['traj']
    T = tr['s'].shape[0]
    alive = tr['alive']                                   # (T, n): step was executed
    t_idx, n_idx = np.nonzero(alive)
    order = np.lexsort((t_idx, n_idx))                   # episode-major, time-minor
    t_idx, n_idx = t_idx[order], n_idx[order]
    s, a, r, s2, done = (tr[k][t_idx, n_idx] for k in ('s', 'a', 'r', 's2', 'done'))
    timeout = (t_idx == env.t_max - 1) & ~done
    labels = mode_label(env, s, choice[n_idx])
    data = dict(observations=s, actions=a, rewards=r, next_observations=s2, terminals=done, timeouts=timeout,
                episode_ids=n_idx, policy_ids=policy_ids[n_idx], mode_labels=labels, steps=t_idx,
                choices=choice, episode_policy_ids=policy_ids, episode_returns=out['ret'])
    return data


def decision_point_mixing(env, data, rng, k=64, chunk=256):
    """Criterion (a) at the DECISION INSTANTS: episode starts and fork entries.

    In a navigation task the modes are routes, so a few steps after a decision the two behaviours
    are in different places (and, with inertia, have different velocities). Multimodality "at the
    same state" therefore lives exactly at the instants where the route is chosen: the start state
    (styles split ~50/40) and the first state after leaving a wall (stay vs the rare switch of
    P_rand). Both weights are reported, plus the action separation between the two modes among
    neighbouring start states.
    """
    X, labels, actions = data['observations'], data['mode_labels'], data['actions']
    start = data['steps'] == 0
    w_start = labels[start].mean()
    # Fork entry: previous transition was inside a wall span, this one is in the open.
    prev_in_wall = np.concatenate([[False], env.in_wall_x(X[:-1, 0])])
    same_ep = np.concatenate([[False], data['episode_ids'][1:] == data['episode_ids'][:-1]])
    entry = same_ep & prev_in_wall & env.in_fork(X[:, 0])
    switched = labels[entry] != env.passage(X[entry, 1])
    # Action separation at start states, position-only neighbourhoods among start states.
    S = np.flatnonzero(start)
    P = X[S, :2] / (X[S, :2].std(0) + 1e-6)
    q = rng.choice(len(S), min(512, len(S)), replace=False)
    sep = []
    for sl in range(0, len(q), chunk):
        d = ((P[q[sl:sl + chunk]][:, None, :] - P[None]) ** 2).sum(-1)
        nn = S[np.argpartition(d, k, axis=1)[:, :k]]
        for row in range(len(nn)):
            l, acts = labels[nn[row]], actions[nn[row]]
            if 0 < l.sum() < len(l):
                m0, m1 = acts[l == 0].mean(0), acts[l == 1].mean(0)
                pooled = np.sqrt(.5 * (acts[l == 0].var(0).sum() + acts[l == 1].var(0).sum()))
                sep.append(np.linalg.norm(m0 - m1) / max(pooled, 1e-3))
    decision_idx = np.concatenate([S, np.flatnonzero(entry)])
    return dict(start_states=int(start.sum()), start_minority_weight=float(min(w_start, 1 - w_start)),
                fork_entries=int(entry.sum()), fork_entry_switch_rate=float(switched.mean()) if entry.any() else 0.,
                action_separation_median=float(np.median(sep)) if sep else 0.,
                query_indices=rng.choice(decision_idx, min(2000, len(decision_idx)), replace=False))


def label_persistence(data):
    same_ep = data['episode_ids'][1:] == data['episode_ids'][:-1]
    same_lab = data['mode_labels'][1:] == data['mode_labels'][:-1]
    return float((same_lab | ~same_ep).sum() / len(same_lab)) if len(same_lab) else 1.


def mean_policy_check(env, rng, n=2000):
    """Criterion (c): run the average of the two style controllers from the start distribution."""
    s0 = env.reset(n, rng)
    up, dn = np.zeros((n, env.k), np.int64), np.ones((n, env.k), np.int64)
    mean_pol = lambda s, t, g: np.clip(.5 * (controller_action(env, s, up, 0., g) + controller_action(env, s, dn, 0., g)), -1, 1)
    out = env.rollout(s0, mean_pol, rng)
    styles = [env.rollout(s0, policy_from_choice(env, c, 0.), rng)['ret'].mean() for c in (up, dn)]
    return dict(mean_policy_return=float(out['ret'].mean()), mean_policy_reach=float(1 - out['alive'].mean()),
                mean_policy_collisions_per_episode=float(out['collisions'].mean()),
                mean_policy_episodes_with_collision=float((out['collisions'] > 0).mean()),
                style_returns=[float(x) for x in styles])


def oracle_mode_values(env, states, noise, rng, repeats=32, gamma=GAMMA):
    """Q^{P_up}(s) and Q^{P_down}(s): discounted return of committing to a style from s (MC)."""
    n = len(states)
    rep = np.repeat(states, repeats, 0)
    q = []
    for pid in (0, 1):
        choice = make_choice(pid, len(rep), env.k, rng)
        ret = env.rollout(rep, policy_from_choice(env, choice, noise), rng, gamma=gamma)['ret']
        q.append(ret.reshape(n, repeats).mean(1))
    return np.stack(q, 1)


def reference_returns(env, rng, n=4000, noise=0.3):
    s0 = env.reset(n, rng)
    rets = []
    for c in range(2 ** env.k):
        ch = np.tile([(c >> j) & 1 for j in range(env.k)], (n, 1))
        rets.append(env.rollout(s0, policy_from_choice(env, ch, 0.), rng)['ret'])
    rets = np.stack(rets, 1)
    rand_pol = lambda s, t, g: g.uniform(-1, 1, (len(s), 2)).astype(np.float32)
    rand = env.rollout(s0, rand_pol, rng)['ret'].mean()
    return dict(optimal_route=float(rets.max(1).mean()), best_fixed_style=float(max(rets[:, 0].mean(), rets[:, -1].mean())),
                random_policy=float(rand), per_combo=[float(x) for x in rets.mean(0)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True)
    parser.add_argument('--trajectories', type=int, default=2000)
    parser.add_argument('--mix', nargs=3, type=float, default=[.5, .4, .1], help='P_up P_down P_rand')
    parser.add_argument('--noise', type=float, default=.3)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--mud', type=float, default=.5)
    parser.add_argument('--vy-max', type=float, default=.6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--force', action='store_true', help='write the dataset even if a criterion fails')
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    env = ForkEnv(k=args.k, mud=args.mud, vy_max=args.vy_max)
    mix = np.asarray(args.mix) / sum(args.mix)
    data = generate(env, args.trajectories, mix, args.noise, rng)
    print(f'{len(data["observations"])} transitions from {args.trajectories} episodes; '
          f'returns by policy: ' + ', '.join(f'{n} {data["episode_returns"][data["episode_policy_ids"] == i].mean():.1f}'
                                             for i, n in enumerate(('up', 'down', 'rand'))), flush=True)
    ref = reference_returns(env, rng)
    ref['data_mean'] = float(data['episode_returns'].mean())
    a = decision_point_mixing(env, data, rng)
    b = label_persistence(data)
    c = mean_policy_check(env, rng)
    bimodal_states = data['observations'][a.pop('query_indices')]
    q = oracle_mode_values(env, bimodal_states, args.noise, rng)
    gap = q[:, 0] - q[:, 1]
    scale = ref['optimal_route'] - ref['data_mean']
    d = dict(up_best_fraction=float((gap > 0).mean()), down_best_fraction=float((gap < 0).mean()),
             median_abs_gap=float(np.median(np.abs(gap))), gap_over_scale=float(np.median(np.abs(gap)) / max(scale, 1e-6)),
             bimodal_states=int(len(bimodal_states)))
    checks = {
        '(a) minority mode weight at episode starts >= 0.2': a['start_minority_weight'] >= .2,
        '(a) switch rate at fork entries >= 0.03': a['fork_entry_switch_rate'] >= .03,
        '(a) median action separation at start states >= 2': a['action_separation_median'] >= 2,
        '(b) true-label persistence == 1 within segments (reported)': True,
        '(c) mean policy worse than both styles': c['mean_policy_return'] < min(c['style_returns']),
        '(c) mean policy collides (>= 5 per episode)': c['mean_policy_collisions_per_episode'] >= 5,
        '(d) each mode best on >= 25% of bimodal states': min(d['up_best_fraction'], d['down_best_fraction']) >= .25,
        '(d) median |Q_up - Q_down| >= 0.1 * (optimal - data mean)': d['gap_over_scale'] >= .1,
    }
    report = dict(env=dict(k=args.k, mud=args.mud, vy_max=args.vy_max, c_wall=env.c_wall, r_goal=env.r_goal, t_max=env.t_max),
                  mix=mix.tolist(), noise=args.noise, trajectories=args.trajectories, transitions=int(len(data['observations'])),
                  reference_returns=ref, criterion_a=a, criterion_b=dict(label_persistence=b), criterion_c=c, criterion_d=d,
                  checks=checks, passed=all(checks.values()))
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2))
    for name, ok in checks.items():
        print(f'  [{"PASS" if ok else "FAIL"}] {name}')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'criteria.json').write_text(json.dumps(report, indent=2))
    if not report['passed'] and not args.force:
        raise SystemExit('criteria failed; adjust the environment or pass --force')
    np.savez_compressed(out / 'data.npz', **data, metadata=np.asarray(json.dumps(report)))
    print(f'wrote {out / "data.npz"}')


if __name__ == '__main__':
    main()
