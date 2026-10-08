"""Synthetic-data generators for the phase-1 arms (true dynamics, true mode labels).

All arms start from randomly drawn real data states and roll `h` steps in the true environment;
they differ only in what drives the actions:

  C  mixture     at every step draw a mode from the local data mode frequencies, act with that style
  D  committed   draw the mode once at the start (local frequencies), keep it for the whole rollout
  E  selected    mode = argmax_k oracle Q^{P_k}(s0) (MC), keep it for the whole rollout
  B  on-policy   the learner's current actor (+ small Gaussian noise); the perfect-model MOPO ceiling

Every generated transition carries the mode that produced it (-1 for B) so that the hyper-Q of
M1-o (hyper.py) can also train on real + synthetic data.
"""
from __future__ import annotations

import numpy as np

from .behaviors import controller_action, make_choice, policy_from_choice
from .fork_env import HEIGHT

GRID = (0.05, 0.05)


class ModeFrequencyTable:
    """Local P(mode = lower passage) on a position grid, estimated from the dataset labels."""
    def __init__(self, env, data, prior=1.):
        nx, ny = int(np.ceil(env.length / GRID[0])), int(np.ceil(HEIGHT / GRID[1]))
        self.shape = (nx, ny)
        cells = self.cell(data['observations'])
        flat = np.ravel_multi_index(cells, self.shape)
        ones = np.bincount(flat, weights=data['mode_labels'], minlength=nx * ny)
        total = np.bincount(flat, minlength=nx * ny)
        global_p = data['mode_labels'].mean()
        self.p_lower = ((ones + prior * global_p) / (total + prior)).reshape(self.shape)

    def cell(self, s):
        ix = np.clip((s[:, 0] / GRID[0]).astype(int), 0, self.shape[0] - 1)
        iy = np.clip((s[:, 1] / GRID[1]).astype(int), 0, self.shape[1] - 1)
        return ix, iy

    def sample(self, s, rng):
        p = self.p_lower[self.cell(s)]
        return (rng.uniform(size=len(s)) < p).astype(np.int64)


def oracle_mode_choice(env, s0, noise, rng, repeats=8, gamma=.99):
    """argmax_k of the MC estimate of Q^{P_k}(s0) (commit to style k from s0 onward)."""
    rep = np.repeat(s0, repeats, 0)
    q = []
    for pid in (0, 1):
        ret = env.rollout(rep, policy_from_choice(env, make_choice(pid, len(rep), env.k, rng), noise), rng, gamma=gamma)['ret']
        q.append(ret.reshape(len(s0), repeats).mean(1))
    return np.argmax(np.stack(q, 1), 1)


def _collect(env, s0, act_fn, h, rng):
    """Roll `h` steps with act_fn(states, t, rng) -> (actions, modes); returns flat transition dict."""
    s = s0.copy()
    alive = np.ones(len(s), bool)
    out = {k: [] for k in ('s', 'a', 'r', 's2', 'done', 'mode', 'collided')}
    for t in range(h):
        a, mode = act_fn(s, t, rng)
        nxt, r, done, info = env.step(s, a, rng)
        for k, v in (('s', s), ('a', a), ('r', r), ('s2', nxt), ('done', done), ('mode', mode), ('collided', info['collided'])):
            out[k].append(v[alive])
        alive = alive & ~done
        s = np.where(alive[:, None], nxt, s)
        if not alive.any():
            break
    return {k: np.concatenate(v) for k, v in out.items()}


def style_actions(env, s, mode, noise, rng):
    choice = np.repeat(mode[:, None], env.k, 1)
    return controller_action(env, s, choice, noise, rng)


def generate(arm, env, data, n_starts, h, rng, *, noise=.3, table=None, actor_policy=None):
    """Synthetic transitions for one arm. States keep their full batch length inside _collect, so a
    per-rollout mode array can be indexed directly at every step."""
    idx = rng.choice(len(data['observations']), n_starts, replace=False)
    s0 = data['observations'][idx].astype(np.float32)
    if arm == 'C':
        def act(s, t, g):
            m = table.sample(s, g)
            return style_actions(env, s, m, noise, g), m
    elif arm in ('D', 'E'):
        mode = table.sample(s0, rng) if arm == 'D' else oracle_mode_choice(env, s0, noise, rng)
        act = lambda s, t, g: (style_actions(env, s, mode, noise, g), mode)
    elif arm == 'B':
        act = lambda s, t, g: (actor_policy(s, t, g), np.full(len(s), -1, np.int64))
    else:
        raise ValueError(arm)
    return _collect(env, s0, act, h, rng)


def diagnostics(env, batch, data_positions):
    """Collision rate, mode-switch-at-fork rate and OOD distance of a synthetic batch."""
    s, s2 = batch['s'], batch['s2']
    # Passage change across a wall boundary in the synthetic data = a stitch the styles never make.
    entered = ~env.in_fork(s[:, 0]) & env.in_fork(s2[:, 0])
    out = dict(transitions=int(len(s)), collision_rate=float(batch['collided'].mean()),
               mean_reward=float(batch['r'].mean()), goal_rate=float(batch['done'].mean()))
    if batch['mode'].min() >= 0:
        # Mode disagreeing with the passage side just used, measured at fork entries.
        switch = batch['mode'][entered] != env.passage(s2[entered, 1])
        out['fork_entry_switch_rate'] = float(switch.mean()) if entered.any() else float('nan')
    sub = s2[np.random.default_rng(0).choice(len(s2), min(2000, len(s2)), replace=False), :2]
    d = np.sqrt(((sub[:, None, :] - data_positions[None]) ** 2).sum(-1)).min(1)
    out['ood_distance_p90'] = float(np.quantile(d, .9))
    return out
