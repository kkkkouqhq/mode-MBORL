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


class SupportTable:
    """Data occupancy on the position grid: support(s) in [0, 1] = min(1, count(cell) / c_ref).

    A support-based penalty contrasts with ensemble disagreement: the model can be confidently wrong
    where the data has nothing at all (e.g. inside a wall), and disagreement does not flag that.
    """
    def __init__(self, env, data, c_ref=10):
        self.table = ModeFrequencyTable(env, data)
        cells = self.table.cell(data['observations'])
        counts = np.bincount(np.ravel_multi_index(cells, self.table.shape), minlength=int(np.prod(self.table.shape)))
        self.support = np.minimum(1., counts / c_ref).reshape(self.table.shape)

    def __call__(self, s):
        return self.support[self.table.cell(s)].astype(np.float32)


def oracle_mode_choice(env, s0, noise, rng, repeats=8, gamma=.99):
    """argmax_k of the MC estimate of Q^{P_k}(s0) (commit to style k from s0 onward)."""
    rep = np.repeat(s0, repeats, 0)
    q = []
    for pid in (0, 1):
        ret = env.rollout(rep, policy_from_choice(env, make_choice(pid, len(rep), env.k, rng), noise), rng, gamma=gamma)['ret']
        q.append(ret.reshape(len(s0), repeats).mean(1))
    return np.argmax(np.stack(q, 1), 1)


def _collect(env, s0, act_fn, h, rng, sim=None, penalty='none', lam=0., support=None):
    """Roll `h` steps with act_fn(states, t, rng) -> (actions, modes) in `sim` (default: the true env).

    Returns a flat transition dict plus the per-step sequences (`seq`, shape (T, n, ...)) for replay
    diagnostics. With a learned model, `penalty` subtracts lam * disagreement per step ('step') or the
    rollout-mean disagreement from every step of that rollout ('rollout'), or lam * (1 - data support of
    the next state) per step ('support', needs a SupportTable).
    """
    sim = env if sim is None else sim
    s = s0.copy()
    n = len(s)
    alive = np.ones(n, bool)
    seq = {k: [] for k in ('s', 'a', 'r', 's2', 'done', 'mode', 'collided', 'unc', 'sup', 'alive')}
    for t in range(h):
        a, mode = act_fn(s, t, rng)
        nxt, r, done, info = sim.step(s, a, rng)
        unc = info.get('unc', np.zeros(n, np.float32))
        sup = support(nxt) if support is not None else np.ones(n, np.float32)
        for k, v in (('s', s), ('a', a), ('r', r), ('s2', nxt), ('done', done), ('mode', mode),
                     ('collided', info['collided']), ('unc', unc), ('sup', sup), ('alive', alive)):
            seq[k].append(np.asarray(v).copy())
        alive = alive & ~done
        s = np.where(alive[:, None], nxt, s)
        if not alive.any():
            break
    seq = {k: np.stack(v) for k, v in seq.items()}
    if penalty == 'step':
        seq['r'] = seq['r'] - lam * seq['unc']
    elif penalty == 'rollout':
        w = seq['alive'].astype(np.float32)
        mean_unc = (seq['unc'] * w).sum(0) / np.maximum(w.sum(0), 1)
        seq['r'] = seq['r'] - lam * mean_unc[None]
    elif penalty == 'support':
        if support is None:
            raise ValueError("penalty='support' needs a SupportTable")
        seq['r'] = seq['r'] - lam * (1. - seq['sup'])
    elif penalty != 'none':
        raise ValueError(penalty)
    m = seq['alive']
    out = {k: seq[k][m] for k in ('s', 'a', 'r', 's2', 'done', 'mode', 'collided', 'unc', 'sup')}
    out['rid'] = np.broadcast_to(np.arange(n)[None], m.shape)[m]
    out['seq'] = seq
    out['s0'] = s0.copy()
    return out


def style_actions(env, s, mode, noise, rng):
    choice = np.repeat(mode[:, None], env.k, 1)
    return controller_action(env, s, choice, noise, rng)


def generate(arm, env, data, n_starts, h, rng, *, noise=.3, table=None, actor_policy=None, sim=None, penalty='none', lam=0., support=None):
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
    return _collect(env, s0, act, h, rng, sim=sim, penalty=penalty, lam=lam, support=support)


def diagnostics(env, batch, data_positions, replay=False):
    """Collision rate, mode-switch-at-fork rate, OOD distance and (with replay=True) the open-loop
    error of the synthetic rollouts: the same action sequences replayed in the true env from the
    same starts, compared step by step with the model's states, rewards and collisions."""
    s, s2 = batch['s'], batch['s2']
    entered = ~env.in_fork(s[:, 0]) & env.in_fork(s2[:, 0])
    out = dict(transitions=int(len(s)), collision_rate=float(batch['collided'].mean()),
               mean_reward=float(batch['r'].mean()), goal_rate=float(batch['done'].mean()),
               mean_unc=float(batch['unc'].mean()), mean_support=float(batch['sup'].mean()))
    if batch['mode'].min() >= 0:
        switch = batch['mode'][entered] != env.passage(s2[entered, 1])
        out['fork_entry_switch_rate'] = float(switch.mean()) if entered.any() else float('nan')
    sub = s2[np.random.default_rng(0).choice(len(s2), min(2000, len(s2)), replace=False), :2]
    d = np.sqrt(((sub[:, None, :] - data_positions[None]) ** 2).sum(-1)).min(1)
    out['ood_distance_p90'] = float(np.quantile(d, .9))
    if replay:
        seq = batch['seq']
        T, n = seq['a'].shape[:2]
        st = batch['s0'].copy()
        alive = np.ones(n, bool)
        scale = np.array([env.length, 1., 1., env.vy_max], np.float32)
        err, true_r, true_coll, rew_gap = [], [], 0, []
        for t in range(T):
            nxt, r, done, info = env.step(st, seq['a'][t], None)
            m = seq['alive'][t] & alive
            err.append(float(np.linalg.norm((nxt[m, :4] - seq['s2'][t][m, :4]) / scale, axis=1).mean()) if m.any() else float('nan'))
            true_coll += int(info['collided'][m].sum())
            # Per-step reward only: the goal bonus lands on different steps in model and truth.
            syn_r = seq['r'][t][m] - env.r_goal * seq['done'][t][m]
            rew_gap.append(float((syn_r - (r[m] - env.r_goal * done[m])).mean()) if m.any() else float('nan'))
            alive = alive & ~done
            st = np.where(alive[:, None], nxt, st)
        out['replay_state_error'] = {str(k): err[k - 1] for k in (1, 5, 10, 20) if k <= T}
        out['replay_true_collision_rate'] = true_coll / max(1, int(seq['alive'].sum()))
        out['replay_reward_gap_mean'] = float(np.nanmean(rew_gap))
    return out
