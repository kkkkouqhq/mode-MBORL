"""M1-o: mode-level on-policy rollouts with a hyper-Q over the two oracle styles.

Q_H(s, k) is the value of choosing style k at s and acting greedily (with the same stickiness)
afterwards, learned by double-Q TD on real transitions (k = recorded mode label) and synthetic
transitions (k = the mode that produced them). The rollout policy is epsilon-greedy over Q_H with
stickiness: at every step the previous mode is kept with probability 1 - beta, otherwise the mode
is re-drawn; with switch_rule='fork' re-drawing is only allowed in the open fork regions.
beta = 0 is the fixed-length skill (never switch inside a rollout), beta = 1 is per-step resampling.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .learners import mlp, polyak
from .rollouts import _collect, style_actions


class HyperQ:
    """Q_H(s, k): value of mode k at s.

    bootstrap='max'    r + gamma max_k' Q(s', k')          greedy over modes; k' may be unobserved at s' (OOD mode)
    bootstrap='sarsa'  r + gamma Q(s', k)                  value of COMMITTING to k (= Q^{P_k}, what arm E uses with an
                                                           oracle); never bootstraps on an unobserved mode
    bootstrap='masked' r + gamma max_{k' in supp(s')} Q    max restricted to modes with local data frequency >= tau
    """
    def __init__(self, norm, state_dim, modes, device, gamma=.99, lr=3e-4, bootstrap='max', table=None, tau=.05):
        self.norm = norm
        self.bootstrap, self.table, self.tau = bootstrap, table, tau
        self.q1, self.q2 = mlp(state_dim, modes).to(device), mlp(state_dim, modes).to(device)
        self.t1, self.t2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gamma, self.modes, self.device = gamma, modes, device

    def values(self, s, target=False):
        x = self.norm(s)
        a, b = (self.t1, self.t2) if target else (self.q1, self.q2)
        return a(x), b(x)

    def q_min(self, s):
        with torch.no_grad():
            q1, q2 = self.values(s)
            return torch.min(q1, q2)

    def support_mask(self, s):
        """(N, modes) bool: modes with local data frequency >= tau at s (position grid)."""
        p_lower = torch.as_tensor(self.table.p_lower[self.table.cell(s.detach().cpu().numpy())], device=s.device, dtype=torch.float32)
        alpha = torch.stack([1 - p_lower, p_lower], -1)
        mask = alpha >= self.tau
        mask.scatter_(1, alpha.argmax(-1, keepdim=True), True)
        return mask

    def update(self, b):
        mask = b['mode'] >= 0
        if not mask.any():
            return dict(hyper_loss=float('nan'))
        s, k, r, s2, done = b['s'][mask], b['mode'][mask].long(), b['r'][mask], b['s2'][mask], b['done'][mask]
        with torch.no_grad():
            n1, n2 = self.values(s2, target=True)
            nq = torch.min(n1, n2)
            if self.bootstrap == 'sarsa':
                nxt = nq.gather(1, k[:, None]).squeeze(1)
            elif self.bootstrap == 'masked':
                nxt = nq.masked_fill(~self.support_mask(s2), -1e9).max(-1).values
            else:
                nxt = nq.max(-1).values
            target = r + self.gamma * (~done).float() * nxt
        q1, q2 = self.values(s)
        q1k, q2k = q1.gather(1, k[:, None]).squeeze(1), q2.gather(1, k[:, None]).squeeze(1)
        loss = F.mse_loss(q1k, target) + F.mse_loss(q2k, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        polyak(self.t1, self.q1); polyak(self.t2, self.q2)
        return dict(hyper_loss=float(loss.detach()), hyper_q=float(q1k.mean().detach()))

    def greedy(self, s_np):
        s = torch.as_tensor(s_np, device=self.device)
        q = self.q_min(s)
        if self.bootstrap == 'masked':
            q = q.masked_fill(~self.support_mask(s), -1e9)
        return q.argmax(-1).cpu().numpy()


def sticky_mode_policy(env, hyper, beta, switch_rule, epsilon, noise, random_modes=False, table=None, tau=.05):
    """Returns act_fn(states, t, rng) -> (actions, modes) for _collect / evaluation.

    The mode memory is held in a closure and re-initialised on t == 0, so one act_fn serves one batch.
    switch_rule: 'any' (every step, prob beta) | 'fork' (open regions only) | 'every<n>' (fixed interval) |
    'data' (DATA-DEFINED termination: only where the local minority-mode weight in the dataset >= tau,
    i.e. where the behaviour data itself disagrees). act.stats counts decision opportunities and switches.
    """
    state = {}
    stats = dict(steps=0, decisions=0, switches=0)

    def choose(s, rng):
        if random_modes:
            return rng.integers(0, 2, len(s))
        g = hyper.greedy(s)
        if epsilon > 0:
            flip = rng.uniform(size=len(s)) < epsilon
            g = np.where(flip, rng.integers(0, hyper.modes, len(s)), g)
        return g

    def act(s, t, rng):
        if t == 0:
            state['mode'] = choose(s, rng)
        else:
            if switch_rule.startswith('every'):
                n = int(switch_rule[5:])
                redraw = np.full(len(s), t % n == 0)
            else:
                redraw = rng.uniform(size=len(s)) < beta
                if switch_rule == 'fork':
                    redraw &= env.in_fork(s[:, 0])
                elif switch_rule == 'data':
                    p_lower = table.p_lower[table.cell(s)]
                    redraw &= np.minimum(p_lower, 1 - p_lower) >= tau
            stats['steps'] += len(s)
            stats['decisions'] += int(redraw.sum())
            if redraw.any():
                new = np.where(redraw, choose(s, rng), state['mode'])
                stats['switches'] += int((new != state['mode']).sum())
                state['mode'] = new
        return style_actions(env, s, state['mode'], noise, rng), state['mode'].copy()

    act.stats = stats
    return act


def generate_hyper(env, data, hyper, n_starts, h, rng, *, beta, switch_rule, epsilon=.1, noise=.3, random_modes=False,
                   sim=None, penalty='none', lam=0., support=None, table=None, tau=.05):
    idx = rng.choice(len(data['observations']), n_starts, replace=False)
    s0 = data['observations'][idx].astype(np.float32)
    return _collect(env, s0, sticky_mode_policy(env, hyper, beta, switch_rule, epsilon, noise, random_modes, table, tau), h, rng,
                    sim=sim, penalty=penalty, lam=lam, support=support)


def hierarchical_policy(env, hyper, beta, switch_rule, table=None, tau=.05):
    """Deployment: greedy sticky mode choice over the oracle (noise-free) styles. `.stats` counts decisions."""
    act = sticky_mode_policy(env, hyper, beta, switch_rule, epsilon=0., noise=0., table=table, tau=tau)
    pol = lambda s, t, rng: act(s, t, rng)[0]
    pol.stats = act.stats
    return pol
