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
    def __init__(self, norm, state_dim, modes, device, gamma=.99, lr=3e-4):
        self.norm = norm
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

    def update(self, b):
        mask = b['mode'] >= 0
        if not mask.any():
            return dict(hyper_loss=float('nan'))
        s, k, r, s2, done = b['s'][mask], b['mode'][mask].long(), b['r'][mask], b['s2'][mask], b['done'][mask]
        with torch.no_grad():
            n1, n2 = self.values(s2, target=True)
            nxt = torch.min(n1, n2).max(-1).values
            target = r + self.gamma * (~done).float() * nxt
        q1, q2 = self.values(s)
        q1k, q2k = q1.gather(1, k[:, None]).squeeze(1), q2.gather(1, k[:, None]).squeeze(1)
        loss = F.mse_loss(q1k, target) + F.mse_loss(q2k, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        polyak(self.t1, self.q1); polyak(self.t2, self.q2)
        return dict(hyper_loss=float(loss.detach()), hyper_q=float(q1k.mean().detach()))

    def greedy(self, s_np):
        return self.q_min(torch.as_tensor(s_np, device=self.device)).argmax(-1).cpu().numpy()


def sticky_mode_policy(env, hyper, beta, switch_rule, epsilon, noise, random_modes=False):
    """Returns act_fn(states, t, rng) -> (actions, modes) for _collect / evaluation.

    The mode memory is held in a closure and re-initialised on t == 0, so one act_fn serves one batch.
    """
    state = {}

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
            redraw = rng.uniform(size=len(s)) < beta
            if switch_rule == 'fork':
                redraw &= env.in_fork(s[:, 0])
            if redraw.any():
                state['mode'] = np.where(redraw, choose(s, rng), state['mode'])
        return style_actions(env, s, state['mode'], noise, rng), state['mode'].copy()

    return act


def generate_hyper(env, data, hyper, n_starts, h, rng, *, beta, switch_rule, epsilon=.1, noise=.3, random_modes=False,
                   sim=None, penalty='none', lam=0., support=None):
    idx = rng.choice(len(data['observations']), n_starts, replace=False)
    s0 = data['observations'][idx].astype(np.float32)
    return _collect(env, s0, sticky_mode_policy(env, hyper, beta, switch_rule, epsilon, noise, random_modes), h, rng,
                    sim=sim, penalty=penalty, lam=lam, support=support)


def hierarchical_policy(env, hyper, beta, switch_rule):
    """Deployment: greedy sticky mode choice over the oracle (noise-free) styles."""
    act = sticky_mode_policy(env, hyper, beta, switch_rule, epsilon=0., noise=0.)
    return lambda s, t, rng: act(s, t, rng)[0]
