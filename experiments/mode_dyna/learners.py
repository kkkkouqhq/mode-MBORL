"""Minimal offline learners (TD3+BC, IQL, %BC) over a real + synthetic replay buffer.

The learners are deliberately plain so that the only thing varying across arms is the synthetic
data they are given. IQL uses the deterministic-actor / advantage-weighted-regression variant.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIELDS = ('s', 'a', 'r', 's2', 'done', 'mode')


def mlp(n_in, n_out, hidden=256):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class Buffer:
    """Real transitions plus a (possibly refreshing) synthetic store; samples a fixed mix of the two."""
    def __init__(self, real, device, synthetic_capacity=0):
        self.device = device
        self.real = {k: torch.as_tensor(np.asarray(v), device=device) for k, v in real.items()}
        self.n_real = len(real['s'])
        self.cap = synthetic_capacity
        self.syn = None
        self.n_syn = 0
        self.ptr = 0

    def add_synthetic(self, batch):
        n = len(batch['s'])
        if self.syn is None:
            self.syn = {k: torch.zeros((self.cap,) + tuple(np.asarray(batch[k]).shape[1:]),
                                       dtype=self.real[k].dtype, device=self.device) for k in FIELDS}
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.cap
        for k in FIELDS:
            self.syn[k][idx] = torch.as_tensor(np.asarray(batch[k]), device=self.device, dtype=self.real[k].dtype)
        self.ptr = (self.ptr + n) % self.cap
        self.n_syn = min(self.cap, self.n_syn + n)

    def sample(self, batch_size, synthetic_fraction, g):
        n_syn = int(round(batch_size * synthetic_fraction)) if self.n_syn else 0
        ir = torch.randint(self.n_real, (batch_size - n_syn,), device=self.device, generator=g)
        out = {k: self.real[k][ir] for k in FIELDS}
        if n_syn:
            isyn = torch.randint(self.n_syn, (n_syn,), device=self.device, generator=g)
            out = {k: torch.cat([out[k], self.syn[k][isyn]]) for k in FIELDS}
        return out


class Normalizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def forward(self, s):
        return (s - self.mean) / self.std


class Actor(nn.Module):
    def __init__(self, norm, state_dim, action_dim):
        super().__init__()
        self.norm, self.net = norm, mlp(state_dim, action_dim)

    def forward(self, s):
        return torch.tanh(self.net(self.norm(s)))


class TwinQ(nn.Module):
    def __init__(self, norm, state_dim, action_dim):
        super().__init__()
        self.norm = norm
        self.q1, self.q2 = mlp(state_dim + action_dim, 1), mlp(state_dim + action_dim, 1)

    def forward(self, s, a):
        x = torch.cat([self.norm(s), a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ValueNet(nn.Module):
    def __init__(self, norm, state_dim):
        super().__init__()
        self.norm, self.net = norm, mlp(state_dim, 1)

    def forward(self, s):
        return self.net(self.norm(s)).squeeze(-1)


def polyak(target, source, tau=.005):
    with torch.no_grad():
        for p, q in zip(target.parameters(), source.parameters()):
            p.lerp_(q, tau)


class TD3BC:
    def __init__(self, norm, state_dim, action_dim, device, gamma=.99, alpha=2.5, lr=3e-4, policy_noise=.2, noise_clip=.5, delay=2):
        self.actor = Actor(norm, state_dim, action_dim).to(device)
        self.critic = TwinQ(norm, state_dim, action_dim).to(device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.alpha, self.policy_noise, self.noise_clip, self.delay = gamma, alpha, policy_noise, noise_clip, delay
        self.it = 0

    def update(self, b, g, b_actor=None):
        """`b` feeds the critic; `b_actor` (default: b) feeds the actor. Lets a study route synthetic data to one module only."""
        b_actor = b if b_actor is None else b_actor
        with torch.no_grad():
            noise = (torch.randn(b['a'].shape, device=b['a'].device, generator=g) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            a2 = (self.actor_t(b['s2']) + noise).clamp(-1, 1)
            q1, q2 = self.critic_t(b['s2'], a2)
            target = b['r'] + self.gamma * (~b['done']).float() * torch.min(q1, q2)
        q1, q2 = self.critic(b['s'], b['a'])
        loss_c = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()
        info = dict(critic_loss=float(loss_c.detach()), q=float(q1.mean().detach()))
        self.it += 1
        if self.it % self.delay == 0:
            pi = self.actor(b_actor['s'])
            q = self.critic(b_actor['s'], pi)[0]
            lam = self.alpha / q.abs().mean().detach().clamp_min(1e-6)
            loss_a = -lam * q.mean() + F.mse_loss(pi, b_actor['a'])
            self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()
            polyak(self.actor_t, self.actor); polyak(self.critic_t, self.critic)
            info["actor_loss"] = float(loss_a.detach())
        return info

    def act(self, s):
        with torch.no_grad():
            return self.actor(s)

    def q_value(self, s, a):
        with torch.no_grad():
            return torch.min(*self.critic(s, a))


class IQL:
    def __init__(self, norm, state_dim, action_dim, device, gamma=.99, expectile=.7, beta=3., lr=3e-4, max_weight=100.):
        self.actor = Actor(norm, state_dim, action_dim).to(device)
        self.critic = TwinQ(norm, state_dim, action_dim).to(device)
        self.value = ValueNet(norm, state_dim).to(device)
        self.critic_t = copy.deepcopy(self.critic)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_v = torch.optim.Adam(self.value.parameters(), lr=lr)
        self.gamma, self.expectile, self.beta, self.max_weight = gamma, expectile, beta, max_weight

    def update(self, b, g, b_actor=None):
        """`b` feeds Q and V; `b_actor` (default: b) feeds the advantage-weighted actor regression."""
        b_actor = b if b_actor is None else b_actor
        with torch.no_grad():
            q_t = torch.min(*self.critic_t(b['s'], b['a']))
            v2 = self.value(b['s2'])
            target = b['r'] + self.gamma * (~b['done']).float() * v2
        v = self.value(b['s'])
        diff = q_t - v
        loss_v = (torch.abs(self.expectile - (diff < 0).float()) * diff ** 2).mean()
        self.opt_v.zero_grad(); loss_v.backward(); self.opt_v.step()
        q1, q2 = self.critic(b['s'], b['a'])
        loss_c = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()
        with torch.no_grad():
            if b_actor is b:
                adv = q_t - v
            else:
                adv = torch.min(*self.critic_t(b_actor['s'], b_actor['a'])) - self.value(b_actor['s'])
            w = torch.exp(self.beta * adv).clamp(max=self.max_weight)
        pi = self.actor(b_actor['s'])
        loss_a = (w * ((pi - b_actor['a']) ** 2).sum(-1)).mean()
        self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()
        polyak(self.critic_t, self.critic)
        return dict(critic_loss=float(loss_c.detach()), value_loss=float(loss_v.detach()), actor_loss=float(loss_a.detach()), q=float(q1.mean().detach()))

    def act(self, s):
        with torch.no_grad():
            return self.actor(s)

    def q_value(self, s, a):
        with torch.no_grad():
            return torch.min(*self.critic(s, a))


class BC:
    """Behaviour cloning on whatever the buffer provides (used for %BC with a pre-filtered real set)."""
    def __init__(self, norm, state_dim, action_dim, device, lr=3e-4, **_):
        self.actor = Actor(norm, state_dim, action_dim).to(device)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def update(self, b, g, b_actor=None):
        b = b if b_actor is None else b_actor
        loss = F.mse_loss(self.actor(b['s']), b['a'])
        self.opt_a.zero_grad(); loss.backward(); self.opt_a.step()
        return dict(actor_loss=float(loss.detach()))

    def act(self, s):
        with torch.no_grad():
            return self.actor(s)

    def q_value(self, s, a):
        return None


LEARNERS = dict(td3bc=TD3BC, iql=IQL, bc=BC)


def make_learner(name, data, device, **kw):
    norm = Normalizer(data['observations'].mean(0), data['observations'].std(0))
    return LEARNERS[name](norm, data['observations'].shape[1], data['actions'].shape[1], device, **kw)


def real_transitions(data, mask=None):
    sel = slice(None) if mask is None else mask
    return dict(s=data['observations'][sel].astype(np.float32), a=data['actions'][sel].astype(np.float32),
                r=data['rewards'][sel].astype(np.float32), s2=data['next_observations'][sel].astype(np.float32),
                done=data['terminals'][sel].astype(bool), mode=data['mode_labels'][sel].astype(np.int64))


def top_fraction_mask(data, fraction):
    """Transitions belonging to the top `fraction` of episodes by return (for %BC)."""
    rets = data['episode_returns']
    cut = np.quantile(rets, 1 - fraction)
    keep = rets >= cut
    return keep[data['episode_ids']]


def torch_policy(learner, device, noise=0., rng_torch=None):
    """numpy policy callable for env.rollout from a torch learner."""
    def policy(s, t, rng):
        a = learner.act(torch.as_tensor(s, device=device))
        if noise > 0:
            a = a + noise * torch.randn(a.shape, device=device, generator=rng_torch)
        return a.clamp(-1, 1).cpu().numpy()
    return policy
