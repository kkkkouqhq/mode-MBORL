from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


def normal(shape, reference, generator):
    return torch.randn(shape, device=reference.device, dtype=reference.dtype, generator=generator)


class Behavior(nn.Module):
    """Tanh-transformed Gaussian mixture; fitting and sampling use the same law."""
    def __init__(self, state_dim, action_dim, modes, hidden, mean, std):
        super().__init__()
        self.action_dim, self.modes = action_dim, modes
        self.register_buffer('state_mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('state_std', torch.as_tensor(std, dtype=torch.float32))
        self.net = mlp(state_dim, modes * (2 * action_dim + 1), hidden)

    def components(self, states):
        out = self.net((states - self.state_mean) / self.state_std)
        logits = out[:, :self.modes]
        mu, logstd = out[:, self.modes:].reshape(-1, self.modes, 2 * self.action_dim).chunk(2, -1)
        return logits.softmax(-1), mu, logstd.clamp(-4, .5).exp()

    def log_prob(self, states, actions):
        alpha, mu, std = self.components(states)
        a = actions.clamp(-1 + 1e-5, 1 - 1e-5)
        latent = torch.atanh(a).unsqueeze(1)
        comp = (-.5 * ((latent - mu) / std).square() - std.log()
                - .5 * math.log(2 * math.pi)).sum(-1)
        return torch.logsumexp(alpha.clamp_min(1e-12).log() + comp, -1) - torch.log1p(-a.square()).sum(-1)

    def sample(self, states, generator):
        alpha, mu, std = self.components(states)
        idx = torch.multinomial(alpha, 1, generator=generator).squeeze(-1)
        rows = torch.arange(len(states), device=states.device)
        return torch.tanh(mu[rows, idx] + std[rows, idx] * normal((len(states), self.action_dim), states, generator))


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden, mean, std):
        super().__init__()
        self.register_buffer('state_mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('state_std', torch.as_tensor(std, dtype=torch.float32))
        self.net = mlp(state_dim + action_dim, 1, hidden)

    def forward(self, states, actions):
        return self.net(torch.cat([(states - self.state_mean) / self.state_std, actions], -1)).squeeze(-1)


class Member(nn.Module):
    def __init__(self, state_dim, action_dim, hidden):
        super().__init__()
        self.net = mlp(state_dim + action_dim, 2 * (state_dim + 1), hidden)

    def forward(self, x):
        mu, raw = self.net(x).chunk(2, -1)
        # Bounded log variance; no unconstrained variance collapse.
        return mu, -7 + 8 * torch.sigmoid(raw)


def termination(env_key, states):
    finite = torch.isfinite(states).all(-1)
    if env_key == 'hopper':
        healthy = finite & (states[:, 1:].abs() < 100).all(-1) & (states[:, 0] > .7) & (states[:, 1].abs() < .2)
    elif env_key == 'walker2d':
        healthy = finite & (states[:, 0] > .8) & (states[:, 0] < 2) & (states[:, 1].abs() < 1)
    elif env_key == 'halfcheetah':
        healthy = finite
    elif env_key == 'toy':
        wall = (states[:, 0].abs() < .32) & (states[:, 1] > .65) & (states[:, 1] < 1.35)
        goal = ((states - states.new_tensor([0., 2.])).square().sum(-1)).sqrt() < .15
        outside = (states[:, 0].abs() > 1.3) | (states[:, 1] < -.2) | (states[:, 1] > 2.3)
        healthy = finite & ~wall & ~goal & ~outside
    else:
        raise ValueError(f'No validated termination rule for {env_key!r}.')
    return ~healthy


class Ensemble(nn.Module):
    def __init__(self, state_dim, action_dim, hidden, members, mean, std, target_mean, target_std, env_key):
        super().__init__()
        self.register_buffer('state_mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('state_std', torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer('target_mean', torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer('target_std', torch.as_tensor(target_std, dtype=torch.float32))
        self.members = nn.ModuleList([Member(state_dim, action_dim, hidden) for _ in range(members)])
        self.env_key = env_key

    def predictions(self, states, actions):
        x = torch.cat([(states - self.state_mean) / self.state_std, actions], -1)
        outputs = [m(x) for m in self.members]
        mus = torch.stack([x[0] for x in outputs]) * self.target_std + self.target_mean
        stds = torch.stack([(.5 * x[1]).exp() for x in outputs]) * self.target_std
        return mus, stds

    def step(self, states, actions, generator, member_ids=None):
        mus, stds = self.predictions(states, actions)
        if member_ids is None:
            member_ids = torch.randint(len(self.members), (len(states),), device=states.device, generator=generator)
        rows = torch.arange(len(states), device=states.device)
        sample = mus[member_ids, rows] + stds[member_ids, rows] * normal(mus.shape[1:], states, generator)
        nxt = states + sample[:, :-1]
        # Keep reward and standardized-state uncertainty separate, with explicit coefficients.
        state_unc = (mus[:, :, :-1].std(0, unbiased=False) / self.state_std).norm(dim=-1)
        reward_unc = mus[:, :, -1].std(0, unbiased=False)
        return nxt, sample[:, -1], termination(self.env_key, nxt), state_unc, reward_unc


@torch.no_grad()
def value(critic, behavior, states, generator, samples=4):
    repeated = states.repeat_interleave(samples, 0)
    actions = behavior.sample(repeated, generator)
    return critic(repeated, actions).reshape(len(states), samples).mean(-1)
