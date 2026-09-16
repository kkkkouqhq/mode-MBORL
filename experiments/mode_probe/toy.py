"""One fixed 2-D MDP, two routes around a wall. A diagnostic, not a benchmark claim."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .models import Behavior


class RouteBehavior(nn.Module):
    modes, action_dim = 2, 2

    def __init__(self, right_probability=.1):
        super().__init__()
        if not 0 < right_probability < 1:
            raise ValueError('right_probability must be in (0, 1).')
        self.right_probability = right_probability

    def components(self, states):
        x, y = states[:, 0], states[:, 1]
        right = torch.where(x > .2, .98, torch.where(x < -.2, .02, self.right_probability))
        alpha = torch.stack([1 - right, right], -1)
        targets = states.new_zeros((len(states), 2, 2))
        targets[:, :, 0] = states.new_tensor([-.65, .65])
        targets[:, :, 1] = torch.where(y < .45, .45, 1.55).unsqueeze(-1)
        targets[y > 1.45] = states.new_tensor([0., 2.])
        direction = targets - states[:, None, :]
        action_mean = .92 * direction / direction.norm(dim=-1, keepdim=True).clamp_min(.1)
        mu = torch.atanh(action_mean.clamp(-.97, .97))
        return alpha, mu, torch.full_like(mu, .18)

    sample = Behavior.sample


class OracleDynamics:
    def step(self, states, actions, generator=None, member_ids=None):
        nxt = states + .22 * actions.clamp(-1, 1)
        # Swept collision check rather than only checking the endpoint.
        fraction = states.new_tensor([.25, .5, .75, 1.])[None, :, None]
        segment = states[:, None, :] + fraction * (nxt - states)[:, None, :]
        hit = ((segment[:, :, 0].abs() < .32) & (segment[:, :, 1] > .65)
               & (segment[:, :, 1] < 1.35)).any(-1)
        outside = (nxt[:, 0].abs() > 1.3) | (nxt[:, 1] < -.2) | (nxt[:, 1] > 2.3)
        target = states.new_tensor([0., 2.])
        old_distance, new_distance = (states - target).norm(dim=-1), (nxt - target).norm(dim=-1)
        goal = (new_distance < .15) & ~hit & ~outside
        # A small, explicit progress bonus makes the rare right route modestly better.
        # Both sides remain viable. No method-specific reward or success criterion.
        reward = 2 * (old_distance - new_distance) - .05 + 10 * goal - 10 * (hit | outside)
        reward += .5 * (nxt[:, 1] - states[:, 1]).clamp_min(0) * (nxt[:, 0] > .4)
        zero = torch.zeros_like(reward)
        return nxt, reward, hit | outside | goal, zero, zero


class ToyEnv:
    def __init__(self, max_steps=24):
        self.max_steps = max_steps
        self.dynamics = OracleDynamics()

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.state = np.array([rng.uniform(-.08, .08), 0.], np.float32)
        self.t = 0
        return self.state.copy()

    def step(self, action):
        s = torch.tensor(self.state[None])
        a = torch.tensor(np.asarray(action, np.float32)[None])
        nxt, r, done, _, _ = self.dynamics.step(s, a)
        self.state = nxt[0].numpy()
        self.t += 1
        success = bool(np.linalg.norm(self.state - [0., 2.]) < .15 and r[0] > 0)
        return self.state.copy(), float(r[0]), bool(done[0]), self.t >= self.max_steps, {'success': success}


def generate(episodes=500, seed=2026, right_probability=.1):
    behavior, env = RouteBehavior(right_probability), ToyEnv()
    g = torch.Generator().manual_seed(seed)
    rows = []
    for ep in range(episodes):
        state = env.reset(seed + ep)
        for t in range(env.max_steps):
            action = behavior.sample(torch.tensor(state[None]), g)[0].numpy()
            nxt, reward, terminal, timeout, _ = env.step(action)
            rows.append((state, action, reward, nxt, terminal, timeout, ep))
            state = nxt
            if terminal or timeout:
                break
    return dict(observations=np.asarray([r[0] for r in rows], np.float32),
                actions=np.asarray([r[1] for r in rows], np.float32),
                rewards=np.asarray([r[2] for r in rows], np.float32),
                next_observations=np.asarray([r[3] for r in rows], np.float32),
                terminals=np.asarray([r[4] for r in rows], bool),
                timeouts=np.asarray([r[5] for r in rows], bool),
                episode_ids=np.asarray([r[6] for r in rows], np.int64),
                dynamics_valid=np.ones(len(rows), bool),
                action_low=np.full(2, -1., np.float32), action_high=np.full(2, 1., np.float32))
