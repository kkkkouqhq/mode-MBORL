"""Multi-fork corridor: a vectorised 2-D point mass with inertia, divider walls, mud and a goal.

Layout (x grows to the right; corridor height 1):

    start   | seg 0 |  fork  | seg 1 |  fork  | seg 2 | goal
    region  | ===== |        | ===== |        | ===== |
    x<0.5     wall             wall             wall    x>goal_x

Each segment has a divider wall in the middle of the corridor height, leaving an upper and a
lower passage. In every segment one of the two passages is "mud" (velocity is damped inside).
Which one is drawn per episode and is part of the observation (one bit per segment), so the
cheapest route depends on the state, while the behaviour styles (always-up / always-down)
ignore it. Switching passage between segments costs lateral manoeuvring time (lateral speed is
capped), so avoiding mud is not free.

Rewards: -1 per step, -c_wall on divider collision, +r_goal on reaching the goal (terminal).
State = (x, y, vx, vy, m_0..m_{k-1}); action = acceleration in [-1, 1]^2. All methods are pure
functions of batched arrays so that any state can be set and rolled from.
"""
from __future__ import annotations

import numpy as np

DT = 0.1
ACC = 0.3
DRAG = 0.1
VMAX = 1.0
HEIGHT = 1.0
WALL_T = 0.2
SEG_LEN = 1.0
START_X = (0.05, 0.45)
START_Y = (0.1, 0.9)
WALL_FRAC = (0.2, 0.8)


class ForkEnv:
    def __init__(self, k=3, mud=0.5, vy_max=0.6, c_wall=2., r_goal=100., t_max=200, dyn_noise=0.):
        self.k, self.mud, self.vy_max, self.c_wall, self.r_goal, self.t_max, self.dyn_noise = k, mud, vy_max, c_wall, r_goal, t_max, dyn_noise
        self.length = 0.5 + k * SEG_LEN + 0.5
        self.goal_x = self.length - 0.3
        self.seg_x0 = 0.5 + np.arange(k) * SEG_LEN
        self.wall_x = np.stack([self.seg_x0 + WALL_FRAC[0] * SEG_LEN, self.seg_x0 + WALL_FRAC[1] * SEG_LEN], 1)
        self.wall_y = (0.5 - WALL_T / 2, 0.5 + WALL_T / 2)
        self.state_dim, self.action_dim = 4 + k, 2
        self.vlim = np.array([VMAX, vy_max], np.float32)
        self.state_low = np.concatenate([[0., 0., -VMAX, -vy_max], np.zeros(k)]).astype(np.float32)
        self.state_high = np.concatenate([[self.length, HEIGHT, VMAX, vy_max], np.ones(k)]).astype(np.float32)

    # geometry -----------------------------------------------------------------------------
    def wall_index(self, x):
        """Index of the wall the agent has not yet passed (k = none left)."""
        return np.searchsorted(self.wall_x[:, 1], x, side='right')

    def in_wall_x(self, x):
        idx = self.wall_index(x)
        i = np.clip(idx, 0, self.k - 1)
        return (idx < self.k) & (x >= self.wall_x[i, 0]) & (x < self.wall_x[i, 1])

    def in_wall(self, p):
        return self.in_wall_x(p[:, 0]) & (p[:, 1] > self.wall_y[0]) & (p[:, 1] < self.wall_y[1])

    @staticmethod
    def passage(y):
        """0 = upper passage side, 1 = lower."""
        return (y < 0.5).astype(np.int64)

    def in_mud(self, p, bits):
        i = np.clip(self.wall_index(p[:, 0]), 0, self.k - 1)
        return self.in_wall_x(p[:, 0]) & (self.passage(p[:, 1]) == bits[np.arange(len(p)), i])

    def in_fork(self, x):
        """Open region (start region or between walls): the only places where switching passage is sensible."""
        return ~self.in_wall_x(x) & (x < self.goal_x)

    def bits(self, s):
        return np.rint(s[:, 4:4 + self.k]).astype(np.int64)

    # dynamics ------------------------------------------------------------------------------
    def reset(self, n, rng):
        s = np.zeros((n, self.state_dim), np.float32)
        s[:, 0] = rng.uniform(*START_X, n)
        s[:, 1] = rng.uniform(*START_Y, n)
        s[:, 4:] = rng.integers(0, 2, (n, self.k))
        return s

    def step(self, s, a, rng=None):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        v = np.clip(s[:, 2:4] * (1 - DRAG) + a * ACC, -self.vlim, self.vlim)
        if self.dyn_noise > 0:
            v = v + rng.normal(0, self.dyn_noise, v.shape).astype(np.float32)
        # Mud damps the velocity before the move, so re-accelerating every step does not escape it.
        mud = self.in_mud(s[:, :2], self.bits(s))
        v[mud] *= self.mud
        p = s[:, :2].copy()
        collided = np.zeros(len(s), bool)
        # Axis-separable moves so the agent can slide along a wall instead of freezing.
        for axis in (0, 1):
            trial = p.copy()
            trial[:, axis] += v[:, axis] * DT
            hit = self.in_wall(trial)
            p[~hit] = trial[~hit]
            v[hit, axis] = 0.
            collided |= hit
        low, high = p[:, 1] < 0., p[:, 1] > HEIGHT
        p[low, 1], p[high, 1] = 0., HEIGHT
        v[low | high, 1] = 0.
        left = p[:, 0] < 0.
        p[left, 0] = 0.
        v[left, 0] = 0.
        nxt = np.concatenate([p, v, s[:, 4:]], 1).astype(np.float32)
        done = p[:, 0] >= self.goal_x
        r = -1. - self.c_wall * collided + self.r_goal * done
        return nxt, r.astype(np.float32), done, dict(collided=collided, mud=mud)

    # rollouts ------------------------------------------------------------------------------
    def rollout(self, s0, policy, rng, steps=None, gamma=1., record=False):
        """Roll a batch from s0 under `policy(states, t, rng) -> actions`.

        Returns discounted returns, alive mask at the end, final states, lengths, collision counts
        and (optionally) the full (T, n, ...) trajectory arrays.
        """
        steps = self.t_max if steps is None else steps
        s = np.asarray(s0, np.float32).copy()
        n = len(s)
        ret = np.zeros(n)
        alive = np.ones(n, bool)
        length = np.zeros(n, np.int64)
        collisions = np.zeros(n, np.int64)
        traj = dict(s=[], a=[], r=[], s2=[], done=[], alive=[]) if record else None
        disc = 1.
        for t in range(steps):
            a = policy(s, t, rng)
            nxt, r, done, info = self.step(s, a, rng)
            if record:
                traj['s'].append(s.copy()); traj['a'].append(a.copy()); traj['r'].append(r.copy())
                traj['s2'].append(nxt.copy()); traj['done'].append(done.copy()); traj['alive'].append(alive.copy())
            ret += disc * np.where(alive, r, 0.)
            collisions += alive & info['collided']
            length += alive
            alive = alive & ~done
            s = np.where(alive[:, None], nxt, s)
            disc *= gamma
            if not alive.any():
                break
        if record:
            traj = {k: np.stack(v) for k, v in traj.items()}
        return dict(ret=ret, alive=alive, final=s, length=length, collisions=collisions, traj=traj)
