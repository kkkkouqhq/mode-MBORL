"""Waypoint controllers that define the behaviour modes.

A behaviour is a per-segment passage choice (0 = upper, 1 = lower) plus Gaussian action noise.
P_up takes every upper passage, P_down every lower one, P_rand picks independently per segment.
The controller aligns laterally with the chosen passage before entering the wall span and slows
its forward speed while misaligned, so the noise-free controllers never collide.
"""
from __future__ import annotations

import numpy as np

from .fork_env import ACC, VMAX

Y_TARGET = (0.8, 0.2)
ALIGN_TOL = 0.12
APPROACH = 0.35
KY = 3.0


def desired_velocity(env, s, choice):
    """choice: (n, k) passage per segment. Returns the controller's desired velocity (n, 2)."""
    x, y = s[:, 0], s[:, 1]
    idx = env.wall_index(x)
    before_goal = idx < env.k
    i = np.clip(idx, 0, env.k - 1)
    y_t = np.where(before_goal, np.asarray(Y_TARGET)[choice[np.arange(len(s)), i]], y)
    gap = np.abs(y_t - y)
    dist = env.wall_x[i, 0] - x
    approaching = before_goal & (dist > 0) & (dist < APPROACH)
    slow = np.clip(1. - (gap - ALIGN_TOL) / 0.25, 0.15, 1.)
    vx = VMAX * np.where(approaching, slow, 1.)
    vy = np.clip(KY * (y_t - y), -env.vy_max, env.vy_max)
    return np.stack([vx, vy], 1)


def controller_action(env, s, choice, noise, rng):
    a = (desired_velocity(env, s, choice) - s[:, 2:4]) / ACC
    if noise > 0:
        a = a + rng.normal(0, noise, a.shape)
    return np.clip(a, -1, 1).astype(np.float32)


def make_choice(policy_id, n, k, rng):
    """0 = P_up, 1 = P_down, 2 = P_rand (independent per segment, fixed within the trajectory)."""
    if policy_id == 0:
        return np.zeros((n, k), np.int64)
    if policy_id == 1:
        return np.ones((n, k), np.int64)
    return rng.integers(0, 2, (n, k))


def mode_label(env, s, choice):
    """Behaviourally relevant mode at a state: the passage the trajectory will take at the next wall."""
    i = np.clip(env.wall_index(s[:, 0]), 0, env.k - 1)
    return choice[np.arange(len(s)), i]


def policy_from_choice(env, choice, noise):
    return lambda s, t, rng: controller_action(env, s, choice, noise, rng)
