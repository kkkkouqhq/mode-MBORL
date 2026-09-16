"""D4RL import without crossing resets or interpreting timeouts as death."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def convert_raw(raw, *, max_episode_steps=None, action_low=-1., action_high=1.):
    obs = np.asarray(raw['observations'], dtype=np.float32)
    act = np.asarray(raw['actions'], dtype=np.float32)
    rew = np.asarray(raw['rewards'], dtype=np.float32).reshape(-1)
    terminal = np.asarray(raw['terminals'], dtype=bool).reshape(-1)
    n = len(obs)
    if obs.ndim != 2 or act.ndim != 2 or n < 2:
        raise ValueError('Expected at least two vector observations/actions.')
    if any(len(x) != n for x in (act, rew, terminal)):
        raise ValueError('D4RL field lengths differ.')
    explicit_next = 'next_observations' in raw
    nxt = np.asarray(raw.get('next_observations', obs), dtype=np.float32)
    if nxt.shape != obs.shape:
        raise ValueError('next_observations shape mismatch.')
    if 'timeouts' in raw:
        timeout = np.asarray(raw['timeouts'], dtype=bool).reshape(-1)
        if len(timeout) != n:
            raise ValueError('timeouts length mismatch.')
    elif max_episode_steps is not None:
        if max_episode_steps < 1:
            raise ValueError('max_episode_steps must be positive.')
        timeout = np.zeros(n, dtype=bool)
        t = 0
        for i in range(n):
            timeout[i] = t + 1 == max_episode_steps
            t = 0 if terminal[i] or timeout[i] else t + 1
    else:
        raise ValueError('Raw ordered data needs timeouts or an explicit max_episode_steps; '
                         'episode boundaries must not be guessed after shuffling.')
    low = np.broadcast_to(np.asarray(action_low, np.float32), (act.shape[1],)).copy()
    high = np.broadcast_to(np.asarray(action_high, np.float32), low.shape).copy()
    if not np.all(np.isfinite(low) & np.isfinite(high) & (high > low)):
        raise ValueError('Finite, ordered action bounds required.')
    if np.any(act < low - 1e-4) or np.any(act > high + 1e-4):
        raise ValueError('Actions outside supplied action bounds.')
    actions = np.clip(2 * (act - low) / (high - low) - 1, -1, 1)
    episode = np.zeros(n, np.int64)
    episode[1:] = np.cumsum((terminal | timeout)[:-1])
    keep = np.ones(n, dtype=bool)
    valid = np.ones(n, dtype=bool)
    if not explicit_next:
        nxt = np.concatenate([obs[1:], obs[-1:]], axis=0)
        # A reset observation is NOT s'. Preserve terminal rewards for FQE and
        # reward fitting, but mask their unobserved delta targets in model fitting.
        valid = ~(terminal | timeout)
        valid[-1] = False
        nxt[~valid] = obs[~valid]
        # Timeout transitions need the real final observation to bootstrap.
        # Drop them when it is missing. Do not fake an absorbing terminal.
        keep = ~timeout | terminal
        if not terminal[-1]:
            keep[-1] = False
    result = dict(observations=obs[keep], actions=actions[keep], rewards=rew[keep],
                  next_observations=nxt[keep], terminals=terminal[keep],
                  timeouts=timeout[keep], episode_ids=episode[keep],
                  dynamics_valid=valid[keep], action_low=low, action_high=high)
    if not all(np.isfinite(result[k]).all() for k in
               ('observations', 'actions', 'rewards', 'next_observations')):
        raise ValueError('Nonfinite transition data.')
    meta = dict(raw_transitions=n, kept_transitions=int(keep.sum()),
                dropped_missing_timeout_or_final_next=int((~keep).sum()),
                missing_terminal_next=int((keep & ~valid).sum()),
                explicit_next_observations=explicit_next,
                episode_count=int(len(np.unique(episode[keep]))))
    return result, meta


def save_data(path, data, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, metadata=np.asarray(json.dumps(metadata)))


def load_data(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files if k != 'metadata'}
        metadata = json.loads(str(f['metadata']))
    return data, metadata


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_sha256():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def episode_split(ids, seed=2026, fraction=.2):
    episodes = np.unique(ids)
    if len(episodes) < 2:
        raise ValueError('At least two episodes needed for a held-out-episode split.')
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be in (0, 1).')
    np.random.default_rng(seed).shuffle(episodes)
    n_val = min(len(episodes) - 1, max(1, int(len(episodes) * fraction)))
    val = np.isin(ids, episodes[:n_val])
    return np.flatnonzero(~val), np.flatnonzero(val)
