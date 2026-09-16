from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import code_sha256
from .planner import Planner, rank_diagnostic
from .toy import OracleDynamics, ToyEnv


class D4RLEnv:
    """Legacy Gym adapter, imported only when a real D4RL evaluation is requested."""
    def __init__(self, env_id):
        try:
            import gym
            import d4rl  # noqa: F401 -- environment registration
        except ImportError as e:
            raise RuntimeError('D4RL evaluation needs a compatible Gym/D4RL/MuJoCo installation. '
                               'Toy tests and --raw HDF5 import do not need it.') from e
        self.env = gym.make(env_id)
        self.action_low, self.action_high = self.env.action_space.low, self.env.action_space.high
        self.max_steps = self.env.spec.max_episode_steps
        if self.max_steps is None:
            raise ValueError('Evaluation environment has no declared episode limit.')

    def reset(self, seed):
        try:
            result = self.env.reset(seed=seed)
        except TypeError:
            self.env.seed(seed)
            result = self.env.reset()
        return np.asarray(result[0] if isinstance(result, tuple) else result, np.float32)

    def step(self, action):
        physical = self.action_low + (np.asarray(action) + 1) * .5 * (self.action_high - self.action_low)
        result = self.env.step(np.clip(physical, self.action_low, self.action_high))
        if len(result) == 5:
            obs, r, terminal, timeout, info = result
        else:
            obs, r, done, info = result
            timeout = bool(info.get('TimeLimit.truncated', False))
            terminal = bool(done and not timeout)
        return np.asarray(obs, np.float32), float(r), bool(terminal), bool(timeout), info

    def normalized_score(self, ret):
        return float(self.env.get_normalized_score(ret) * 100)

    def close(self):
        self.env.close()


def cohort_id(checkpoint, env_id, cfg, no_tail, evaluation_seed):
    training = {k: v for k, v in checkpoint['config'].items() if k != 'seed'}
    planning = {k: v for k, v in asdict(cfg).items() if k != 'horizon'}
    identity = dict(training=training, planning=planning, data_sha256=checkpoint['data_sha256'],
                    training_code_sha256=checkpoint.get('code_sha256', 'unrecorded'),
                    evaluation_code_sha256=code_sha256(),
                    env_id=env_id, no_tail=no_tail, evaluation_seed=evaluation_seed)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    return digest, identity


def evaluate_bundle(bundle, output, *, env_id, configs, methods, model_names,
                    episodes=20, evaluation_seed=10000, no_tail=False, diagnostic_states=0,
                    reference_particles=128):
    behavior, learned, critic, checkpoint = bundle
    if episodes < 1 or diagnostic_states < 0 or reference_particles < 1:
        raise ValueError('Invalid evaluation sizes.')
    env_key = checkpoint['architecture']['env_key']
    if env_id == 'toy':
        if env_key != 'toy':
            raise ValueError('Checkpoint environment mismatch.')
        env = ToyEnv()
    else:
        if env_key not in env_id:
            raise ValueError('Checkpoint and evaluation environment key differ.')
        if set(model_names) != {'learned'} or diagnostic_states:
            raise ValueError('Oracle dynamics/ranking diagnostics are only implemented for toy.')
        env = D4RLEnv(env_id)
        if not (np.allclose(env.action_low, checkpoint['action_low']) and
                np.allclose(env.action_high, checkpoint['action_high'])):
            env.close()
            raise ValueError('Dataset and evaluation action bounds differ.')
    device = learned.state_mean.device
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    episode_path, diagnostic_path = output / 'episodes.jsonl', output / 'decisions.jsonl'
    if episode_path.exists() or diagnostic_path.exists():
        if hasattr(env, 'close'):
            env.close()
        raise FileExistsError(f'{output} already contains evaluation results; use a new output directory.')
    seed = checkpoint['config']['seed']
    try:
        with episode_path.open('w', encoding='utf-8') as f, diagnostic_path.open('w', encoding='utf-8') as df:
            for cfg in configs:
                if cfg.gamma != checkpoint['config']['gamma']:
                    raise ValueError('Planner discount must match the critic training discount.')
                if no_tail and cfg.horizon == 0:
                    raise ValueError('--no-tail cannot be combined with H=0.')
                cohort, identity = cohort_id(checkpoint, env_id, cfg, no_tail, evaluation_seed)
                # H=0 does not use dynamics. Report it once as a critic control,
                # rather than duplicating identical 'oracle' and 'learned' runs.
                effective_names = model_names[:1] if cfg.horizon == 0 else model_names
                for name in effective_names:
                    if name not in ('oracle', 'learned'):
                        raise ValueError(name)
                    dynamics = OracleDynamics() if name == 'oracle' else learned
                    planner = Planner(behavior, dynamics, None if no_tail else critic, cfg)
                    model_label = 'critic' if cfg.horizon == 0 else name
                    common = dict(cohort=cohort, identity=identity, env=env_id, model=model_label,
                                  horizon=cfg.horizon, seed=seed)
                    for method in methods:
                        returns = []
                        for ep in range(episodes):
                            obs = env.reset(evaluation_seed + ep)
                            ret, elapsed = 0., 0.
                            budget = dict(transition_calls=0, first_action_q_calls=0, tail_q_calls=0)
                            success = None
                            for t in range(env.max_steps):
                                # Paired across methods/models; eval RNG is independent of training RNG.
                                plan_seed = evaluation_seed * 100003 + seed * 10000019 + ep * 1009 + t * 7
                                start = time.perf_counter()
                                action, info = planner.decide(torch.as_tensor(obs[None], device=device), method, plan_seed)
                                action_np = action[0].cpu().numpy()
                                elapsed += time.perf_counter() - start
                                obs, reward, terminal, timeout, env_info = env.step(action_np)
                                ret += reward
                                for key in budget:
                                    budget[key] += info['budget'][key]
                                if env_id == 'toy':
                                    success = bool(env_info['success'])
                                if terminal or timeout:
                                    break
                            row = {**common, 'method': method, 'episode': ep,
                                   'evaluation_seed': evaluation_seed + ep, 'return': ret,
                                   'normalized_score': env.normalized_score(ret) if hasattr(env, 'normalized_score') else None,
                                   'success': success, 'steps': t + 1, 'planning_seconds': elapsed, **budget}
                            f.write(json.dumps(row, allow_nan=False) + '\n')
                            f.flush()
                            returns.append(ret)
                        print(f'{model_label} H={cfg.horizon} {method}: mean return {np.mean(returns):.3f}', flush=True)
                        if diagnostic_states and cfg.horizon > 0:
                            rng = np.random.default_rng(evaluation_seed + 993)
                            # Real, task-valid reset roots shared by all methods, never model-generated OOD roots.
                            roots = np.column_stack([rng.uniform(-.08, .08, diagnostic_states), np.zeros(diagnostic_states)]).astype(np.float32)
                            states = torch.as_tensor(roots, device=device)
                            diagnostics = rank_diagnostic(states, planner, method,
                                                          evaluation_seed + seed * 10000019 + 1297,
                                                          reference_particles)
                            for i, metrics in enumerate(diagnostics):
                                df.write(json.dumps({**common, 'method': method, 'root': i,
                                                     'reference_particles': reference_particles,
                                                     **metrics}, allow_nan=False) + '\n')
    finally:
        if hasattr(env, 'close'):
            env.close()
    return episode_path
