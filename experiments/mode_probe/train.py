"""Shared MDN, bootstrap ensemble and fitted evaluation of the frozen MDN policy."""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import platform

import numpy as np
import torch
from torch.nn import functional as F

from .data import code_sha256, episode_split, file_sha256, load_data
from .models import Behavior, Critic, Ensemble, value
from .planner import generator
from .toy import RouteBehavior


@dataclass
class TrainConfig:
    seed: int = 0
    split_seed: int = 2026
    modes: int = 5
    hidden: int = 256
    members: int = 5
    batch_size: int = 256
    behavior_steps: int = 5000
    dynamics_steps: int = 10000
    critic_steps: int = 20000
    lr: float = .0003
    gamma: float = .99
    device: str = 'cpu'
    behavior: str = 'learned'
    right_probability: float = .1


def architecture(data, train, cfg, env_key):
    obs, act = data['observations'], data['actions']
    valid_train = train[data['dynamics_valid'][train]]
    if len(valid_train) < 2:
        raise ValueError('At least two valid delta targets required.')
    delta = data['next_observations'][valid_train] - obs[valid_train]
    target_mean = np.r_[delta.mean(0), data['rewards'][train].mean()]
    target_std = np.r_[delta.std(0).clip(.001), max(.001, data['rewards'][train].std())]
    return dict(state_dim=obs.shape[1], action_dim=act.shape[1], modes=cfg.modes,
                hidden=cfg.hidden, members=cfg.members, mean=obs[train].mean(0).tolist(),
                std=obs[train].std(0).clip(.001).tolist(), target_mean=target_mean.tolist(),
                target_std=target_std.tolist(), env_key=env_key)


def make_models(a, cfg):
    mdn = Behavior(a['state_dim'], a['action_dim'], a['modes'], a['hidden'], a['mean'], a['std'])
    critic = Critic(a['state_dim'], a['action_dim'], a['hidden'], a['mean'], a['std'])
    dyn = Ensemble(a['state_dim'], a['action_dim'], a['hidden'], a['members'], a['mean'],
                   a['std'], a['target_mean'], a['target_std'], a['env_key'])
    for model in (mdn, critic, dyn):
        model.to(cfg.device)
    if cfg.behavior == 'oracle':
        if a['env_key'] != 'toy' or a['modes'] != 2:
            raise ValueError('Analytic behavior only exists for the two-mode toy.')
        mdn = RouteBehavior(cfg.right_probability).to(cfg.device)
    return mdn, dyn, critic


def finite_step(loss, optimizer, params):
    if not torch.isfinite(loss):
        raise FloatingPointError('Training loss became nonfinite.')
    optimizer.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 10.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Gradient became nonfinite.')
    optimizer.step()


def train_bundle(data_path, output, env_key, cfg):
    if min(cfg.modes, cfg.hidden, cfg.members, cfg.batch_size, cfg.behavior_steps,
           cfg.dynamics_steps, cfg.critic_steps) < 1 or cfg.lr <= 0 or not 0 < cfg.gamma < 1:
        raise ValueError('Training sizes and learning rate must be positive; gamma in (0,1).')
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    data, metadata = load_data(data_path)
    train, val = episode_split(data['episode_ids'], cfg.split_seed)
    a = architecture(data, train, cfg, env_key)
    behavior, dyn, critic = make_models(a, cfg)
    device = torch.device(cfg.device)
    tensors = {k: torch.as_tensor(data[k], device=device) for k in
               ('observations', 'actions', 'rewards', 'next_observations', 'terminals', 'dynamics_valid')}
    s, act, r, nxt = (tensors[k] for k in ('observations', 'actions', 'rewards', 'next_observations'))
    train_idx = torch.as_tensor(train, device=device)
    # A deterministic subset of HELD-OUT episodes, used for checkpoint selection.
    rng = np.random.default_rng(cfg.split_seed)
    val_idx = torch.as_tensor(rng.choice(val, min(len(val), 2048), replace=False), device=device)
    g = generator(device, cfg.seed + 11)
    sample = lambda: train_idx[torch.randint(len(train_idx), (cfg.batch_size,), device=device, generator=g)]
    metrics = []
    if cfg.behavior == 'learned':
        optimizer = torch.optim.Adam(behavior.parameters(), lr=cfg.lr)
        best_loss, best = float('inf'), None
        interval = max(1, cfg.behavior_steps // 10)
        for step in range(1, cfg.behavior_steps + 1):
            idx = sample()
            loss = -behavior.log_prob(s[idx], act[idx]).mean()
            finite_step(loss, optimizer, behavior.parameters())
            if step % interval == 0 or step == cfg.behavior_steps:
                with torch.no_grad():
                    val_loss = float(-behavior.log_prob(s[val_idx], act[val_idx]).mean())
                metrics.append(dict(stage='behavior', step=step, validation_nll=val_loss))
                if val_loss < best_loss:
                    best_loss, best = val_loss, copy.deepcopy(behavior.state_dict())
        behavior.load_state_dict(best)
    behavior.eval()
    for p in behavior.parameters():
        p.requires_grad_(False)
    print(f'seed {cfg.seed}: behavior ready', flush=True)
    targets = (torch.cat([nxt - s, r[:, None]], -1) - dyn.target_mean) / dyn.target_std
    masks = torch.ones_like(targets)
    masks[:, :-1] *= tensors['dynamics_valid'][:, None]
    inputs = torch.cat([(s - dyn.state_mean) / dyn.state_std, act], -1)

    def model_loss(member, idx):
        mu, logvar = member(inputs[idx])
        nll = .5 * ((mu - targets[idx]).square() * (-logvar).exp() + logvar)
        return (nll * masks[idx]).sum() / masks[idx].sum()

    optimizers = [torch.optim.Adam(m.parameters(), lr=cfg.lr) for m in dyn.members]
    # Each member gets its OWN FIXED bootstrap dataset, not merely a different minibatch.
    boots = [train_idx[torch.randint(len(train_idx), (len(train_idx),), device=device, generator=g)] for _ in dyn.members]
    best_losses, best_states = [float('inf')] * cfg.members, [None] * cfg.members
    interval = max(1, cfg.dynamics_steps // 10)
    for step in range(1, cfg.dynamics_steps + 1):
        for j, (member, optimizer) in enumerate(zip(dyn.members, optimizers)):
            idx = boots[j][torch.randint(len(train_idx), (cfg.batch_size,), device=device, generator=g)]
            finite_step(model_loss(member, idx), optimizer, member.parameters())
        if step % interval == 0 or step == cfg.dynamics_steps:
            with torch.no_grad():
                losses = [float(model_loss(m, val_idx)) for m in dyn.members]
            metrics.append(dict(stage='dynamics', step=step, validation_nll=losses))
            for j, loss in enumerate(losses):
                if loss < best_losses[j]:
                    best_losses[j], best_states[j] = loss, copy.deepcopy(dyn.members[j].state_dict())
    for m, state in zip(dyn.members, best_states):
        m.load_state_dict(state)
    dyn.eval()
    print(f'seed {cfg.seed}: dynamics ready', flush=True)
    target = copy.deepcopy(critic).eval()
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
    interval = max(1, cfg.critic_steps // 10)
    for step in range(1, cfg.critic_steps + 1):
        idx = sample()
        with torch.no_grad():
            continuation = value(target, behavior, nxt[idx], g, samples=4)
            td = r[idx] + cfg.gamma * (~tensors['terminals'][idx]) * continuation
        loss = F.mse_loss(critic(s[idx], act[idx]), td)
        finite_step(loss, optimizer, critic.parameters())
        with torch.no_grad():
            for p, q in zip(critic.parameters(), target.parameters()):
                q.lerp_(p, .005)
        if step % interval == 0 or step == cfg.critic_steps:
            metrics.append(dict(stage='critic', step=step, train_td_mse=float(loss.detach())))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(schema=1, architecture=a, config=asdict(cfg), data_sha256=file_sha256(data_path),
                      code_sha256=code_sha256(), runtime=dict(python=platform.python_version(),
                      torch=str(torch.__version__), numpy=str(np.__version__), platform=platform.platform()),
                      data_metadata=metadata, action_low=data['action_low'].tolist(), action_high=data['action_high'].tolist(),
                      validation_episode_ids=np.unique(data['episode_ids'][val]).tolist(),
                      behavior=behavior.state_dict(), dynamics=dyn.state_dict(), critic=critic.state_dict())
    torch.save(checkpoint, output)
    output.with_suffix('.training.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(f'seed {cfg.seed}: saved {output}', flush=True)
    return load_bundle(output, cfg.device)


def load_bundle(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt['schema'] != 1:
        raise ValueError('Unsupported checkpoint schema.')
    cfg = TrainConfig(**{**ckpt['config'], 'device': device})
    behavior, dyn, critic = make_models(ckpt['architecture'], cfg)
    for model, key in ((behavior, 'behavior'), (dyn, 'dynamics'), (critic, 'critic')):
        model.load_state_dict(ckpt[key])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return behavior, dyn, critic, ckpt
