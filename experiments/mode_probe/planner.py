"""Equal-budget ablations. All rollouts use the SAME frozen continuation policy.

No commitment to a component ID across states; no actor distillation. Grouped
methods change the first-step decision operator, not the dynamics or critic.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch

from .models import normal, value


METHODS = ('unimodal_action', 'mixture_action', 'stratified_action', 'mode_average', 'mode_lcb')


@dataclass
class PlanConfig:
    candidates: int = 16
    particles: int = 4
    horizon: int = 3
    gamma: float = .99
    tail_samples: int = 4
    min_mode_weight: float = .01
    state_penalty: float = 0.
    reward_penalty: float = 0.
    lcb_coef: float = 1.

    def validate(self, modes):
        if self.candidates < modes or self.particles < 1 or self.horizon < 0 or self.tail_samples < 1:
            raise ValueError('Need candidates >= modes, particles/tail_samples >= 1, horizon >= 0.')
        if not 0 <= self.min_mode_weight < 1 or not 0 < self.gamma < 1:
            raise ValueError('Invalid mixture threshold or discount.')
        if min(self.state_penalty, self.reward_penalty, self.lcb_coef) < 0:
            raise ValueError('Penalty coefficients must be nonnegative.')


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(int(seed))


@torch.no_grad()
def proposals(behavior, states, family, cfg, seed):
    alpha, mu, std = behavior.components(states)
    B, M, A = mu.shape
    cfg.validate(M)
    g = generator(states.device, seed)
    active = alpha >= cfg.min_mode_weight
    active.scatter_(1, alpha.argmax(-1, keepdim=True), True)
    weights = alpha * active
    weights = weights / weights.sum(-1, keepdim=True)
    if family == 'unimodal':
        # Moment matching in pre-tanh space. This is a distribution-family
        # control, not an equal-distribution test of mode labels.
        mean = (weights[:, :, None] * mu).sum(1)
        variance = (weights[:, :, None] * (std.square() + mu.square())).sum(1) - mean.square()
        a = torch.tanh(mean[:, None] + variance.clamp_min(1e-8).sqrt()[:, None]
                       * normal((B, cfg.candidates, A), states, g))
        ids = torch.full((B, cfg.candidates), -1, device=states.device, dtype=torch.long)
    else:
        if family == 'mixture':
            ids = torch.multinomial(weights, cfg.candidates, replacement=True, generator=g)
        elif family == 'stratified':
            rows = []
            for mask in active:
                modes = torch.nonzero(mask).squeeze(-1)
                # Rotate the extra slots, rather than always favoring component 0.
                order = modes[torch.randperm(len(modes), device=states.device, generator=g)]
                rows.append(order[torch.arange(cfg.candidates, device=states.device) % len(order)])
            ids = torch.stack(rows)
        else:
            raise ValueError(f'Unknown proposal family {family}')
        row = torch.arange(B, device=states.device)[:, None]
        a = torch.tanh(mu[row, ids] + std[row, ids] * normal((B, cfg.candidates, A), states, g))
    return a, ids, active


@torch.no_grad()
def score_candidates(states, actions, dynamics, behavior, critic, cfg, seed):
    B, K, A = actions.shape
    P = cfg.particles
    g = generator(states.device, seed)
    x = states[:, None, None, :].expand(B, K, P, -1).reshape(B * K * P, -1).clone()
    first = actions[:, :, None, :].expand(B, K, P, A).reshape(-1, A)
    if cfg.horizon == 0:
        # Exact repeated Q calls; no fabricated reduction in critic uncertainty.
        scores = critic(x, first).reshape(B, K, P)
        return scores, {'transition_calls': 0, 'first_action_q_calls': B * K * P,
                        'tail_q_calls': 0}
    member_ids = None
    if hasattr(dynamics, 'members'):
        # Each particle holds its epistemic hypothesis across the full rollout.
        member_ids = torch.randint(len(dynamics.members), (len(x),), device=x.device, generator=g)
    total, alive = x.new_zeros(len(x)), torch.ones(len(x), device=x.device, dtype=torch.bool)
    for t in range(cfg.horizon):
        a = first if t == 0 else behavior.sample(x, g)
        nxt, reward, done, state_unc, reward_unc = dynamics.step(x, a, g, member_ids)
        finite = torch.isfinite(nxt).all(-1) & torch.isfinite(reward) & torch.isfinite(state_unc) & torch.isfinite(reward_unc)
        if not finite[alive].all():
            raise FloatingPointError('Nonfinite active model rollout; inspect the checkpoint.')
        penalized = reward - cfg.state_penalty * state_unc - cfg.reward_penalty * reward_unc
        total += cfg.gamma ** t * torch.where(alive, penalized, 0.)
        alive = alive & ~done
        x = torch.where(alive[:, None], nxt, x)
    if critic is not None:
        tail = value(critic, behavior, x, g, cfg.tail_samples)
        if not torch.isfinite(tail[alive]).all():
            raise FloatingPointError('Nonfinite terminal value.')
        total += cfg.gamma ** cfg.horizon * torch.where(alive, tail, 0.)
    return total.reshape(B, K, P), {
        # Count allocated calls, including masked/dead trajectories, so all arms
        # have exactly equal inference budgets even if they terminate differently.
        'transition_calls': B * K * P * cfg.horizon,
        'first_action_q_calls': 0,
        'tail_q_calls': B * K * P * cfg.tail_samples if critic is not None else 0,
    }


def group_scores(scores, ids, modes):
    B = len(ids)
    means = scores.new_full((B, modes), -torch.inf)
    ses = scores.new_zeros((B, modes))
    counts = torch.zeros((B, modes), dtype=torch.long, device=scores.device)
    # Compute MC uncertainty across FIRST ACTIONS, after averaging transition
    # particles. Treating all K*P values as iid would understate this uncertainty.
    action_scores = scores.mean(-1)
    for b in range(B):
        for u in range(modes):
            values = action_scores[b, ids[b] == u]
            counts[b, u] = len(values)
            if len(values):
                means[b, u] = values.mean()
                # A one-action group cannot estimate a standard error.
                ses[b, u] = values.std(unbiased=True) / len(values) ** .5 if len(values) > 1 else torch.inf
    return means, ses, counts


class Planner:
    def __init__(self, behavior, dynamics, critic, cfg):
        cfg.validate(behavior.modes)
        if cfg.horizon == 0 and critic is None:
            raise ValueError('H=0 needs a critic.')
        self.behavior, self.dynamics, self.critic, self.cfg = behavior, dynamics, critic, cfg

    @torch.no_grad()
    def decide(self, states, method, seed):
        if method not in METHODS:
            raise ValueError(method)
        family = {'unimodal_action': 'unimodal', 'mixture_action': 'mixture'}.get(method, 'stratified')
        actions, ids, active = proposals(self.behavior, states, family, self.cfg, seed)
        scores, budget = score_candidates(states, actions, self.dynamics, self.behavior,
                                          self.critic, self.cfg, seed + 1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite candidate score.')
        row = torch.arange(len(states), device=states.device)
        selected = None
        if method.startswith('mode_'):
            means, ses, counts = group_scores(scores, ids, self.behavior.modes)
            if method == 'mode_lcb':
                if (counts[active] < 2).any():
                    raise ValueError('mode_lcb needs >= 2 first actions per active mode; increase candidates.')
                decision_scores = means if self.cfg.lcb_coef == 0 else means - self.cfg.lcb_coef * ses
            else:
                decision_scores = means
            selected = decision_scores.argmax(-1)
            _, mu, std = self.behavior.components(states)
            g = generator(states.device, seed + 2)
            # Execute an INDEPENDENT draw from the selected mode. Selecting the
            # best particle here would change the mode-expectation policy again.
            action = torch.tanh(mu[row, selected] + std[row, selected]
                                * normal((len(states), self.behavior.action_dim), states, g))
        else:
            selected_action = scores.mean(-1).argmax(-1)
            action = actions[row, selected_action]
        return action, dict(actions=actions, ids=ids, active=active, scores=scores,
                            selected_mode=selected, budget=budget)


@torch.no_grad()
def rank_diagnostic(states, planner, method, seed, reference_particles=128):
    """Toy only: regret in a fixed, finite candidate set under TRUE transitions.

    The reference uses the same H, continuation and terminal critic; it is NOT
    Q* or the true infinite-horizon deployed-policy value. No reference values
    are returned to the controller or used for training/hyperparameter selection.
    """
    from .toy import OracleDynamics
    if planner.cfg.horizon == 0:
        raise ValueError('H=0 uses the same critic on both sides; an oracle ranking audit would be vacuous.')
    _, info = planner.decide(states, method, seed)
    reference_cfg = PlanConfig(**{**asdict(planner.cfg), 'particles': reference_particles,
                                 'state_penalty': 0., 'reward_penalty': 0.})
    ref, _ = score_candidates(states, info['actions'], OracleDynamics(), planner.behavior,
                              planner.critic, reference_cfg, seed + 1000003)
    if method.startswith('mode_'):
        target, _, _ = group_scores(ref, info['ids'], planner.behavior.modes)
        idx = info['selected_mode']
        kind = 'mode'
    else:
        target = ref.mean(-1)
        idx = info['scores'].mean(-1).argmax(-1)
        kind = 'action'
    chosen = target.gather(1, idx[:, None]).squeeze(1)
    regret = (target.max(-1).values - chosen).clamp_min(0)
    covered = torch.stack([(info['ids'] == u).any(-1) for u in range(planner.behavior.modes)], -1)
    missed = (info['active'] & ~covered).sum(-1)
    return [dict(objective=kind, reference_candidate_regret=float(regret[i]),
                 reference_choice_correct=bool(regret[i] < 1e-5),
                 missed_active_modes=int(missed[i]) if kind != 'action' or method != 'unimodal_action' else None)
            for i in range(len(states))]
