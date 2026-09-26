"""Gate 2 diagnostics: is the fitted MDN's mode structure real, consistent and decision-relevant?

Reads a trained bundle.pt and the data.npz it was trained on. Nothing is trained
or modified. Four groups of numbers:

1. Per-state multimodality of the behavior MDN:
   effective number of modes exp(H(alpha(s))), share of states with >= 2 active
   components, and the dominant-component weight.
2. Component overlap: Bhattacharyya coefficient between components in pre-tanh
   action space (1 = identical Gaussians, 0 = disjoint). Heavily overlapping
   active components mean the "modes" are fitting artifacts, not behaviors.
3. Mode identity along trajectories: responsibility argmax persistence at lag 1
   and lag 10 versus the chance level implied by the marginal frequencies, and
   the mean run length. Low persistence means "commit to component u for H
   steps" is undefined for this MDN.
4. Episode-level label recovery: each episode is assigned to the component with
   the highest mean responsibility. Per-component episode counts and mean
   returns are reported; on datasets with a bimodal return distribution
   (medium-expert) the episodes are also labeled by 2-means on returns and the
   purity / NMI of the MDN partition against that label is reported.

5. k-step open-loop prediction error on held-out episodes with recorded actions
   (ensemble-mean rollout error vs. the "no change" baseline, and member error vs.
   member disagreement, all in standardized state units). error/disagreement >> 1
   means the ensemble is confidently wrong: bias a disagreement penalty cannot see.

6. Closed-loop rollouts from held-out states, same frozen ensemble, five ways of
   driving the actions: the RECORDED sequence, per-step resampling from the behavior
   mixture (what the planner's continuation does), committing at s_0 to one sampled
   or to the dominant component and sampling only from it, and the mixture-mean
   action. Reported per step: cumulative predicted termination rate (next to the
   empirical termination rate of the data over the same windows), ensemble
   disagreement of the states actually reached, and the H-step return. If the
   mixture arm terminates far more often than the recorded and committed arms
   while the recorded arm stays near the empirical rate, the H-step loss comes
   from incoherent action switching, not from the model.

Also reports the ensemble uncertainty scale (state_unc, reward_unc as used by
the planner penalty) relative to the reward scale, to calibrate the penalty sweep.

Usage (from the repository root, inside the D4RL pixi environment):
    python -m experiments.mode_probe.gates.diagnose \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs --output $MBORL_DATA_ROOT/mode-probe-gates/diagnose
    python -m experiments.mode_probe.gates.diagnose \
        --bundle runs/x/seed_0/bundle.pt --data runs/x/data.npz --output runs/x/seed_0/diagnose
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..data import file_sha256, load_data
from ..models import normal
from ..train import load_bundle


def _chunks(n, size):
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


@torch.no_grad()
def responsibilities(behavior, states, actions, chunk=8192):
    """Soft posterior p(u | s, a) under the tanh-GMM (tanh Jacobian cancels across u)."""
    out = []
    for sl in _chunks(len(states), chunk):
        alpha, mu, std = behavior.components(states[sl])
        latent = torch.atanh(actions[sl].clamp(-1 + 1e-5, 1 - 1e-5)).unsqueeze(1)
        comp = (-.5 * ((latent - mu) / std).square() - std.log()).sum(-1)
        out.append((alpha.clamp_min(1e-12).log() + comp).softmax(-1))
    return torch.cat(out)


@torch.no_grad()
def mixture_stats(behavior, states, active_threshold, chunk=8192):
    eff, n_active, dominant, overlap_w, overlap_max = [], [], [], [], []
    for sl in _chunks(len(states), chunk):
        alpha, mu, std = behavior.components(states[sl])
        var = std.square()
        entropy = -(alpha * alpha.clamp_min(1e-12).log()).sum(-1)
        eff.append(entropy.exp())
        active = alpha >= active_threshold
        n_active.append(active.sum(-1))
        dominant.append(alpha.max(-1).values)
        # Pairwise Bhattacharyya coefficient of diagonal Gaussians, all pairs i<j.
        M = alpha.shape[1]
        i, j = torch.triu_indices(M, M, offset=1, device=alpha.device)
        v_avg = .5 * (var[:, i] + var[:, j])
        db = (.125 * (mu[:, i] - mu[:, j]).square() / v_avg
              + .5 * (v_avg.log() - .5 * (var[:, i].log() + var[:, j].log()))).sum(-1)
        bc = (-db).exp()                                   # (B, pairs)
        w = alpha[:, i] * alpha[:, j]
        overlap_w.append((w * bc).sum(-1) / w.sum(-1).clamp_min(1e-12))
        both_active = active[:, i] & active[:, j]
        bc_active = torch.where(both_active, bc, torch.zeros_like(bc))
        overlap_max.append(bc_active.max(-1).values)       # 0 when < 2 active components
    cat = lambda xs: torch.cat(xs).cpu().numpy()
    return dict(eff_modes=cat(eff), n_active=cat(n_active), dominant=cat(dominant),
                overlap_weighted=cat(overlap_w), overlap_max_active=cat(overlap_max))


def persistence(labels, episode_ids, lag):
    same_episode = episode_ids[lag:] == episode_ids[:-lag]
    if not same_episode.any():
        return float('nan')
    return float((labels[lag:] == labels[:-lag])[same_episode].mean())


def chance_level(labels, modes):
    freq = np.bincount(labels, minlength=modes) / len(labels)
    return float((freq ** 2).sum())


def mean_run_length(labels, episode_ids):
    boundary = np.ones(len(labels), dtype=bool)
    boundary[1:] = (labels[1:] != labels[:-1]) | (episode_ids[1:] != episode_ids[:-1])
    return float(len(labels) / max(1, boundary.sum()))


def two_means_1d(values, iters=100):
    lo, hi = np.percentile(values, 10), np.percentile(values, 90)
    centers = np.array([lo, hi], dtype=float)
    for _ in range(iters):
        label = (np.abs(values - centers[1]) < np.abs(values - centers[0])).astype(int)
        new = np.array([values[label == k].mean() if (label == k).any() else centers[k] for k in (0, 1)])
        if np.allclose(new, centers):
            break
        centers = new
    return label, centers


def purity_and_nmi(pred, truth):
    n = len(pred)
    table = np.zeros((pred.max() + 1, truth.max() + 1))
    for p, t in zip(pred, truth):
        table[p, t] += 1
    purity = table.max(1).sum() / n
    pi, pj = table.sum(1) / n, table.sum(0) / n
    pij = table / n
    nz = pij > 0
    mi = (pij[nz] * np.log(pij[nz] / (pi[:, None] * pj[None, :])[nz])).sum()
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    denom = .5 * (h(pi) + h(pj))
    return float(purity), float(mi / denom if denom > 0 else 0.)


@torch.no_grad()
def uncertainty_scale(dyn, behavior, states, actions, generator, chunk=8192):
    s_data, r_data, s_pol, r_pol = [], [], [], []
    for sl in _chunks(len(states), chunk):
        s = states[sl]
        for a, (s_out, r_out) in ((actions[sl], (s_data, r_data)), (behavior.sample(s, generator), (s_pol, r_pol))):
            mus, _ = dyn.predictions(s, a)
            s_out.append((mus[:, :, :-1].std(0, unbiased=False) / dyn.state_std).norm(dim=-1))
            r_out.append(mus[:, :, -1].std(0, unbiased=False))
    q = lambda xs: _summ(torch.cat(xs).cpu().numpy())
    return dict(state_unc_data_actions=q(s_data), reward_unc_data_actions=q(r_data),
                state_unc_behavior_actions=q(s_pol), reward_unc_behavior_actions=q(r_pol))


def _summ(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), p50=float(np.percentile(x, 50)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)))


def window_starts(episode_ids, dynamics_valid, horizon, allowed_episodes=None):
    """Indices i such that i..i+horizon-1 lie in one episode with real next states throughout."""
    n = len(episode_ids)
    if horizon < 1 or n < horizon:
        return np.zeros(0, dtype=np.int64)
    same = episode_ids[horizon - 1:] == episode_ids[:n - horizon + 1]
    csum = np.concatenate([[0], np.cumsum(dynamics_valid.astype(np.int64))])
    all_valid = (csum[horizon:] - csum[:n - horizon + 1]) == horizon
    ok = same & all_valid
    if allowed_episodes is not None:
        ok &= np.isin(episode_ids[:n - horizon + 1], allowed_episodes)
    return np.flatnonzero(ok)


@torch.no_grad()
def open_loop_error(dyn, obs, act, nxt, rew, starts, horizon, chunk=4096):
    """k-step open-loop prediction with the RECORDED action sequence (teacher-forced actions, free-running states).

    Two rollouts per window: the ensemble-mean rollout (error) and one free-running
    rollout per member (disagreement growth). Errors are norms in standardized state
    units, the same units as the planner's state_unc, so error / disagreement says
    whether the ensemble is confidently wrong (>> 1) or calibrated (~1).
    """
    std = dyn.state_std
    M = len(dyn.members)
    errs, naives, diss, merrs, rerrs = ([] for _ in range(5))
    for sl in _chunks(len(starts), chunk):
        idx = torch.as_tensor(starts[sl], device=obs.device)
        x_mean = obs[idx].clone()
        x_mem = obs[idx].unsqueeze(0).expand(M, -1, -1).clone()
        e_k, n_k, d_k, me_k, re_k = ([] for _ in range(5))
        for k in range(horizon):
            a = act[idx + k]
            truth = nxt[idx + k]
            mus, _ = dyn.predictions(x_mean, a)
            x_mean = x_mean + mus[:, :, :-1].mean(0)
            re_k.append((mus[:, :, -1].mean(0) - rew[idx + k]).abs())
            # Free-running per-member rollouts (member m uses its own prediction chain).
            mus_m = torch.stack([dyn.members[m](torch.cat([(x_mem[m] - dyn.state_mean) / std, a], -1))[0]
                                 for m in range(M)]) * dyn.target_std + dyn.target_mean
            x_mem = x_mem + mus_m[:, :, :-1]
            e_k.append(((x_mean - truth) / std).norm(dim=-1))
            n_k.append(((obs[idx] - truth) / std).norm(dim=-1))
            d_k.append((x_mem.std(0, unbiased=False) / std).norm(dim=-1))
            me_k.append(((x_mem - truth) / std).norm(dim=-1).mean(0))
        errs.append(torch.stack(e_k)); naives.append(torch.stack(n_k)); diss.append(torch.stack(d_k))
        merrs.append(torch.stack(me_k)); rerrs.append(torch.stack(re_k))
    cat = lambda xs: torch.cat(xs, 1).cpu().numpy()
    err, naive, dis, member_err, rerr = map(cat, (errs, naives, diss, merrs, rerrs))
    finite = np.isfinite(err).all(0) & np.isfinite(member_err).all(0)
    return [dict(k=k + 1,
                 error_mean=float(err[k, finite].mean()), error_p90=float(np.percentile(err[k, finite], 90)),
                 member_error_mean=float(member_err[k, finite].mean()),
                 naive_error_mean=float(naive[k, finite].mean()),
                 error_over_naive=float(err[k, finite].mean() / max(naive[k, finite].mean(), 1e-9)),
                 disagreement_mean=float(dis[k, finite].mean()),
                 error_over_disagreement=float(member_err[k, finite].mean() / max(dis[k, finite].mean(), 1e-9)),
                 reward_mae=float(rerr[k, finite].mean()))
            for k in range(horizon)], int((~finite).sum())


CLOSED_LOOP_ARMS = ('recorded', 'mixture', 'committed', 'committed_top', 'mean_action')


def episode_ends(episode_ids):
    """For every transition index, the index of the last transition of its episode."""
    n = len(episode_ids)
    change = np.flatnonzero(episode_ids[1:] != episode_ids[:-1])
    ends = np.empty(n, dtype=np.int64)
    prev = 0
    for c in change:
        ends[prev:c + 1] = c
        prev = c + 1
    ends[prev:] = n - 1
    return ends


def closed_loop_starts(episode_ids, horizon, allowed_episodes=None):
    """All transitions usable as rollout starts, with the number of recorded steps available (<= horizon).

    Unlike window_starts this keeps windows that run into an episode end, so real
    terminations are inside the window set and the empirical termination rate is
    meaningful. Windows cut short by the episode end are censored: the recorded arm
    freezes there and the empirical count treats the missing steps as no termination.
    """
    n = len(episode_ids)
    ok = np.ones(n, dtype=bool)
    if allowed_episodes is not None:
        ok &= np.isin(episode_ids, allowed_episodes)
    idx = np.flatnonzero(ok)
    avail = np.minimum(horizon, episode_ends(episode_ids)[idx] - idx + 1)
    return idx, avail


@torch.no_grad()
def closed_loop_rollouts(dyn, behavior, obs, act, rew, terminals, starts, avail, horizon, seed,
                         repeats=4, chunk=2048):
    """H-step stochastic model rollouts (dyn.step, one fixed member per particle as in the planner).

    All arms share start states, member assignment and seed. A particle that the
    model terminates is frozen, stops accumulating reward and is counted as done from
    that step on. `recorded` particles are additionally frozen once the recorded
    trajectory ends (censoring identical to the empirical rate).
    """
    M = len(dyn.members)
    H = horizon
    done_cnt = {arm: np.zeros(H) for arm in CLOSED_LOOP_ARMS}
    unc_sum = {arm: np.zeros(H) for arm in CLOSED_LOOP_ARMS}
    unc_cnt = {arm: np.zeros(H) for arm in CLOSED_LOOP_ARMS}
    ret_sum = {arm: 0. for arm in CLOSED_LOOP_ARMS}
    switch_sum = {arm: 0. for arm in CLOSED_LOOP_ARMS}   # argmax-responsibility changes between consecutive actions
    switch_cnt = {arm: 0. for arm in CLOSED_LOOP_ARMS}
    emp_done = np.zeros(H)
    emp_ret = 0.
    total = 0
    ends_t = None
    for sl in _chunks(len(starts), chunk):
        s0 = torch.as_tensor(starts[sl], device=obs.device)
        L0 = torch.as_tensor(avail[sl], device=obs.device)
        # Empirical reference on the same windows (a terminal can only sit at the episode end).
        term_at = terminals[s0 + L0 - 1]
        for k in range(H):
            emp_done[k] += float((term_at & (L0 - 1 <= k)).sum())
            emp_ret += float(torch.where(k < L0, rew[(s0 + k).clamp_max(len(rew) - 1)], 0.).sum())
        total += len(s0)

        idx = s0.repeat_interleave(repeats)
        L = L0.repeat_interleave(repeats)
        n = len(idx)
        rows = torch.arange(n, device=obs.device)
        for arm in CLOSED_LOOP_ARMS:
            g = torch.Generator(device=obs.device).manual_seed(seed)
            member_ids = torch.randint(M, (n,), device=obs.device, generator=g)
            x = obs[idx].clone()
            alive = torch.ones(n, dtype=torch.bool, device=obs.device)
            ret = torch.zeros(n, device=obs.device)
            prev_label = prev_active = None
            if arm.startswith('committed'):
                alpha0, _, _ = behavior.components(x)
                u = alpha0.argmax(-1) if arm == 'committed_top' else torch.multinomial(alpha0, 1, generator=g).squeeze(-1)
            for k in range(H):
                if arm == 'recorded':
                    a = act[(idx + k).clamp_max(len(act) - 1)]
                    active = alive & (k < L)
                else:
                    active = alive
                    if arm == 'mixture':
                        a = behavior.sample(x, g)
                    else:
                        alpha, mu, std = behavior.components(x)
                        if arm == 'mean_action':
                            a = torch.tanh((alpha[:, :, None] * mu).sum(1))
                        else:
                            a = torch.tanh(mu[rows, u] + std[rows, u] * normal((n, behavior.action_dim), x, g))
                label = responsibilities(behavior, x, a).argmax(-1)
                if prev_label is not None:
                    both = active & prev_active
                    switch_sum[arm] += float((label != prev_label)[both].sum())
                    switch_cnt[arm] += float(both.sum())
                prev_label, prev_active = label, active
                nxt, r, done, state_unc, _ = dyn.step(x, a, g, member_ids)
                finite_unc = torch.isfinite(state_unc) & active
                unc_sum[arm][k] += float(state_unc[finite_unc].sum())
                unc_cnt[arm][k] += float(finite_unc.sum())
                ret += torch.where(active, torch.nan_to_num(r, nan=0.), 0.)
                alive = alive & ~(active & done)
                x = torch.where((active & ~done)[:, None], nxt, x)
                done_cnt[arm][k] += float((~alive).sum()) / repeats
            ret_sum[arm] += float(ret.sum()) / repeats
    arms = {arm: dict(termination_by_step=(done_cnt[arm] / total).tolist(),
                      disagreement_by_step=(unc_sum[arm] / np.maximum(unc_cnt[arm], 1)).tolist(),
                      return_mean=ret_sum[arm] / total,
                      component_switch_rate=(switch_sum[arm] / switch_cnt[arm]) if switch_cnt[arm] else None)
            for arm in CLOSED_LOOP_ARMS}
    empirical = dict(termination_by_step=(emp_done / total).tolist(), return_mean=emp_ret / total)
    return arms, empirical


def diagnose(bundle_path, data_path, output, *, device='cpu', max_states=200000, active_threshold=.01,
             label_by_return=None, seed=0, open_loop_horizon=5, open_loop_windows=8192,
             closed_loop_horizon=5, closed_loop_windows=4096, closed_loop_repeats=4):
    behavior, dyn, critic, ckpt = load_bundle(bundle_path, device)
    data, meta = load_data(data_path)
    if ckpt['data_sha256'] != file_sha256(data_path):
        raise ValueError('bundle.pt was not trained on this data.npz (sha256 mismatch).')
    modes = behavior.modes
    obs = torch.as_tensor(data['observations'], device=device)
    act = torch.as_tensor(data['actions'], device=device)
    episode_ids = data['episode_ids']
    n = len(obs)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, min(n, max_states), replace=False))
    sub_t = torch.as_tensor(sub, device=device)

    # 1 + 2: per-state mixture structure on a state subsample.
    mix = mixture_stats(behavior, obs[sub_t], active_threshold)

    # 3: responsibilities on ALL transitions (needed for trajectory order).
    resp = responsibilities(behavior, obs, act)
    hard = resp.argmax(-1).cpu().numpy()
    freq = np.bincount(hard, minlength=modes) / n

    # 4: episode-level partition.
    uniq, inverse = np.unique(episode_ids, return_inverse=True)
    n_ep = len(uniq)
    ep_resp = np.zeros((n_ep, modes))
    np.add.at(ep_resp, inverse, resp.cpu().numpy())
    ep_count = np.bincount(inverse, minlength=n_ep)
    ep_resp /= ep_count[:, None]
    ep_label = ep_resp.argmax(-1)
    ep_return = np.zeros(n_ep)
    np.add.at(ep_return, inverse, data['rewards'])
    components = []
    for u in range(modes):
        sel = ep_label == u
        components.append(dict(component=u, transition_share=float(freq[u]), episodes=int(sel.sum()),
                               mean_episode_return=float(ep_return[sel].mean()) if sel.any() else None,
                               std_episode_return=float(ep_return[sel].std()) if sel.sum() > 1 else None))
    task = str(meta.get('source_env', meta.get('source_file', '')))
    if label_by_return is None:
        label_by_return = 'medium-expert' in task
    recovery = None
    if label_by_return:
        truth, centers = two_means_1d(ep_return)
        purity, nmi = purity_and_nmi(ep_label, truth)
        # Best achievable purity of a 2-way partition is 1; majority class is the trivial baseline.
        recovery = dict(return_centers=centers.tolist(), high_return_share=float(truth.mean()),
                        majority_baseline_purity=float(max(truth.mean(), 1 - truth.mean())),
                        mdn_partition_purity=purity, mdn_partition_nmi=nmi,
                        per_component_high_return_share=[
                            float(truth[ep_label == u].mean()) if (ep_label == u).any() else None for u in range(modes)])

    g = torch.Generator(device=device).manual_seed(seed)
    unc = uncertainty_scale(dyn, behavior, obs[sub_t], act[sub_t], g)

    # 5: k-step open-loop error on HELD-OUT episodes with recorded actions (model bias, no simulator needed).
    val_episodes = np.asarray(ckpt.get('validation_episode_ids', []))
    starts = np.zeros(0, dtype=np.int64)
    if open_loop_horizon > 0:
        starts = window_starts(episode_ids, data['dynamics_valid'], open_loop_horizon,
                               val_episodes if len(val_episodes) else None)
    open_loop = None
    if len(starts):
        starts = np.sort(rng.choice(starts, min(len(starts), open_loop_windows), replace=False))
        per_k, dropped = open_loop_error(dyn, obs, act, torch.as_tensor(data['next_observations'], device=device),
                                         torch.as_tensor(data['rewards'], device=device), starts, open_loop_horizon)
        open_loop = dict(horizon=open_loop_horizon, windows=int(len(starts)), nonfinite_windows_dropped=dropped,
                         held_out_episodes=int(len(val_episodes)), per_step=per_k)

    # 6: closed-loop rollouts from held-out states under five action-driving rules.
    closed_loop = None
    if closed_loop_horizon > 0:
        cl_starts, cl_avail = closed_loop_starts(episode_ids, closed_loop_horizon,
                                                val_episodes if len(val_episodes) else None)
        if len(cl_starts):
            pick = np.sort(rng.choice(len(cl_starts), min(len(cl_starts), closed_loop_windows), replace=False))
            arms, empirical = closed_loop_rollouts(
                dyn, behavior, obs, act, torch.as_tensor(data['rewards'], device=device),
                torch.as_tensor(data['terminals'], device=device), cl_starts[pick], cl_avail[pick],
                closed_loop_horizon, seed, repeats=closed_loop_repeats)
            closed_loop = dict(horizon=closed_loop_horizon, windows=int(len(pick)), repeats=closed_loop_repeats,
                               held_out_episodes=int(len(val_episodes)),
                               censored_windows=int((cl_avail[pick] < closed_loop_horizon).sum()),
                               empirical=empirical, arms=arms)

    report = dict(
        bundle=str(bundle_path), data=str(data_path), task=task, seed=int(ckpt['config']['seed']), modes=modes,
        transitions=int(n), episodes=int(n_ep), states_subsampled=int(len(sub)), active_threshold=active_threshold,
        multimodality=dict(
            effective_modes=_summ(mix['eff_modes']),
            share_states_ge2_active=float((mix['n_active'] >= 2).mean()),
            share_states_ge2_active_at_0p1=None,  # filled below
            dominant_weight=_summ(mix['dominant'])),
        overlap=dict(
            weighted_pairwise_bhattacharyya=_summ(mix['overlap_weighted']),
            max_bhattacharyya_among_active_pairs=_summ(mix['overlap_max_active']),
            share_states_with_active_pair_bc_gt_0p5=float((mix['overlap_max_active'] > .5).mean())),
        persistence=dict(
            marginal_component_frequency=freq.tolist(),
            lag1=persistence(hard, episode_ids, 1), lag10=persistence(hard, episode_ids, 10),
            chance=chance_level(hard, modes), mean_run_length=mean_run_length(hard, episode_ids),
            mean_max_responsibility=float(resp.max(-1).values.mean())),
        episode_partition=components,
        label_recovery=recovery,
        uncertainty=dict(**unc, reward_abs_mean=float(np.abs(data['rewards']).mean()),
                         reward_std=float(data['rewards'].std())),
        open_loop=open_loop,
        closed_loop=closed_loop,
    )
    # A second, stricter activity threshold to show sensitivity.
    with torch.no_grad():
        strict = mixture_stats(behavior, obs[sub_t], .1)
    report['multimodality']['share_states_ge2_active_at_0p1'] = float((strict['n_active'] >= 2).mean())

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'diagnose.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def print_report(r):
    m, o, p, u = r['multimodality'], r['overlap'], r['persistence'], r['uncertainty']
    print(f"\n### {r['task']} seed {r['seed']}  ({r['transitions']} transitions, {r['episodes']} episodes, M={r['modes']})")
    print(f"  effective modes exp(H(alpha)): mean {m['effective_modes']['mean']:.2f}  p50 {m['effective_modes']['p50']:.2f}  p90 {m['effective_modes']['p90']:.2f}")
    print(f"  states with >=2 active comps : {m['share_states_ge2_active']:.1%} (alpha>={r['active_threshold']}),  "
          f"{m['share_states_ge2_active_at_0p1']:.1%} (alpha>=0.1);  dominant weight mean {m['dominant_weight']['mean']:.2f}")
    print(f"  Bhattacharyya overlap        : weighted mean {o['weighted_pairwise_bhattacharyya']['mean']:.2f};  "
          f"max among active pairs mean {o['max_bhattacharyya_among_active_pairs']['mean']:.2f};  "
          f"states with an active pair BC>0.5: {o['share_states_with_active_pair_bc_gt_0p5']:.1%}")
    print(f"  responsibility persistence   : lag1 {p['lag1']:.3f}  lag10 {p['lag10']:.3f}  chance {p['chance']:.3f}  "
          f"mean run length {p['mean_run_length']:.1f} steps;  mean max-responsibility {p['mean_max_responsibility']:.2f}")
    print(f"  component share (transitions): " + " ".join(f"{f:.2f}" for f in p['marginal_component_frequency']))
    print("  episode partition            : " + "; ".join(
        f"u{c['component']}: {c['episodes']} ep, return {c['mean_episode_return']:.0f}" if c['mean_episode_return'] is not None
        else f"u{c['component']}: 0 ep" for c in r['episode_partition']))
    if r['label_recovery']:
        lr = r['label_recovery']
        print(f"  medium/expert recovery       : return centers {lr['return_centers'][0]:.0f} / {lr['return_centers'][1]:.0f}, "
              f"high-return share {lr['high_return_share']:.2f};  MDN partition purity {lr['mdn_partition_purity']:.3f} "
              f"(majority baseline {lr['majority_baseline_purity']:.3f}), NMI {lr['mdn_partition_nmi']:.3f}")
        print(f"    high-return share per component: " + " ".join(
            f"{x:.2f}" if x is not None else "-" for x in lr['per_component_high_return_share']))
    sd, sp = u['state_unc_data_actions'], u['state_unc_behavior_actions']
    print(f"  uncertainty scale            : state_unc mean {sd['mean']:.3f} (data a) / {sp['mean']:.3f} (behavior a), p90 {sd['p90']:.3f};  "
          f"reward_unc mean {u['reward_unc_data_actions']['mean']:.3f};  |r| mean {u['reward_abs_mean']:.3f}")
    print(f"    => state_penalty=1 removes ~{sd['mean'] / max(u['reward_abs_mean'], 1e-9):.1%} of mean |reward| per step on data actions")
    if r['open_loop']:
        ol = r['open_loop']
        print(f"  open-loop error (held-out, {ol['windows']} windows, standardized-state norm; naive = predict no change):")
        print(f"    {'k':>2} {'error':>7} {'p90':>7} {'naive':>7} {'err/naive':>9} {'disagree':>8} {'err/dis':>7} {'reward MAE':>10}")
        for s in ol['per_step']:
            print(f"    {s['k']:>2} {s['error_mean']:>7.3f} {s['error_p90']:>7.3f} {s['naive_error_mean']:>7.3f} "
                  f"{s['error_over_naive']:>9.2f} {s['disagreement_mean']:>8.3f} {s['error_over_disagreement']:>7.1f} {s['reward_mae']:>10.3f}")
    if r['closed_loop']:
        cl = r['closed_loop']
        H = cl['horizon']
        print(f"  closed-loop rollouts (held-out, {cl['windows']} starts x {cl['repeats']} particles, "
              f"{cl['censored_windows']} windows shorter than H={H}):")
        print(f"    {'arm':<14} " + " ".join(f"{'term@' + str(k + 1):>7}" for k in range(H))
              + f" {'dis@1':>6} {'dis@' + str(H):>6} {'switch':>6} {'return':>8}")
        emp = cl['empirical']
        print(f"    {'data':<14} " + " ".join(f"{t:>7.3f}" for t in emp['termination_by_step'])
              + f" {'-':>6} {'-':>6} {'-':>6} {emp['return_mean']:>8.2f}")
        for arm in CLOSED_LOOP_ARMS:
            a = cl['arms'][arm]
            sw = f"{a['component_switch_rate']:>6.2f}" if a['component_switch_rate'] is not None else f"{'-':>6}"
            print(f"    {arm:<14} " + " ".join(f"{t:>7.3f}" for t in a['termination_by_step'])
                  + f" {a['disagreement_by_step'][0]:>6.3f} {a['disagreement_by_step'][-1]:>6.3f} {sw} {a['return_mean']:>8.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    single = parser.add_argument_group('single bundle')
    single.add_argument('--bundle')
    single.add_argument('--data')
    batch = parser.add_argument_group('batch over run_all_d4rl.sh output')
    batch.add_argument('--runs-root', help='<root>/<task>/data.npz and <root>/<task>/seed_<k>/bundle.pt')
    batch.add_argument('--tasks', nargs='*', default=None)
    batch.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-states', type=int, default=200000)
    parser.add_argument('--active-threshold', type=float, default=.01,
                        help='alpha threshold for an "active" component (planner default min_mode_weight)')
    parser.add_argument('--label-by-return', action='store_true',
                        help='force the 2-means return labeling (default: only for *medium-expert* tasks)')
    parser.add_argument('--open-loop-horizon', type=int, default=5, help='k-step open-loop error horizon (0 disables)')
    parser.add_argument('--open-loop-windows', type=int, default=8192, help='held-out windows sampled per bundle')
    parser.add_argument('--closed-loop-horizon', type=int, default=5, help='closed-loop rollout horizon (0 disables)')
    parser.add_argument('--closed-loop-windows', type=int, default=4096, help='held-out start states per bundle')
    parser.add_argument('--closed-loop-repeats', type=int, default=4, help='stochastic particles per start state')
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    jobs = []
    if args.bundle:
        if not args.data:
            parser.error('--bundle requires --data')
        jobs.append((Path(args.bundle), Path(args.data), Path(args.output)))
    elif args.runs_root:
        root = Path(args.runs_root)
        tasks = args.tasks or sorted(p.name for p in root.iterdir() if (p / 'data.npz').exists())
        for task in tasks:
            for bundle in sorted((root / task).glob('seed_*/bundle.pt')):
                seed = int(bundle.parent.name.split('_')[1])
                if args.seeds is not None and seed not in args.seeds:
                    continue
                jobs.append((bundle, root / task / 'data.npz', Path(args.output) / task / bundle.parent.name))
    else:
        parser.error('give --bundle/--data or --runs-root')

    reports = []
    for bundle, data, out in jobs:
        r = diagnose(bundle, data, out, device=args.device, max_states=args.max_states,
                     active_threshold=args.active_threshold, label_by_return=args.label_by_return or None,
                     open_loop_horizon=args.open_loop_horizon, open_loop_windows=args.open_loop_windows,
                     closed_loop_horizon=args.closed_loop_horizon, closed_loop_windows=args.closed_loop_windows,
                     closed_loop_repeats=args.closed_loop_repeats)
        print_report(r)
        reports.append(r)

    if len(reports) > 1:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / 'all.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
        print("\n=== mean over seeds ===")
        print(f"{'task':<30} {'eff.modes':>9} {'>=2act':>7} {'BC(w)':>6} {'BCmax':>6} {'lag1':>6} {'chance':>7} {'run':>6} {'purity':>7} {'NMI':>6} {'unc/|r|':>8}")
        by_task = {}
        for r in reports:
            by_task.setdefault(r['task'], []).append(r)
        for task, rs in by_task.items():
            avg = lambda f: np.mean([f(r) for r in rs])
            lr = [r['label_recovery'] for r in rs if r['label_recovery']]
            print(f"{task:<30} {avg(lambda r: r['multimodality']['effective_modes']['mean']):>9.2f} "
                  f"{avg(lambda r: r['multimodality']['share_states_ge2_active']):>7.1%} "
                  f"{avg(lambda r: r['overlap']['weighted_pairwise_bhattacharyya']['mean']):>6.2f} "
                  f"{avg(lambda r: r['overlap']['max_bhattacharyya_among_active_pairs']['mean']):>6.2f} "
                  f"{avg(lambda r: r['persistence']['lag1']):>6.3f} {avg(lambda r: r['persistence']['chance']):>7.3f} "
                  f"{avg(lambda r: r['persistence']['mean_run_length']):>6.1f} "
                  + (f"{np.mean([x['mdn_partition_purity'] for x in lr]):>7.3f} {np.mean([x['mdn_partition_nmi'] for x in lr]):>6.3f} "
                     if lr else f"{'-':>7} {'-':>6} ")
                  + f"{avg(lambda r: r['uncertainty']['state_unc_data_actions']['mean'] / max(r['uncertainty']['reward_abs_mean'], 1e-9)):>8.2f}")

        if all(r['open_loop'] for r in reports):
            H = reports[0]['open_loop']['horizon']
            print(f"\n=== open-loop model error on held-out episodes, mean over seeds (standardized-state norm) ===")
            print(f"{'task':<30} {'err@1':>7} {'err@' + str(H):>7} {'naive@' + str(H):>8} {'err/naive@' + str(H):>12} {'dis@' + str(H):>7} {'err/dis@' + str(H):>10} {'rMAE@1':>7}")
            for task, rs in by_task.items():
                first = lambda r: r['open_loop']['per_step'][0]
                last = lambda r: r['open_loop']['per_step'][-1]
                avg = lambda f: np.mean([f(r) for r in rs])
                print(f"{task:<30} {avg(lambda r: first(r)['error_mean']):>7.3f} {avg(lambda r: last(r)['error_mean']):>7.3f} "
                      f"{avg(lambda r: last(r)['naive_error_mean']):>8.3f} {avg(lambda r: last(r)['error_over_naive']):>12.2f} "
                      f"{avg(lambda r: last(r)['disagreement_mean']):>7.3f} {avg(lambda r: last(r)['error_over_disagreement']):>10.1f} "
                      f"{avg(lambda r: first(r)['reward_mae']):>7.3f}")

        if all(r['closed_loop'] for r in reports):
            H = reports[0]['closed_loop']['horizon']
            print(f"\n=== closed-loop rollouts from held-out states, mean over seeds: cumulative termination rate by step {H} ===")
            cols = ['data'] + list(CLOSED_LOOP_ARMS)
            print(f"{'task':<30} " + " ".join(f"{c:>13}" for c in cols))
            for task, rs in by_task.items():
                avg = lambda f: np.mean([f(r) for r in rs])
                term = [avg(lambda r: r['closed_loop']['empirical']['termination_by_step'][-1])] + \
                       [avg(lambda r, a=a: r['closed_loop']['arms'][a]['termination_by_step'][-1]) for a in CLOSED_LOOP_ARMS]
                print(f"{task:<30} " + " ".join(f"{t:>13.3f}" for t in term))
            print(f"\n=== closed-loop {H}-step return (dead particles stop accumulating) / final-step disagreement / component switch rate ===")
            print(f"{'task':<30} " + " ".join(f"{c:>21}" for c in cols))
            for task, rs in by_task.items():
                avg = lambda f: np.mean([f(r) for r in rs])
                cells = [f"{avg(lambda r: r['closed_loop']['empirical']['return_mean']):>8.2f} {'-':>5} {'-':>5}"]
                for a in CLOSED_LOOP_ARMS:
                    sw = [r['closed_loop']['arms'][a]['component_switch_rate'] for r in rs]
                    sw = np.mean([x for x in sw if x is not None]) if any(x is not None for x in sw) else float('nan')
                    cells.append(f"{avg(lambda r, a=a: r['closed_loop']['arms'][a]['return_mean']):>8.2f} "
                                 f"{avg(lambda r, a=a: r['closed_loop']['arms'][a]['disagreement_by_step'][-1]):>5.3f} {sw:>5.2f}")
                print(f"{task:<30} " + " ".join(f"{c:>21}" for c in cells))


if __name__ == '__main__':
    main()
