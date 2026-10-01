"""(e) Denoising sweep for the H-step candidate score.

Diagnostic (d) showed that the H-step score is dominated by the terminal term and
that its candidate ranking is mostly Monte Carlo noise at the planner's budget
(replicate Spearman ~0.05 at P=4). This script re-scores the planner's own mixture
candidates at held-out states with variants of the scorer that remove one noise
source at a time, and reports for each variant and particle count:

  rho(rep)    rank agreement between two independent replicates (1 = noise-free)
  rho(Q,H)    rank agreement with the H=0 critic score
  align       rho(Q,H) / sqrt(rho(rep)): agreement of the SYSTEMATIC part with Q
  Qrank       normalized rank of the H-step argmax under Q (0 best, 0.5 random)
  sd_H        across-candidate sd of the H-step score (reward units)

Recipes (knobs: transition, crn, tail):
  transition  sample        member Gaussian sample per particle (planner default)
              member_mean   member mean, no aleatoric noise (epistemic kept)
              ensemble_mean mean over members, no noise at all
  crn         common random numbers: every candidate reuses the same member ids and
              noise draws for particle p (ranking noise cancels, means do not change)
  tail        sample         mean of Q(s_H, a') over tail_samples a' ~ pi_b (default)
              mean_action    Q(s_H, tanh(sum alpha mu))           deterministic
              component_mean sum_u alpha_u Q(s_H, tanh mu_u)      deterministic

The 'baseline' recipe reproduces planner.score_candidates exactly (same seed, same
numbers). Nothing in experiments/mode_probe/*.py is modified.

Usage:
    python -m experiments.mode_probe.gates.denoise \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks hopper-medium-replay-v2 \
        --output $MBORL_DATA_ROOT/mode-probe-gates/denoise --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data import file_sha256, load_data
from ..models import normal, termination
from ..planner import PlanConfig, proposals
from ..train import load_bundle
from .diagnose import _chunks, _normalized_rank_of_chosen, _normalized_regret_of_chosen, spearman_rows


RECIPES = {
    # name: (transition, crn, tail, tail_samples)
    'baseline':            ('sample',        False, 'sample',         4),
    'tail32':              ('sample',        False, 'sample',         32),
    'crn':                 ('sample',        True,  'sample',         4),
    'member_mean':         ('member_mean',   False, 'sample',         4),
    'ensemble_mean':       ('ensemble_mean', False, 'sample',         4),
    'tail_component_mean': ('sample',        False, 'component_mean', 4),
    'crn+member_mean+t32': ('member_mean',   True,  'sample',         32),
    'ens_mean+comp_tail':  ('ensemble_mean', False, 'component_mean', 4),
    'ens_mean+comp_tail+crn': ('ensemble_mean', True, 'component_mean', 4),
}


@torch.no_grad()
def tail_value(critic, behavior, x, g, kind, samples):
    if critic is None:
        return x.new_zeros(len(x))
    if kind == 'sample':
        rep = x.repeat_interleave(samples, 0)
        return critic(rep, behavior.sample(rep, g)).reshape(len(x), samples).mean(-1)
    alpha, mu, _ = behavior.components(x)
    if kind == 'mean_action':
        return critic(x, torch.tanh((alpha[:, :, None] * mu).sum(1)))
    if kind == 'component_mean':
        M = mu.shape[1]
        q = torch.stack([critic(x, torch.tanh(mu[:, u])) for u in range(M)], -1)
        return (alpha * q).sum(-1)
    raise ValueError(kind)


@torch.no_grad()
def rollout_scores(x0, first, dyn, behavior, critic, g, *, horizon, gamma, transition, tail, tail_samples):
    """Same control flow and generator consumption as planner.score_candidates (for transition='sample')."""
    N = len(x0)
    M = len(dyn.members)
    rows = torch.arange(N, device=x0.device)
    member_ids = torch.randint(M, (N,), device=x0.device, generator=g)
    x = x0.clone()
    total = x0.new_zeros(N)
    alive = torch.ones(N, dtype=torch.bool, device=x0.device)
    for t in range(horizon):
        a = first if t == 0 else behavior.sample(x, g)
        mus, stds = dyn.predictions(x, a)
        if transition == 'sample':
            sample = mus[member_ids, rows] + stds[member_ids, rows] * normal(mus.shape[1:], x, g)
        elif transition == 'member_mean':
            sample = mus[member_ids, rows]
        elif transition == 'ensemble_mean':
            sample = mus.mean(0)
        else:
            raise ValueError(transition)
        nxt = x + sample[:, :-1]
        reward = sample[:, -1]
        done = termination(dyn.env_key, nxt)
        finite = torch.isfinite(nxt).all(-1) & torch.isfinite(reward)
        if not finite[alive].all():
            raise FloatingPointError('Nonfinite active model rollout.')
        total += gamma ** t * torch.where(alive, reward, 0.)
        alive = alive & ~done
        x = torch.where(alive[:, None], nxt, x)
    v = tail_value(critic, behavior, x, g, tail, tail_samples)
    if not torch.isfinite(v[alive]).all():
        raise FloatingPointError('Nonfinite terminal value.')
    return total + gamma ** horizon * torch.where(alive, v, 0.)


@torch.no_grad()
def score_recipe(states, actions, dyn, behavior, critic, recipe, *, horizon, particles, gamma, seed, reduce=True):
    """Candidate scores (B, K) averaged over particles, or (B, K, P) with reduce=False."""
    transition, crn, tail, tail_samples = recipe
    B, K, A = actions.shape
    P = particles
    kw = dict(horizon=horizon, gamma=gamma, transition=transition, tail=tail, tail_samples=tail_samples)
    if crn:
        out = []
        x0 = states.repeat_interleave(P, 0)
        for k in range(K):
            g = torch.Generator(device=states.device).manual_seed(seed)
            first = actions[:, k].repeat_interleave(P, 0)
            out.append(rollout_scores(x0, first, dyn, behavior, critic, g, **kw).reshape(B, P))
        scores = torch.stack(out, 1)
    else:
        g = torch.Generator(device=states.device).manual_seed(seed)
        x0 = states[:, None, None, :].expand(B, K, P, -1).reshape(B * K * P, -1)
        first = actions[:, :, None, :].expand(B, K, P, A).reshape(-1, A)
        scores = rollout_scores(x0, first, dyn, behavior, critic, g, **kw).reshape(B, K, P)
    return scores.mean(-1) if reduce else scores


@torch.no_grad()
def sweep(behavior, dyn, critic, states, *, recipes, particles_list, horizons, candidates, gamma, seed, chunk=32):
    acc = {}
    dropped = 0
    for sl in _chunks(len(states), chunk):
        s = states[sl]
        B = len(s)
        cfg0 = PlanConfig(candidates=candidates, particles=1, horizon=0, gamma=gamma)
        actions, _, _ = proposals(behavior, s, 'mixture', cfg0, seed)
        q = critic(s.repeat_interleave(candidates, 0), actions.reshape(B * candidates, -1)).reshape(B, candidates)
        try:
            chunk_res = {}
            for name in recipes:
                for P in particles_list:
                    for H in horizons:
                        a = score_recipe(s, actions, dyn, behavior, critic, RECIPES[name],
                                         horizon=H, particles=P, gamma=gamma, seed=seed + 1)
                        b = score_recipe(s, actions, dyn, behavior, critic, RECIPES[name],
                                         horizon=H, particles=P, gamma=gamma, seed=seed + 1000003)
                        chunk_res[(name, P, H)] = (a, b)
        except FloatingPointError:
            dropped += B
            continue
        for key, (a, b) in chunk_res.items():
            d = acc.setdefault(key, dict(rep=[], qh=[], rank=[], regret=[], sd=[], agree=[]))
            d['rep'].append(spearman_rows(a, b))
            d['qh'].append(.5 * (spearman_rows(q, a) + spearman_rows(q, b)))
            d['rank'].append(.5 * (_normalized_rank_of_chosen(q, a.argmax(-1)) + _normalized_rank_of_chosen(q, b.argmax(-1))))
            d['regret'].append(.5 * (_normalized_regret_of_chosen(q, a.argmax(-1)) + _normalized_regret_of_chosen(q, b.argmax(-1))))
            d['sd'].append(.5 * (a.std(-1, unbiased=False) + b.std(-1, unbiased=False)))
            d['agree'].append((a.argmax(-1) == b.argmax(-1)).float())
    m = lambda xs: float(torch.cat(xs).mean())
    rows = []
    for (name, P, H), d in acc.items():
        rep, qh = m(d['rep']), m(d['qh'])
        rows.append(dict(recipe=name, particles=P, horizon=H, spearman_replicates=rep, argmax_agreement=m(d['agree']),
                         spearman_q=qh, systematic_alignment=qh / max(rep, 1e-6) ** .5 if rep > 0 else None,
                         chosen_q_rank=m(d['rank']), chosen_q_regret=m(d['regret']), score_sd=m(d['sd'])))
    return rows, dropped


def run_bundle(bundle_path, data_path, output, args):
    behavior, dyn, critic, ckpt = load_bundle(bundle_path, args.device)
    data, meta = load_data(data_path)
    if ckpt['data_sha256'] != file_sha256(data_path):
        raise ValueError('bundle.pt was not trained on this data.npz (sha256 mismatch).')
    episode_ids = data['episode_ids']
    val = np.asarray(ckpt.get('validation_episode_ids', []))
    pool = np.flatnonzero(np.isin(episode_ids, val)) if len(val) else np.arange(len(episode_ids))
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(pool, min(len(pool), args.states), replace=False))
    states = torch.as_tensor(data['observations'][pick], device=args.device)
    rows, dropped = sweep(behavior, dyn, critic, states, recipes=args.recipes, particles_list=args.particles,
                          horizons=args.horizons, candidates=args.candidates,
                          gamma=float(ckpt['config'].get('gamma', .99)), seed=args.seed)
    report = dict(bundle=str(bundle_path), task=str(meta.get('source_env', meta.get('source_file', ''))),
                  seed=int(ckpt['config']['seed']), states=int(len(pick)), nonfinite_states_dropped=dropped,
                  candidates=args.candidates, rows=rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'denoise.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def print_table(rows, header):
    print(header)
    print(f"  {'recipe':<24} {'P':>3} {'H':>2} {'rho(rep)':>8} {'argmax=':>7} {'rho(Q,H)':>8} {'align':>6} {'Qrank':>6} {'Qregret':>7} {'sd_H':>7}")
    for r in rows:
        al = f"{r['systematic_alignment']:>6.2f}" if r['systematic_alignment'] is not None else f"{'-':>6}"
        print(f"  {r['recipe']:<24} {r['particles']:>3} {r['horizon']:>2} {r['spearman_replicates']:>8.3f} {r['argmax_agreement']:>7.1%} "
              f"{r['spearman_q']:>8.3f} {al} {r['chosen_q_rank']:>6.3f} {r['chosen_q_regret']:>7.3f} {r['score_sd']:>7.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle')
    parser.add_argument('--data')
    parser.add_argument('--runs-root')
    parser.add_argument('--tasks', nargs='*', default=None)
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--states', type=int, default=128, help='held-out states per bundle')
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--particles', nargs='*', type=int, default=[4, 16, 64])
    parser.add_argument('--horizons', nargs='*', type=int, default=[5])
    parser.add_argument('--recipes', nargs='*', default=list(RECIPES), choices=list(RECIPES))
    args = parser.parse_args()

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
        r = run_bundle(bundle, data, out, args)
        print_table(r['rows'], f"\n### {r['task']} seed {r['seed']} ({r['states']} held-out states, K={r['candidates']}, "
                                f"{r['nonfinite_states_dropped']} dropped)")
        reports.append(r)

    if len(reports) > 1:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / 'all.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
        by_task = {}
        for r in reports:
            by_task.setdefault(r['task'], []).append(r)
        keys = ('spearman_replicates', 'argmax_agreement', 'spearman_q', 'chosen_q_rank', 'chosen_q_regret', 'score_sd')
        for task, rs in by_task.items():
            merged = []
            for i, row in enumerate(rs[0]['rows']):
                avg = {k: float(np.mean([r['rows'][i][k] for r in rs])) for k in keys}
                rep, qh = avg['spearman_replicates'], avg['spearman_q']
                merged.append(dict(recipe=row['recipe'], particles=row['particles'], horizon=row['horizon'], **avg,
                                   systematic_alignment=qh / rep ** .5 if rep > 0 else None))
            print_table(merged, f"\n=== {task}: mean over {len(rs)} seeds ===")


if __name__ == '__main__':
    main()
