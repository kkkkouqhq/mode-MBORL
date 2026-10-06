"""(f0) Critic Bellman consistency and one-step model error on held-out data (no simulator).

(g) showed that a FULLY DETERMINISTIC one-step model backup
    r_hat(s,a) + gamma * sum_u alpha_u(s_hat') Q(s_hat', tanh mu_u)
ranks candidates worse than Q(s,a) itself (hopper-mr: -18 normalized points, CI
[-20.6, -16.8]). With no sampling left, the gap can only come from three places:
  (i)   reward model error          r_hat vs r
  (ii)  transition model error      s_hat' vs s'
  (iii) the critic not satisfying its own Bellman equation on REAL transitions.

This script measures each of them on held-out transitions (s, a, r, s') where the
real next state is known, and compares every quantity with the scale that matters
for ranking: the across-candidate spread of Q at a state (sd_Q, from the planner's
own K mixture proposals). A term whose sd is of the order of sd_Q can scramble the
candidate ranking on its own; a term far below sd_Q cannot.

Reported per bundle (all in reward/Q units unless stated):
  Q            mean Q(s,a) on held-out data actions
  sd_Q         mean across-candidate sd of Q at a state (ranking scale)
  delta_true   Q(s,a) - [r + gamma (1-d) V(s')]       critic self-inconsistency, real s'
  delta_model  Q(s,a) - [r_hat + gamma (1-d_hat) V(s_hat')]  the (g) one-step backup
  rMAE         |r_hat - r|
  tail_shift   V(s_hat') - V(s')                      transition error seen through the critic
  false_term   model terminates where data does not (and the reverse)
with V either 'sample' (mean of Q over 32 a' ~ pi_b) or 'component_mean'
(sum_u alpha_u Q(., tanh mu_u)); s_hat' is the ensemble-mean prediction.

Reading: if sd(delta_true) >~ sd_Q, the FQE critic is not Bellman-consistent at the
resolution needed to rank candidates and the H>=1 bias is a critic problem, model or
not. If sd(delta_true) << sd_Q but sd(tail_shift) ~ sd_Q, the one-step transition
error is what moves the terminal value, i.e. a model problem. rMAE is compared with
gamma*sd_Q directly. This is an upper-bound attribution: a residual that is constant
across actions at a state would not hurt the ranking; (f) real_env_audit measures the
ranking effect itself.

Usage:
    python -m experiments.mode_probe.gates.bellman_residual \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs \
        --tasks hopper-medium-replay-v2 walker2d-medium-replay-v2 halfcheetah-medium-replay-v2 \
        --output $MBORL_DATA_ROOT/mode-probe-gates/bellman --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data import file_sha256, load_data
from ..models import termination
from ..planner import PlanConfig, proposals
from ..train import load_bundle
from .denoise import tail_value
from .diagnose import _chunks

TAILS = ('sample', 'component_mean')


@torch.no_grad()
def candidate_q_spread(behavior, critic, states, candidates, seed, chunk=256):
    out = []
    cfg = PlanConfig(candidates=candidates, particles=1, horizon=0)
    for sl in _chunks(len(states), chunk):
        s = states[sl]
        a, _, _ = proposals(behavior, s, 'mixture', cfg, seed)
        q = critic(s.repeat_interleave(candidates, 0), a.reshape(-1, a.shape[-1])).reshape(len(s), candidates)
        out.append(q.std(-1, unbiased=False))
    return torch.cat(out)


@torch.no_grad()
def residuals(behavior, dyn, critic, s, a, r, nxt, terminal, *, gamma, tail, tail_samples, seed, chunk=2048):
    acc = {k: [] for k in ('q', 'delta_true', 'delta_model', 'r_err', 'tail_shift', 'v_true', 'v_model',
                           'false_term', 'missed_term')}
    g = torch.Generator(device=s.device).manual_seed(seed)
    for sl in _chunks(len(s), chunk):
        q = critic(s[sl], a[sl])
        v_true = tail_value(critic, behavior, nxt[sl], g, tail, tail_samples)
        alive = (~terminal[sl]).float()
        y_true = r[sl] + gamma * alive * v_true
        mus, _ = dyn.predictions(s[sl], a[sl])
        mean = mus.mean(0)
        s_hat = s[sl] + mean[:, :-1]
        r_hat = mean[:, -1]
        d_hat = termination(dyn.env_key, s_hat)
        v_model = tail_value(critic, behavior, s_hat, g, tail, tail_samples)
        y_model = r_hat + gamma * (~d_hat).float() * v_model
        acc['q'].append(q)
        acc['delta_true'].append(q - y_true)
        acc['delta_model'].append(q - y_model)
        acc['r_err'].append(r_hat - r[sl])
        # A terminal row's recorded s' may be a placeholder; the backup drops it anyway.
        acc['tail_shift'].append((v_model - v_true)[~terminal[sl]])
        acc['v_true'].append(v_true)
        acc['v_model'].append(v_model)
        acc['false_term'].append((d_hat & ~terminal[sl]).float())
        acc['missed_term'].append((~d_hat & terminal[sl]).float())
    return {k: torch.cat(v) for k, v in acc.items()}


def summarize(res, sd_q, gamma):
    f = lambda x: float(x)
    sd = f(sd_q.mean())
    out = dict(
        q_mean=f(res['q'].mean()), sd_q=sd,
        delta_true_mean=f(res['delta_true'].mean()), delta_true_sd=f(res['delta_true'].std()),
        delta_model_mean=f(res['delta_model'].mean()), delta_model_sd=f(res['delta_model'].std()),
        r_mae=f(res['r_err'].abs().mean()), r_err_sd=f(res['r_err'].std()),
        tail_shift_mean=f(res['tail_shift'].mean()), tail_shift_sd=f(res['tail_shift'].std()),
        v_true_sd=f(res['v_true'].std()),
        false_termination_rate=f(res['false_term'].mean()), missed_termination_rate=f(res['missed_term'].mean()),
    )
    out['delta_true_sd_over_sd_q'] = out['delta_true_sd'] / max(sd, 1e-9)
    out['delta_model_sd_over_sd_q'] = out['delta_model_sd'] / max(sd, 1e-9)
    out['gamma_tail_shift_sd_over_sd_q'] = gamma * out['tail_shift_sd'] / max(sd, 1e-9)
    out['r_err_sd_over_sd_q'] = out['r_err_sd'] / max(sd, 1e-9)
    return out


def run_bundle(bundle_path, data_path, output, args):
    behavior, dyn, critic, ckpt = load_bundle(bundle_path, args.device)
    data, meta = load_data(data_path)
    if ckpt['data_sha256'] != file_sha256(data_path):
        raise ValueError('bundle.pt was not trained on this data.npz (sha256 mismatch).')
    gamma = float(ckpt['config'].get('gamma', .99))
    episode_ids = data['episode_ids']
    val = np.asarray(ckpt.get('validation_episode_ids', []))
    pool = np.flatnonzero(np.isin(episode_ids, val)) if len(val) else np.arange(len(episode_ids))
    # Only transitions whose recorded s' is the real next state (not a reset observation).
    pool = pool[data['dynamics_valid'][pool] | data['terminals'][pool]]
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(pool, min(len(pool), args.transitions), replace=False))
    t = lambda k, dtype=torch.float32: torch.as_tensor(data[k][pick], device=args.device, dtype=dtype)
    s, a, r, nxt = t('observations'), t('actions'), t('rewards'), t('next_observations')
    terminal = t('terminals', torch.bool)
    sd_q = candidate_q_spread(behavior, critic, s[:args.spread_states], args.candidates, args.seed)
    rows = {}
    for tail in args.tails:
        res = residuals(behavior, dyn, critic, s, a, r, nxt, terminal, gamma=gamma, tail=tail,
                        tail_samples=args.tail_samples, seed=args.seed + 1)
        rows[tail] = summarize(res, sd_q, gamma)
    report = dict(bundle=str(bundle_path), task=str(meta.get('source_env', meta.get('source_file', ''))),
                  seed=int(ckpt['config']['seed']), transitions=int(len(pick)), terminal_fraction=float(terminal.float().mean()),
                  gamma=gamma, candidates=args.candidates, tail_samples=args.tail_samples, rows=rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'bellman.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


HEADER = (f"  {'tail':<15} {'Q':>7} {'sd_Q':>6} | {'d_true':>7} {'sd':>6} {'/sdQ':>5} | {'d_model':>7} {'sd':>6} {'/sdQ':>5} | "
          f"{'rMAE':>6} {'/sdQ':>5} | {'tailshift':>9} {'sd':>6} {'g*sd/sdQ':>8} | {'falseT':>6} {'missT':>6}")


def print_table(rows, header):
    print(header)
    print(HEADER)
    for tail, r in rows.items():
        print(f"  {tail:<15} {r['q_mean']:>7.2f} {r['sd_q']:>6.2f} | {r['delta_true_mean']:>7.2f} {r['delta_true_sd']:>6.2f} "
              f"{r['delta_true_sd_over_sd_q']:>5.2f} | {r['delta_model_mean']:>7.2f} {r['delta_model_sd']:>6.2f} "
              f"{r['delta_model_sd_over_sd_q']:>5.2f} | {r['r_mae']:>6.3f} {r['r_err_sd_over_sd_q']:>5.2f} | "
              f"{r['tail_shift_mean']:>9.2f} {r['tail_shift_sd']:>6.2f} {r['gamma_tail_shift_sd_over_sd_q']:>8.2f} | "
              f"{r['false_termination_rate']:>6.3f} {r['missed_termination_rate']:>6.3f}")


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
    parser.add_argument('--transitions', type=int, default=20000, help='held-out transitions per bundle')
    parser.add_argument('--spread-states', type=int, default=1024, help='states used for the candidate Q spread')
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--tails', nargs='*', default=list(TAILS), choices=list(TAILS))
    parser.add_argument('--tail-samples', type=int, default=32)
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
        rep = run_bundle(bundle, data, out, args)
        print_table(rep['rows'], f"\n### {rep['task']} seed {rep['seed']} ({rep['transitions']} held-out transitions, "
                                 f"terminal fraction {rep['terminal_fraction']:.4f}, K={rep['candidates']})")
        reports.append(rep)
    if len(reports) > 1:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / 'all.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
        by_task = {}
        for rep in reports:
            by_task.setdefault(rep['task'], []).append(rep)
        for task, reps in by_task.items():
            merged = {}
            for tail in reps[0]['rows']:
                keys = reps[0]['rows'][tail].keys()
                merged[tail] = {k: float(np.mean([rp['rows'][tail][k] for rp in reps])) for k in keys}
            print_table(merged, f"\n=== {task}: mean over {len(reps)} seeds ===")


if __name__ == '__main__':
    main()
