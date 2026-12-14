"""BC control: run the learned behavior MDN itself in the real environment.

Every H >= 1 planner arm proposes candidates from this MDN; if the candidate scores
carried no information, the planner would be exactly this policy. The planner's
PlanConfig forbids candidates < modes, so the single-candidate case cannot be run
through `evaluate`; this script samples the MDN directly, with the same episode
reset seeds as `evaluate` (evaluation_seed + episode) so episodes pair with the
planner arms.

Policies:
  sample        a ~ pi_b(a | s)                       (what a noise-only planner would do)
  mean          a = tanh(sum_u alpha_u mu_u)           (deterministic mixture mean)
  top_component a = tanh(mu_{argmax alpha})            (deterministic dominant mode)

Writes <output>/<task>/seed_k/episodes.jsonl in the same row format as evaluate
(method = 'bc_<policy>', horizon = -1, model = 'behavior') plus a printed table.

Usage (inside the D4RL pixi environment):
    python -m experiments.mode_probe.gates.bc_control \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks hopper-medium-replay-v2 \
        --output $MBORL_DATA_ROOT/mode-probe-gates/bc-control --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..evaluate import D4RLEnv
from ..train import load_bundle

POLICIES = ('sample', 'mean', 'top_component')


@torch.no_grad()
def act(behavior, obs, policy, g):
    s = obs[None]
    if policy == 'sample':
        return behavior.sample(s, g)[0]
    alpha, mu, _ = behavior.components(s)
    if policy == 'mean':
        return torch.tanh((alpha[:, :, None] * mu).sum(1))[0]
    if policy == 'top_component':
        return torch.tanh(mu[0, alpha[0].argmax()])
    raise ValueError(policy)


def run_bundle(bundle_path, env_id, output, *, policies, episodes, evaluation_seed, device):
    behavior, _, _, ckpt = load_bundle(bundle_path, device)
    if ckpt['architecture']['env_key'] not in env_id:
        raise ValueError('Checkpoint and evaluation environment key differ.')
    env = D4RLEnv(env_id)
    if not (np.allclose(env.action_low, ckpt['action_low']) and np.allclose(env.action_high, ckpt['action_high'])):
        env.close()
        raise ValueError('Dataset and evaluation action bounds differ.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'episodes.jsonl'
    if path.exists():
        env.close()
        raise FileExistsError(f'{path} exists; use a new output directory.')
    seed = ckpt['config']['seed']
    summary = {}
    try:
        with path.open('w', encoding='utf-8') as f:
            for policy in policies:
                scores, lengths = [], []
                for ep in range(episodes):
                    obs = env.reset(evaluation_seed + ep)
                    g = torch.Generator(device=device).manual_seed(evaluation_seed * 100003 + seed * 10000019 + ep * 1009)
                    ret = 0.
                    for t in range(env.max_steps):
                        a = act(behavior, torch.as_tensor(obs, device=device), policy, g)
                        obs, r, terminal, timeout, _ = env.step(a.cpu().numpy())
                        ret += r
                        if terminal or timeout:
                            break
                    score = env.normalized_score(ret)
                    f.write(json.dumps({'cohort': 'bc-control', 'env': env_id, 'model': 'behavior', 'horizon': -1,
                                        'seed': seed, 'method': f'bc_{policy}', 'episode': ep,
                                        'evaluation_seed': evaluation_seed + ep, 'return': ret,
                                        'normalized_score': score, 'success': None, 'steps': t + 1}) + '\n')
                    f.flush()
                    scores.append(score)
                    lengths.append(t + 1)
                summary[policy] = dict(mean_normalized_score=float(np.mean(scores)), std=float(np.std(scores)),
                                       mean_steps=float(np.mean(lengths)))
                print(f'{env_id} seed {seed} bc_{policy}: normalized {np.mean(scores):.1f} +- {np.std(scores):.1f}, '
                      f'mean steps {np.mean(lengths):.0f}', flush=True)
    finally:
        env.close()
    (output / 'summary.json').write_text(json.dumps(dict(env=env_id, seed=seed, episodes=episodes, **summary), indent=2))
    return dict(env=env_id, seed=seed, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle')
    parser.add_argument('--env', help='D4RL env id for --bundle')
    parser.add_argument('--runs-root', help='<root>/<task>/seed_<k>/bundle.pt; task dir name is the env id')
    parser.add_argument('--tasks', nargs='*', default=None)
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--policies', nargs='*', default=list(POLICIES), choices=list(POLICIES))
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--evaluation-seed', type=int, default=10000)
    parser.add_argument('--collect', action='store_true',
                        help='only aggregate existing <output>/<task>/seed_*/summary.json (e.g. after per-task runs)')
    args = parser.parse_args()

    if args.collect:
        results = []
        for path in sorted(Path(args.output).glob('*/seed_*/summary.json')):
            s = json.loads(path.read_text())
            results.append(dict(env=s['env'], seed=s['seed'], **{p: s[p] for p in args.policies if p in s}))
        if not results:
            parser.error(f'no */seed_*/summary.json under {args.output}')
        print_summary(results, args.policies, Path(args.output))
        return

    jobs = []
    if args.bundle:
        if not args.env:
            parser.error('--bundle requires --env')
        jobs.append((Path(args.bundle), args.env, Path(args.output)))
    elif args.runs_root:
        root = Path(args.runs_root)
        tasks = args.tasks or sorted(p.name for p in root.iterdir() if (p / 'data.npz').exists())
        for task in tasks:
            for bundle in sorted((root / task).glob('seed_*/bundle.pt')):
                seed = int(bundle.parent.name.split('_')[1])
                if args.seeds is not None and seed not in args.seeds:
                    continue
                jobs.append((bundle, task, Path(args.output) / task / bundle.parent.name))
    else:
        parser.error('give --bundle/--env or --runs-root')

    results = [run_bundle(b, env, out, policies=args.policies, episodes=args.eval_episodes,
                          evaluation_seed=args.evaluation_seed, device=args.device) for b, env, out in jobs]
    if len(results) > 1:
        print_summary(results, args.policies, Path(args.output))


def print_summary(results, policies, output):
    by_task = {}
    for r in results:
        by_task.setdefault(r['env'], []).append(r)
    # Per-task processes must not overwrite each other's aggregate.
    name = 'all.json' if len(by_task) > 1 else f'all_{next(iter(by_task))}.json'
    output.mkdir(parents=True, exist_ok=True)
    (output / name).write_text(json.dumps(results, indent=2))
    print(f"\n=== BC control, mean of seed means (normalized score) ===")
    print(f"{'task':<30} " + " ".join(f"{'bc_' + p:>16}" for p in policies) + f" {'steps(sample)':>13} {'seeds':>5}")
    for task, rs in by_task.items():
        print(f"{task:<30} " + " ".join(f"{np.mean([r[p]['mean_normalized_score'] for r in rs]):>16.1f}" for p in policies)
              + f" {np.mean([r['sample']['mean_steps'] for r in rs]) if 'sample' in policies else float('nan'):>13.0f} {len(rs):>5}")


if __name__ == '__main__':
    main()
