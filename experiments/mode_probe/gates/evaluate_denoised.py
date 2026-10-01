"""(g) Run the planner in the real environment with a denoised candidate scorer.

(e) showed which scorer recipes make the H-step candidate ranking reproducible at
the planner's budget. This wrapper swaps `planner.score_candidates` for a recipe
from denoise.py at import time (monkeypatch; experiments/mode_probe/*.py is not
modified) and runs the ordinary `evaluate_bundle`, so episodes pair exactly with the
original evaluation (same evaluation seeds, same candidates, same H=0 control).
The cohort id is extended with the recipe and particle count so results can never
be confused with the original scorer's.

Afterwards (or with --summarize-only) it prints, per recipe / P / task / horizon,
the mean normalized score and the paired difference to the ORIGINAL H=0 control
found under --control-root/<task>/seed_k/evaluation/episodes.jsonl, next to the
original scorer's score at the same horizon and the BC control if --bc-root is given.

Usage (inside the D4RL pixi environment):
    CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.evaluate_denoised \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks hopper-medium-replay-v2 \
        --seeds 0 1 2 --recipes crn ens_mean+comp_tail+crn --particles 4 16 --horizons 1 5 \
        --output $MBORL_DATA_ROOT/mode-probe-gates/denoised-eval --device cuda
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .. import evaluate as evaluate_module
from .. import planner as planner_module
from ..planner import PlanConfig
from ..summarize import confidence_interval
from ..train import load_bundle
from .denoise import RECIPES, score_recipe

_original_score_candidates = planner_module.score_candidates
_original_cohort_id = evaluate_module.cohort_id


def install_recipe(name):
    """Route planner.score_candidates through the recipe for H > 0; H = 0 stays the exact critic call."""
    recipe = RECIPES[name]
    transition, crn, tail, tail_samples = recipe

    @torch.no_grad()
    def patched(states, actions, dynamics, behavior, critic, cfg, seed):
        if cfg.horizon == 0 or not hasattr(dynamics, 'members'):
            return _original_score_candidates(states, actions, dynamics, behavior, critic, cfg, seed)
        if cfg.state_penalty or cfg.reward_penalty:
            raise ValueError('Denoised recipes do not implement uncertainty penalties.')
        B, K, _ = actions.shape
        scores = score_recipe(states, actions, dynamics, behavior, critic, recipe, horizon=cfg.horizon,
                              particles=cfg.particles, gamma=cfg.gamma, seed=seed, reduce=False)
        tail_calls = 0 if critic is None else B * K * cfg.particles * (tail_samples if tail == 'sample' else behavior.modes)
        return scores, {'transition_calls': B * K * cfg.particles * cfg.horizon,
                        'first_action_q_calls': 0, 'tail_q_calls': tail_calls}

    def cohort_id(checkpoint, env_id, cfg, no_tail, evaluation_seed):
        digest, identity = _original_cohort_id(checkpoint, env_id, cfg, no_tail, evaluation_seed)
        identity = {**identity, 'scorer': dict(recipe=name, transition=transition, crn=crn, tail=tail,
                                                tail_samples=tail_samples, particles=cfg.particles)}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        return digest, identity

    planner_module.score_candidates = patched
    evaluate_module.cohort_id = cohort_id


def uninstall():
    planner_module.score_candidates = _original_score_candidates
    evaluate_module.cohort_id = _original_cohort_id


def run_dir(output, recipe, particles, task, seed):
    return Path(output) / f'{recipe}_p{particles}' / task / f'seed_{seed}'


def run(args):
    root = Path(args.runs_root)
    tasks = args.tasks or sorted(p.name for p in root.iterdir() if (p / 'data.npz').exists())
    for recipe in args.recipes:
        install_recipe(recipe)
        try:
            for P in args.particles:
                configs = [PlanConfig(candidates=args.candidates, particles=P, horizon=h, gamma=args.gamma,
                                      tail_samples=args.tail_samples) for h in args.horizons]
                for task in tasks:
                    for bundle in sorted((root / task).glob('seed_*/bundle.pt')):
                        seed = int(bundle.parent.name.split('_')[1])
                        if args.seeds is not None and seed not in args.seeds:
                            continue
                        out = run_dir(args.output, recipe, P, task, seed)
                        if (out / 'episodes.jsonl').exists():
                            print(f'>>> {out} exists, skipping', flush=True)
                            continue
                        print(f'>>> {recipe} P={P} {task} seed {seed}', flush=True)
                        b = load_bundle(bundle, args.device)
                        try:
                            evaluate_module.evaluate_bundle(
                                b, out, env_id=task, configs=configs, methods=args.methods, model_names=['learned'],
                                episodes=args.eval_episodes, evaluation_seed=args.evaluation_seed, no_tail=args.no_tail)
                        except Exception:
                            # Partial episodes.jsonl must never be summarized or resumed.
                            if out.exists():
                                out.rename(out.with_name(out.name + '.failed'))
                            raise
        finally:
            uninstall()


def load_rows(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def seed_means(rows, horizon, method, model=None):
    per = defaultdict(list)
    for r in rows:
        if r['horizon'] == horizon and r['method'] == method and (model is None or r['model'] == model):
            # D4RL rows carry a normalized score; toy rows only a return.
            per[r['seed']].append(r['normalized_score'] if r['normalized_score'] is not None else r['return'])
    return {s: float(np.mean(v)) for s, v in per.items()}


def summarize(args):
    output = Path(args.output)
    control = {}
    if args.control_root:
        for path in Path(args.control_root).glob('*/seed_*/evaluation/episodes.jsonl'):
            task = path.parts[-4]
            control.setdefault(task, []).extend(load_rows(path))
    bc = {}
    if args.bc_root:
        for path in Path(args.bc_root).glob('*/seed_*/summary.json'):
            s = json.loads(path.read_text())
            bc.setdefault(s['env'], {})[s['seed']] = s['sample']['mean_normalized_score']

    print(f"\n=== denoised scorer in the real environment: mean of seed means (normalized score) ===")
    print(f"{'recipe':<24} {'P':>3} {'task':<30} {'H':>2} {'method':<16} {'score':>6} {'seeds':>5} "
          f"{'orig H=0':>8} {'diff':>6} {'CI':>16} {'orig same-H':>11} {'bc_sample':>9}")
    for rp_dir in sorted(output.glob('*_p*')):
        recipe, P = rp_dir.name.rsplit('_p', 1)
        for task_dir in sorted(rp_dir.iterdir()):
            rows = []
            for path in task_dir.glob('seed_*/episodes.jsonl'):
                rows.extend(load_rows(path))
            if not rows:
                continue
            task = task_dir.name
            ctrl_rows = control.get(task, [])
            for method in sorted({r['method'] for r in rows}):
                for H in sorted({r['horizon'] for r in rows if r['method'] == method}):
                    ours = seed_means(rows, H, method)
                    h0 = seed_means(ctrl_rows, 0, method) if ctrl_rows else {}
                    same = seed_means(ctrl_rows, H, method, 'learned') if (ctrl_rows and H > 0) else {}
                    common = sorted(set(ours) & set(h0))
                    diff = [ours[s] - h0[s] for s in common]
                    ci = confidence_interval(diff) if len(diff) > 1 else (float('nan'), float('nan'))
                    bc_val = np.mean([bc[task][s] for s in ours if task in bc and s in bc[task]]) if task in bc else float('nan')
                    print(f"{recipe:<24} {P:>3} {task:<30} {H:>2} {method:<16} {np.mean(list(ours.values())):>6.1f} {len(ours):>5} "
                          f"{(np.mean([h0[s] for s in common]) if common else float('nan')):>8.1f} "
                          f"{(np.mean(diff) if diff else float('nan')):>6.1f} [{ci[0]:>6.1f}, {ci[1]:>6.1f}] "
                          f"{(np.mean([same[s] for s in common if s in same]) if same else float('nan')):>11.1f} {bc_val:>9.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-root', required=True, help='<root>/<task>/seed_<k>/bundle.pt; task dir name is the env id')
    parser.add_argument('--tasks', nargs='*', default=None)
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--recipes', nargs='*', default=['crn'], choices=list(RECIPES))
    parser.add_argument('--particles', nargs='*', type=int, default=[4])
    parser.add_argument('--horizons', nargs='*', type=int, default=[1, 5])
    parser.add_argument('--methods', nargs='*', default=['mixture_action'], choices=list(planner_module.METHODS))
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--tail-samples', type=int, default=4, help='only used by the H=0 control path and budget accounting')
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--evaluation-seed', type=int, default=10000)
    parser.add_argument('--no-tail', action='store_true')
    parser.add_argument('--control-root', default=None, help='original mode-probe-runs root for the paired H=0 control (default: --runs-root)')
    parser.add_argument('--bc-root', default=None, help='bc_control output root, adds the bc_sample column')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.control_root is None:
        args.control_root = args.runs_root
    if not args.summarize_only:
        run(args)
    summarize(args)


if __name__ == '__main__':
    main()
