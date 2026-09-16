from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import torch

from .data import convert_raw, file_sha256, save_data
from .evaluate import D4RLEnv, evaluate_bundle
from .planner import METHODS, PlanConfig
from .summarize import summarize
from .toy import generate
from .train import TrainConfig, load_bundle, train_bundle


def training_options(parser, toy=False):
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split-seed', type=int, default=2026)
    parser.add_argument('--modes', type=int, default=2 if toy else 5)
    parser.add_argument('--hidden', type=int, default=64 if toy else 256)
    parser.add_argument('--members', type=int, default=3 if toy else 5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--behavior-steps', type=int, default=2000 if toy else 50000)
    parser.add_argument('--dynamics-steps', type=int, default=3000 if toy else 50000)
    parser.add_argument('--critic-steps', type=int, default=5000 if toy else 200000)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--behavior', choices=('oracle', 'learned'), default='oracle' if toy else 'learned')
    parser.add_argument('--right-probability', type=float, default=.1)


def planning_options(parser, add_gamma=True):
    parser.add_argument('--horizons', type=int, nargs='+', default=[0, 1, 3, 5])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--particles', type=int, default=4)
    parser.add_argument('--tail-samples', type=int, default=4)
    parser.add_argument('--min-mode-weight', type=float, default=.01)
    parser.add_argument('--state-penalty', type=float, default=0.)
    parser.add_argument('--reward-penalty', type=float, default=0.)
    parser.add_argument('--lcb-coef', type=float, default=1.)
    if add_gamma:
        parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--evaluation-seed', type=int, default=10000)
    parser.add_argument('--no-tail', action='store_true', help='Finite-H diagnostic only; incompatible with H=0.')
    parser.add_argument('--diagnostic-states', type=int, default=0, help='Toy-only true-dynamics ranking audit.')
    parser.add_argument('--reference-particles', type=int, default=128)


def configs(args):
    if len(set(args.horizons)) != len(args.horizons) or len(set(args.methods)) != len(args.methods):
        raise ValueError('Duplicate horizons/methods would duplicate results.')
    kw = {f.name: getattr(args, f.name) for f in fields(PlanConfig) if f.name != 'horizon'}
    return [PlanConfig(**kw, horizon=h) for h in args.horizons]


def eval_args(args, model_names, env_id):
    return dict(env_id=env_id, configs=configs(args), methods=args.methods, model_names=model_names,
                episodes=args.eval_episodes, evaluation_seed=args.evaluation_seed, no_tail=args.no_tail,
                diagnostic_states=args.diagnostic_states, reference_particles=args.reference_particles)


def main():
    parser = argparse.ArgumentParser(description='Controlled mode-aware offline model-based RL validation.')
    parser.add_argument('--threads', type=int, default=1, help='CPU threads (small diagnostic batches benefit from 1).')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='Import ordered raw D4RL data; no Minari dependency.')
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument('--raw', help='Raw D4RL .hdf5/.h5 or .npz file')
    source.add_argument('--env', help='D4RL env ID; loads its dataset through Gym/D4RL')
    prepare.add_argument('--max-episode-steps', type=int)
    prepare.add_argument('--action-low', type=float, nargs='+', default=[-1.])
    prepare.add_argument('--action-high', type=float, nargs='+', default=[1.])
    prepare.add_argument('--output', required=True)
    train = sub.add_parser('train', help='Fit one shared behavior/model/critic bundle per seed.')
    train.add_argument('--data', required=True)
    train.add_argument('--env-key', required=True, choices=['hopper', 'walker2d', 'halfcheetah', 'toy'])
    train.add_argument('--output', required=True)
    training_options(train)
    evaluate = sub.add_parser('evaluate', help='Frozen-policy/model evaluation; never updates weights.')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--env', required=True)
    evaluate.add_argument('--model', nargs='+', choices=['oracle', 'learned'], default=['learned'])
    evaluate.add_argument('--device', default='cpu')
    evaluate.add_argument('--output', required=True)
    planning_options(evaluate)
    toy = sub.add_parser('toy', help='Generate data, train full seed pipelines, compare oracle/learned dynamics.')
    toy.add_argument('--output', required=True)
    toy.add_argument('--data-episodes', type=int, default=500)
    toy.add_argument('--data-seed', type=int, default=2026)
    toy.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    toy.add_argument('--model', nargs='+', choices=['oracle', 'learned'], default=['oracle', 'learned'])
    training_options(toy, toy=True)
    planning_options(toy, add_gamma=False)
    summary = sub.add_parser('summarize', help='Aggregate paired training seeds and make scientific plots.')
    summary.add_argument('--inputs', nargs='+', required=True)
    summary.add_argument('--output', required=True)
    summary.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == 'prepare':
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        if args.env:
            wrapper = D4RLEnv(args.env)
            try:
                raw = wrapper.env.get_dataset()
                limit = args.max_episode_steps or wrapper.max_steps
                low, high = wrapper.action_low, wrapper.action_high
            finally:
                wrapper.close()
            source_meta = dict(source_env=args.env)
        else:
            path = Path(args.raw)
            if path.suffix in ('.h5', '.hdf5'):
                import h5py
                with h5py.File(path, 'r') as f:
                    raw = {k: f[k][:] for k in ('observations', 'actions', 'rewards', 'terminals',
                                                'timeouts', 'next_observations') if k in f}
            else:
                with np.load(path, allow_pickle=False) as f:
                    raw = {k: f[k] for k in f.files}
            limit, low, high = args.max_episode_steps, args.action_low, args.action_high
            source_meta = dict(source_file=path.name, source_sha256=file_sha256(path))
        data, meta = convert_raw(raw, max_episode_steps=limit, action_low=low, action_high=high)
        save_data(args.output, data, {**source_meta, **meta})
        print(json.dumps(meta, indent=2))
    elif args.command == 'train':
        cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        train_bundle(args.data, args.output, args.env_key, cfg)
    elif args.command == 'evaluate':
        bundle = load_bundle(args.checkpoint, args.device)
        path = evaluate_bundle(bundle, args.output, **eval_args(args, args.model, args.env))
        summarize([path], Path(args.output) / 'summary')
    elif args.command == 'toy':
        if args.data_episodes < 2 or len(set(args.seeds)) != len(args.seeds):
            raise ValueError('Need >=2 data episodes and distinct training seeds.')
        output = Path(args.output)
        if output.exists():
            raise FileExistsError('Use a new toy output directory to preserve earlier results.')
        output.mkdir(parents=True)
        data = generate(args.data_episodes, args.data_seed, args.right_probability)
        data_path = output / 'data.npz'
        save_data(data_path, data, dict(source_env='toy', data_seed=args.data_seed,
                                      right_probability=args.right_probability))
        paths = []
        for seed in args.seeds:
            kw = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
            cfg = TrainConfig(**{**kw, 'seed': seed})
            folder = output / f'seed_{seed}'
            bundle = train_bundle(data_path, folder / 'bundle.pt', 'toy', cfg)
            paths.append(evaluate_bundle(bundle, folder / 'evaluation', **eval_args(args, args.model, 'toy')))
        summarize(paths, output / 'summary')
    else:
        summarize(args.inputs, args.output, plot=not args.no_plot)


if __name__ == '__main__':
    main()
