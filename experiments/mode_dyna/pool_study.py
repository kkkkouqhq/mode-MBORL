"""Step 1b of the data-value study: train learners on a FIXED synthetic pool, varying only

  --use      which module receives the synthetic data
               none          real only (baseline A)
               value         Q/V updates see real+synthetic, actor sees real only
               policy        Q/V see real only, actor sees real+synthetic   (diagnostic; critic may be unreliable there)
               both          both modules see real+synthetic                (the original recipe)
  --subset   which synthetic transitions are kept (the rest are deleted; batch composition unchanged)
               all | decision | nondecision | cross | same | cross_decision | cross_nondecision | lowsup | highsup |
               first<k> (t < k) | rest<k> (t >= k)
  --shadow   replace every synthetic transition by its nearest REAL transition (state-matched real resampling control):
             same extra sampling weight on the same regions, no model content
  --pool a b c ... + --refresh K   emulate the online recipe's freshness: the pools are concatenated into a stream;
             the ring buffer (capacity = one pool) is filled from the stream and every K steps receives the next
             capacity/10 transitions (wrapping around). Tests whether the original gain needs fresh samples.
  random<f>  subset: a uniformly random fraction f of the pool (size-matched control for the other subsets)
  a&b        intersection of subsets; 'first1&decision' + --use policy is MODEL-FREE action augmentation
  same_decision  decision-start transitions executing the locally dominant mode

Results go to <output>/<arm>/<learner>/seed_<k>.json with arm = pool-<use>-<subset>[-shadow]; summarize.py reads them.

Usage:
    python -m experiments.mode_dyna.pool_study --data .../data.npz --pool .../pool_h5.npz --output .../pool-study \
        --use both --subset all --learners iql td3bc --seeds 0 1 2 3 4 --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .learners import Buffer, make_learner, real_transitions, torch_policy
from .run_phase1 import env_from_meta, evaluate, load_dataset


def load_pool(path):
    with np.load(path, allow_pickle=False) as f:
        pool = {k: f[k] for k in f.files if k != 'metadata'}
        meta = json.loads(str(f['metadata']))
    return pool, meta


def subset_mask(pool, name):
    """Subset names can be combined with '&', e.g. 'first1&decision' (= model-free action augmentation at decision
    states: s is a real data state, a comes from the mode controller, and under --use policy the actor never sees
    the model's r or s')."""
    if '&' in name:
        m = np.ones(len(pool['t']), bool)
        for part in name.split('&'):
            m &= subset_mask(pool, part)
        return m
    t = pool['t']
    if name == 'all':
        return np.ones(len(t), bool)
    if name == 'decision':
        return pool['start_decision']
    if name == 'nondecision':
        return ~pool['start_decision']
    if name == 'cross':
        return pool['cross_mode']
    if name == 'same':
        return ~pool['cross_mode']
    if name.startswith('random'):
        return np.random.default_rng(0).uniform(size=len(t)) < float(name[6:])
    if name == 'same_decision':
        return ~pool['cross_mode'] & pool['start_decision']
    if name == 'cross_decision':
        return pool['cross_mode'] & pool['start_decision']
    if name == 'cross_nondecision':
        return pool['cross_mode'] & ~pool['start_decision']
    if name in ('lowsup', 'highsup'):
        med = np.median(pool['sup'])
        return pool['sup'] < med if name == 'lowsup' else pool['sup'] >= med
    if name.startswith('first'):
        return t < int(name[5:])
    if name.startswith('rest'):
        return t >= int(name[4:])
    raise ValueError(name)


def synthetic_from_pool(pool, data, mask, shadow):
    if shadow:
        idx = pool['shadow_idx'][mask]
        real = real_transitions(data)
        return {k: real[k][idx] for k in ('s', 'a', 'r', 's2', 'done', 'mode')}
    return dict(s=pool['s'][mask].astype(np.float32), a=pool['a'][mask].astype(np.float32), r=pool['r'][mask].astype(np.float32),
                s2=pool['s2'][mask].astype(np.float32), done=pool['done'][mask].astype(bool), mode=pool['mode'][mask].astype(np.int64))


def run_one(arm, learner_name, seed, env, data, meta, syn, args, device, cap=None):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    real = real_transitions(data)
    cap = cap or (len(syn['s']) if syn is not None else 0)
    buffer = Buffer(real, device, synthetic_capacity=cap)
    stream_pos = 0
    def feed(n):
        nonlocal stream_pos
        idx = (stream_pos + np.arange(n)) % len(syn['s'])
        buffer.add_synthetic({k: v[idx] for k, v in syn.items()})
        stream_pos = (stream_pos + n) % len(syn['s'])
    if syn is not None:
        feed(cap)
    learner = make_learner(learner_name, data, device)
    frac = args.synthetic_fraction if syn is not None else 0.
    curve, started = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        if syn is not None and args.refresh and step % args.refresh == 0:
            feed(max(1, cap // 10))
        if args.use == 'both' or syn is None:
            learner.update(buffer.sample(args.batch_size, frac, g), g)
        elif args.use == 'value':
            learner.update(buffer.sample(args.batch_size, frac, g), g, b_actor=buffer.sample(args.batch_size, 0., g))
        elif args.use == 'policy':
            learner.update(buffer.sample(args.batch_size, 0., g), g, b_actor=buffer.sample(args.batch_size, frac, g))
        if step % args.eval_every == 0 or step == args.steps:
            row = dict(step=step, seconds=time.perf_counter() - started,
                       **evaluate(env, torch_policy(learner, device), rng, args.eval_episodes, meta))
            curve.append(row)
            print(f'  {arm:28s} {learner_name:6s} seed {seed} step {step:7d}: score {row["normalized"]:6.1f} (ret {row["ret"]:6.1f})', flush=True)
    last = curve[-3:]
    final = {k: float(np.mean([r[k] for r in last])) for k in ('normalized', 'ret', 'reach', 'collisions')}
    return dict(arm=arm, learner=learner_name, seed=seed, steps=args.steps, use=args.use, subset=args.subset, shadow=args.shadow,
                refresh=args.refresh, pools=args.pool, synthetic_fraction=frac, synthetic_capacity=int(cap),
                stream_size=int(len(syn['s'])) if syn is not None else 0, final=final, curve=curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--pool', nargs='+', required=True, help='one pool, or several to form a refresh stream')
    parser.add_argument('--refresh', type=int, default=0, help='steps between adding capacity/10 fresh transitions (0 = fixed pool)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--use', default='both', choices=('none', 'value', 'policy', 'both'))
    parser.add_argument('--subset', default='all')
    parser.add_argument('--shadow', action='store_true')
    parser.add_argument('--learners', nargs='+', default=['iql', 'td3bc'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--steps', type=int, default=150000)
    parser.add_argument('--eval-every', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--synthetic-fraction', type=float, default=.5)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    data, meta = load_dataset(args.data)
    env = env_from_meta(meta)
    device = torch.device(args.device)
    pools = [load_pool(p) for p in args.pool]
    pmeta = pools[0][1]
    cap = None
    if args.use == 'none':
        syn, arm = None, 'pool-none'
    else:
        parts, kept, total = [], 0, 0
        for pool, _ in pools:
            mask = subset_mask(pool, args.subset)
            parts.append(synthetic_from_pool(pool, data, mask, args.shadow))
            kept += int(mask.sum()); total += len(mask)
        syn = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        cap = len(parts[0]['s'])                      # ring capacity = one pool's subset
        tag = ('-shadow' if args.shadow else '') + (f'-refresh{args.refresh}x{len(pools)}' if args.refresh else '')
        # Pool identity goes into the arm name, otherwise runs on different pools collide on the same result directory.
        stems = [Path(x).stem for x in args.pool]
        if len(stems) > 1:
            tag += f'-stream{len(stems)}'
        elif stems[0] != 'pool_h5':
            tag += '-' + stems[0].replace('pool_h5_', '')
        arm = f'pool-{args.use}-{args.subset}' + tag
        print(f'{arm}: {kept} / {total} synthetic transitions kept across {len(pools)} pool(s); ring capacity {cap}', flush=True)
    out = Path(args.output)
    for learner_name in args.learners:
        for seed in args.seeds:
            path = out / arm / learner_name / f'seed_{seed}.json'
            if path.exists():
                print(f'skip {path}', flush=True)
                continue
            res = run_one(arm, learner_name, seed, env, data, meta, syn, args, device, cap=cap)
            res['pool'] = pmeta
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
