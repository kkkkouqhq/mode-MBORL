"""Phase 1 runner: arm x learner x seed on the fork-corridor dataset (true dynamics, true labels).

Arms (phase1-design.md section 5):
  A        no augmentation
  bc10 / bc50   %BC on the top 10% / 50% of episodes by return (difficulty control)
  lom      oracle-LOM: imitate, at each state, the data actions of the style with higher oracle Q^{P_k}(s)
  B        learner's actor rolls in the true env (perfect-model MOPO; refreshing buffer)   -- ceiling
  C / D / E     mixture per step / committed / oracle-selected committed (fixed buffer)
  M1-n<n>                re-decide the mode every n steps (fixed-length macro-action; model prediction = execution)
  M1-data[<tau>]         re-decide only where the dataset itself is bimodal (local minority-mode weight >= tau; default 0.05)
  M1-b<beta> / M1-fork   hyper-Q mode-level on-policy rollouts with stickiness beta (refreshing buffer);
                         M1-fork = beta 1 but re-drawing only in fork regions
  M1r-b<beta> / M1r-fork mode drawn UNIFORMLY at random (no hyper-Q): structured exploration without selection
  M1real-b<beta> / M1real-fork   hyper-Q trained on REAL transitions only (LOM's selector, never sees model data);
                         the model is used only to execute/compose the selected modes (learned-selector analogue of E)
  --m1-epsilon           exploration rate of the hyper-Q rollout policy (0 = greedy sticky; isolates stickiness)
  --hyper-bootstrap      max (default) | sarsa (Q of committing to k, = learned arm E) | masked (max over locally supported modes);
                         run directories get a '~<bootstrap>' suffix when not 'max'
  lomq                   no synthetic data; only trains the real-data hyper-Q and reports its deployment (learned LOM baseline)

Phase 2 (learned dynamics): pass --model <ensemble.pt> (from train_model.py); all synthetic arms then
step the learned model instead of the true env, optionally with --penalty step|rollout --penalty-coef lam.
The run directory becomes <arm>+<penalty><lam> and the diagnostics include an open-loop replay of the
synthetic action sequences in the true env (model error that the learner actually saw).

Every run writes <output>/<arm>/<learner>/seed_<k>.json with the evaluation curve, the final score
(mean of the last three evaluations) and synthetic-data diagnostics. Existing files are skipped.

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m experiments.mode_dyna.run_phase1 \
        --data $MBORL_DATA_ROOT/mode-dyna/fork_k3/data.npz --output $MBORL_DATA_ROOT/mode-dyna/phase1 \
        --arms A bc50 lom C D E B M1-b0 M1-b0.5 M1-b1 M1-fork --learners td3bc iql --seeds 0 1 2 3 4 --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .behaviors import make_choice, policy_from_choice
from .fork_env import ForkEnv
from .hyper import HyperQ, generate_hyper, hierarchical_policy
from .learners import Buffer, Normalizer, make_learner, real_transitions, top_fraction_mask, torch_policy
from .model import LearnedDynamics, load_ensemble
from .rollouts import ModeFrequencyTable, SupportTable, diagnostics, generate, oracle_mode_choice

FIXED_ARMS = ('C', 'D', 'E')
M1_PREFIX = 'M1-'


def load_dataset(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files if k != 'metadata'}
        meta = json.loads(str(f['metadata']))
    return data, meta


def env_from_meta(meta):
    e = meta['env']
    return ForkEnv(k=e['k'], mud=e['mud'], vy_max=e['vy_max'], c_wall=e['c_wall'], r_goal=e['r_goal'], t_max=e['t_max'])


def oracle_lom_mask(env, data, noise, cache, rng, chunk=20000):
    """Transitions whose recorded mode equals the style with the higher oracle Q^{P_k}(s)."""
    if cache.exists():
        choice = np.load(cache)
    else:
        obs = data['observations']
        choice = np.concatenate([oracle_mode_choice(env, obs[i:i + chunk].astype(np.float32), noise, rng)
                                 for i in range(0, len(obs), chunk)])
        np.save(cache, choice)
    return data['mode_labels'] == choice


def evaluate(env, policy, rng, episodes, meta):
    out = env.rollout(env.reset(episodes, rng), policy, rng)
    ref = meta['reference_returns']
    score = 100. * (out['ret'].mean() - ref['data_mean']) / (ref['optimal_route'] - ref['data_mean'])
    return dict(ret=float(out['ret'].mean()), normalized=float(score), reach=float(1 - out['alive'].mean()),
                collisions=float(out['collisions'].mean()), length=float(out['length'].mean()))


def parse_m1(arm):
    random_modes = arm.startswith('M1r-')
    rest = arm.split('-', 1)[1]
    if rest == 'fork':
        return dict(beta=1., switch_rule='fork', random_modes=random_modes)
    if rest.startswith('n'):                     # M1-n5: re-decide every 5 steps (fixed-length macro-action)
        return dict(beta=1., switch_rule=f'every{int(rest[1:])}', random_modes=random_modes)
    if rest.startswith('data'):                  # M1-data / M1-data0.1: re-decide only where the data is bimodal (minority >= tau)
        return dict(beta=1., switch_rule='data', random_modes=random_modes, tau=float(rest[4:]) if len(rest) > 4 else .05)
    return dict(beta=float(rest[1:]), switch_rule='any', random_modes=random_modes)


def is_m1(arm):
    return arm.startswith('M1-') or arm.startswith('M1r-') or arm.startswith('M1real-')


def run_one(arm, learner_name, seed, env, data, meta, args, device, lom_mask, sim=None):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    noise = meta['noise']
    # Real data (possibly filtered for the model-free controls).
    if arm.startswith('bc'):
        mask, learner_name = top_fraction_mask(data, int(arm[2:]) / 100.), 'bc'
    elif arm == 'lom':
        mask, learner_name = lom_mask, 'bc'
    else:
        mask = None
    real = real_transitions(data, mask)
    uses_synthetic = arm not in ('A', 'lomq') and not arm.startswith('bc') and arm != 'lom'
    syn_size = int(args.synthetic_ratio * len(data['observations']))
    buffer = Buffer(real, device, synthetic_capacity=syn_size if uses_synthetic else 0)
    learner = make_learner(learner_name, data, device)
    table = ModeFrequencyTable(env, data)
    data_positions = data['observations'][rng.choice(len(data['observations']), 20000, replace=False), :2]
    h = args.horizon
    n_starts = max(1, syn_size // h)
    diag = None
    hyper = None
    simkw = dict(sim=sim, penalty=args.penalty if sim is not None else 'none', lam=args.penalty_coef,
                 support=SupportTable(env, data) if sim is not None else None)
    replay = sim is not None
    if arm in FIXED_ARMS:
        batch = generate(arm, env, data, n_starts, h, rng, noise=noise, table=table, **simkw)
        buffer.add_synthetic(batch)
        diag = diagnostics(env, batch, data_positions, replay=replay)
    elif is_m1(arm) or arm == 'lomq':
        hyper = HyperQ(Normalizer(data['observations'].mean(0), data['observations'].std(0)).to(device),
                       data['observations'].shape[1], 2, device, bootstrap=args.hyper_bootstrap, table=table)
        m1 = parse_m1(arm) if is_m1(arm) else dict(beta=1., switch_rule='fork', random_modes=False)

    def refresh(chunk_starts):
        nonlocal diag
        if arm == 'B':
            batch = generate('B', env, data, chunk_starts, h, rng, noise=noise,
                             actor_policy=torch_policy(learner, device, noise=args.actor_noise, rng_torch=g), **simkw)
        else:
            batch = generate_hyper(env, data, hyper, chunk_starts, h, rng, noise=noise, epsilon=args.m1_epsilon, table=table, **m1, **simkw)
        buffer.add_synthetic(batch)
        diag = diagnostics(env, batch, data_positions, replay=replay)

    if arm == 'B' or is_m1(arm):
        refresh(n_starts)                       # lomq: no synthetic data at all                       # initial fill from the untrained policy
    curve = []
    started = time.perf_counter()
    frac = args.synthetic_fraction if uses_synthetic else 0.
    for step in range(1, args.steps + 1):
        b = buffer.sample(args.batch_size, frac, g)
        info = learner.update(b, g)
        if hyper is not None:
            # M1real: the selector only ever sees real transitions; the model is for composition only.
            info.update(hyper.update(buffer.sample(args.batch_size, 0., g) if (arm.startswith('M1real-') or arm == 'lomq') else b))
        if (arm == 'B' or is_m1(arm)) and step % args.refresh == 0:
            refresh(max(1, n_starts // 10))
        if step % args.eval_every == 0 or step == args.steps:
            row = dict(step=step, seconds=time.perf_counter() - started, **{k: v for k, v in info.items() if v == v},
                       **evaluate(env, torch_policy(learner, device), rng, args.eval_episodes, meta))
            if hyper is not None and not m1['random_modes']:
                hpol = hierarchical_policy(env, hyper, m1['beta'], m1['switch_rule'], table=table, tau=m1.get('tau', .05))
                hier = evaluate(env, hpol, rng, args.eval_episodes, meta)
                row.update({f'hier_{k}': v for k, v in hier.items()})
                row['hier_decisions_per_episode'] = hpol.stats['decisions'] / args.eval_episodes
                row['hier_switches_per_episode'] = hpol.stats['switches'] / args.eval_episodes
            curve.append(row)
            print(f'  {arm:8s} {learner_name:6s} seed {seed} step {step:7d}: score {row["normalized"]:6.1f} '
                  f'(ret {row["ret"]:6.1f}, reach {row["reach"]:.2f})' + (f'  hier {row["hier_normalized"]:6.1f}' if 'hier_normalized' in row else ''), flush=True)
    last = curve[-3:]
    final = {k: float(np.mean([r[k] for r in last])) for k in ('normalized', 'ret', 'reach', 'collisions')}
    if hyper is not None and 'hier_normalized' in last[-1]:
        final.update({f'hier_{k}': float(np.mean([r[f'hier_{k}'] for r in last])) for k in ('normalized', 'ret', 'decisions_per_episode', 'switches_per_episode')})
    return dict(arm=arm, learner=learner_name, seed=seed, horizon=h, steps=args.steps, synthetic_fraction=frac, m1_epsilon=args.m1_epsilon,
                model=args.model, penalty=simkw['penalty'], penalty_coef=args.penalty_coef if sim is not None else 0.,
                hyper_bootstrap=args.hyper_bootstrap,
                synthetic_size=syn_size if uses_synthetic else 0, real_size=int(len(real['s'])),
                final=final, curve=curve, synthetic_diagnostics=diag)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--arms', nargs='+', default=['A', 'bc50', 'lom', 'C', 'D', 'E', 'B', 'M1-b0', 'M1-b0.5', 'M1-b1', 'M1-fork'])
    parser.add_argument('--learners', nargs='+', default=['td3bc', 'iql'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--steps', type=int, default=150000)
    parser.add_argument('--eval-every', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--synthetic-fraction', type=float, default=.5, help='share of each batch drawn from synthetic data')
    parser.add_argument('--synthetic-ratio', type=float, default=1., help='synthetic buffer size as a multiple of the real data')
    parser.add_argument('--refresh', type=int, default=2000, help='gradient steps between synthetic refreshes (B, M1)')
    parser.add_argument('--actor-noise', type=float, default=.1)
    parser.add_argument('--m1-epsilon', type=float, default=.1, help='epsilon of the hyper-Q rollout policy (M1 arms)')
    parser.add_argument('--hyper-bootstrap', default='max', choices=('max', 'sarsa', 'masked'))
    parser.add_argument('--model', default=None, help='phase 2: ensemble checkpoint from train_model.py')
    parser.add_argument('--penalty', default='none', choices=('none', 'step', 'rollout', 'support'))
    parser.add_argument('--penalty-coef', type=float, default=1.)
    parser.add_argument('--model-sample', type=int, default=1, help='1: sample the Gaussian; 0: mean prediction')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    data, meta = load_dataset(args.data)
    env = env_from_meta(meta)
    device = torch.device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lom_mask = oracle_lom_mask(env, data, meta['noise'], out / 'oracle_lom_choice.npy', np.random.default_rng(12345)) \
        if 'lom' in args.arms else None
    sim = None
    if args.model:
        net, _ = load_ensemble(args.model, device)
        sim = LearnedDynamics(env, net, device, sample=bool(args.model_sample))
    tag = f'+{args.penalty}{args.penalty_coef:g}' if (sim is not None and args.penalty != 'none') else ''
    tag += f'~{args.hyper_bootstrap}' if args.hyper_bootstrap != 'max' else ''
    for arm in args.arms:
        learners = ['bc'] if arm.startswith('bc') or arm == 'lom' else args.learners
        for learner_name in learners:
            for seed in args.seeds:
                path = out / (arm + tag) / learner_name / f'seed_{seed}.json'
                if path.exists():
                    print(f'skip {path}', flush=True)
                    continue
                print(f'== {arm} / {learner_name} / seed {seed}', flush=True)
                result = run_one(arm, learner_name, seed, env, data, meta, args, device, lom_mask, sim)
                result['arm'] = arm + tag
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
