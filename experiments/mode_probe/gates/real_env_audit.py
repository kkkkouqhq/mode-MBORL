"""(f) Real-environment candidate ranking audit (needs MuJoCo).

Everything up to (g) compared the H-step model score with the H=0 critic score Q.
Neither is ground truth. This script puts the planner's own K mixture candidates at
held-out DATA states into the real simulator (state reconstructed from the
observation; the unobserved x position is set to 0 and does not enter rewards or
termination) and rolls each candidate out with the SAME frozen continuation policy
pi_b (the learned MDN) that the critic was fitted to and that the model rollouts use.
The discounted return of "a_k then pi_b for L steps" averaged over R repeats is the
Monte Carlo estimate of Q^{pi_b}(s, a_k): the quantity both scorers are trying to
rank. Every scorer is then measured against it.

Scorers (per state, K candidates):
  truth            real env, a_k then pi_b, L steps, discounted, mean of R repeats (reference)
  Q                critic(s, a_k)                                              = H=0 planner
  real_H+tail      real env H steps + gamma^H V(s_H) with the FQE critic       = H-step score with ZERO model error
  real_H_reward    real env H-step discounted reward only                      = --no-tail with zero model error
  real_H1          r_1 + gamma V_comp(s_1), true r_1 and s_1                   = one-step backup, zero model error
  swap_r           r_1(true) + gamma V_comp(s_hat_1)                            isolates transition error
  swap_s           r_hat     + gamma V_comp(s_1 true)                           isolates reward error
  det_model_H1     r_hat     + gamma V_comp(s_hat_1)                            = (g)'s ens_mean+comp_tail recipe at H=1
  model:<recipe>@P denoise.py recipe at H with P particles                      = what (g) actually ran
V_comp(s) = sum_u alpha_u(s) Q(s, tanh mu_u(s)); s_hat_1 is the ensemble-mean prediction.

The reference is noisy: at data states the K first actions differ in true value by a
few reward units while a 300-step stochastic continuation has a return sd of tens of
units. Two things keep the reference usable: (1) common random numbers -- repeat j
reuses the same continuation noise for every candidate (default; --no-crn to disable),
and (2) the split-half reliability of the reference is printed and used to
attenuation-correct every rho (column rho*). The H-step real-env arms use independent
short rollouts so they share no realized noise with the reference. Run a pilot and raise
--repeats until the reliability is well above the differences you want to resolve.

Per scorer X (averaged over states):
  rho(truth)  Spearman(truth, X)                    how well X ranks candidates by their real value
  rho*        rho(truth) / sqrt(reliability)        the same against a noise-free reference (estimate)
  rho(Q)      Spearman(Q, X)                        link to (d)/(e)
  Trank       normalized rank of argmax X under truth (0 best, 0.5 random)
  Tregret     normalized regret of argmax X under truth
  dV          truth[argmax X] - truth[argmax Q]      return units; the per-decision cost of using X instead of Q
  deadH       fraction of repeats where argmax X's rollout terminated within H steps
Also printed: truth rho(rep) (split-half reliability of the reference), the observation
reconstruction error, and the one-step replay check (set state, apply the recorded data
action, compare with the recorded next observation / reward).

Reading (hopper-mr, where (g) left H>=1 at -50):
  rho(truth) of Q high, of real_H+tail low  -> the FQE tail is wrong on states reached by non-data
                                              actions even with a perfect model; fix the terminal value, not the model
  rho(truth) of real_H+tail ~ Q, model low  -> the dynamics model is the culprit (compare swap_r / swap_s)
  rho(truth) of Q low                       -> Q is not a good ranker either; H=0's 90 points come from
                                              somewhere else (check dV and deadH)

Usage (inside the D4RL pixi environment):
    CUDA_VISIBLE_DEVICES=2 python -m experiments.mode_probe.gates.real_env_audit \
        --runs-root $MBORL_DATA_ROOT/mode-probe-runs --tasks hopper-medium-replay-v2 --seeds 0 1 2 \
        --output $MBORL_DATA_ROOT/mode-probe-gates/real-env-audit --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..data import file_sha256, load_data
from ..evaluate import D4RLEnv
from ..models import termination
from ..planner import PlanConfig, proposals
from ..train import load_bundle
from .denoise import RECIPES, score_recipe, tail_value
from .diagnose import _normalized_rank_of_chosen, _normalized_regret_of_chosen, spearman_rows


class StateEnv(D4RLEnv):
    """D4RLEnv plus 'teleport to this observation' for MuJoCo locomotion tasks."""
    def __init__(self, env_id):
        super().__init__(env_id)
        self.mj = self.env.unwrapped
        self.nq, self.nv = int(self.mj.model.nq), int(self.mj.model.nv)
        if self.mj.observation_space.shape[0] != self.nq - 1 + self.nv:
            raise ValueError('Observation is not [qpos[1:], qvel]; state reconstruction rule does not apply.')

    def set_observation(self, obs):
        qpos = np.r_[0., np.asarray(obs[:self.nq - 1], np.float64)]
        qvel = np.asarray(obs[self.nq - 1:], np.float64)
        self.mj.set_state(qpos, qvel)
        return np.asarray(self.mj._get_obs(), np.float32)


@torch.no_grad()
def v_component(critic, behavior, x):
    alpha, mu, _ = behavior.components(x)
    q = torch.stack([critic(x, torch.tanh(mu[:, u])) for u in range(mu.shape[1])], -1)
    return (alpha * q).sum(-1)


@torch.no_grad()
def sample_crn(behavior, states, u, eps):
    """MDN sample driven by externally supplied uniforms (component) and normals (within-component)."""
    alpha, mu, std = behavior.components(states)
    idx = (u[:, None] > alpha.cumsum(-1)).sum(-1).clamp(max=alpha.shape[1] - 1)
    rows = torch.arange(len(states), device=states.device)
    return torch.tanh(mu[rows, idx] + std[rows, idx] * eps)


@torch.no_grad()
def real_rollouts(envs, behavior, obs0, actions, *, repeats, length, gamma, g, reset_seed, device, crn=True):
    """Roll every (candidate, repeat) pair from obs0 for `length` steps in lockstep across the env pool.

    With crn=True, repeat j uses the same continuation random numbers (component
    uniform + Gaussian) at every step for all K candidates, so ranking noise from the
    continuation cancels to the extent trajectories stay close (common random numbers).
    Returns dict of (K, R) arrays: ret, alive, r1, alive1, and (K, R, D) arrays s_end, s1.
    """
    K, A = actions.shape
    R = repeats
    D = len(obs0)
    pairs = [(k, j) for k in range(K) for j in range(R)]
    out = dict(ret=np.zeros((K, R)), alive=np.ones((K, R), bool), r1=np.zeros((K, R)), alive1=np.ones((K, R), bool),
               s_end=np.zeros((K, R, D), np.float32), s1=np.zeros((K, R, D), np.float32), recon_err=0.)
    U = torch.rand((length, R), generator=g, device=device)
    E = torch.randn((length, R, A), generator=g, device=device)
    for start in range(0, len(pairs), len(envs)):
        group = pairs[start:start + len(envs)]
        reps = torch.as_tensor([j for _, j in group], device=device)
        obs = np.zeros((len(group), D), np.float32)
        alive = np.ones(len(group), bool)
        ret = np.zeros(len(group))
        for i, env in enumerate(envs[:len(group)]):
            env.reset(reset_seed)
            obs[i] = env.set_observation(obs0)
            out['recon_err'] = max(out['recon_err'], float(np.abs(obs[i] - obs0).max()))
        for t in range(length):
            if t == 0:
                a = np.stack([actions[k] for k, _ in group])
            else:
                a = np.zeros((len(group), A), np.float32)
                idx = np.flatnonzero(alive)
                if len(idx):
                    s = torch.as_tensor(obs[idx], device=device)
                    if crn:
                        a[idx] = sample_crn(behavior, s, U[t, reps[idx]], E[t, reps[idx]]).cpu().numpy()
                    else:
                        a[idx] = behavior.sample(s, g).cpu().numpy()
            for i in np.flatnonzero(alive):
                nxt, r, terminal, timeout, _ = envs[i].step(a[i])
                if timeout:
                    raise RuntimeError('Hit the environment time limit inside the audit; lower --truth-horizon.')
                ret[i] += gamma ** t * r
                obs[i] = nxt
                if t == 0:
                    k, j = group[i]
                    out['r1'][k, j], out['s1'][k, j] = r, nxt
                    out['alive1'][k, j] = not terminal
                if terminal:
                    alive[i] = False
            if not alive.any():
                break
        for i, (k, j) in enumerate(group):
            out['ret'][k, j], out['alive'][k, j], out['s_end'][k, j] = ret[i], alive[i], obs[i]
    return out


def spearman_brown(split_half):
    """Reliability of the full-R mean from the split-half correlation of two R/2 means."""
    return 2 * split_half / (1 + split_half) if split_half > -1 else 0.


@torch.no_grad()
def replay_check(env, data, idx):
    """Set the recorded state, apply the recorded action, compare with the recorded next observation."""
    env.reset(0)
    env.set_observation(data['observations'][idx])
    nxt, r, _, _, _ = env.step(data['actions'][idx])
    return float(np.abs(nxt - data['next_observations'][idx]).max()), float(abs(r - data['rewards'][idx]))


def audit_bundle(bundle_path, data_path, env_id, output, args):
    behavior, dyn, critic, ckpt = load_bundle(bundle_path, args.device)
    data, meta = load_data(data_path)
    if ckpt['data_sha256'] != file_sha256(data_path):
        raise ValueError('bundle.pt was not trained on this data.npz (sha256 mismatch).')
    if ckpt['architecture']['env_key'] not in env_id:
        raise ValueError('Checkpoint and environment key differ.')
    gamma = float(ckpt['config'].get('gamma', .99))
    device = args.device
    K, R, H, L = args.candidates, args.repeats, args.horizon, args.truth_horizon
    episode_ids = data['episode_ids']
    val = np.asarray(ckpt.get('validation_episode_ids', []))
    pool = np.flatnonzero(np.isin(episode_ids, val)) if len(val) else np.arange(len(episode_ids))
    pool = pool[data['dynamics_valid'][pool]]
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(pool, min(len(pool), args.states), replace=False))
    states = torch.as_tensor(data['observations'][pick], device=device)
    N = len(pick)

    cfg0 = PlanConfig(candidates=K, particles=1, horizon=0, gamma=gamma)
    actions, _, _ = proposals(behavior, states, 'mixture', cfg0, args.seed)        # (N, K, A)
    flat_s = states.repeat_interleave(K, 0)
    flat_a = actions.reshape(N * K, -1)
    scores = {'Q': critic(flat_s, flat_a).reshape(N, K)}
    # Deterministic one-step model backup, exactly the (g) ens_mean+comp_tail recipe at H=1.
    mus, _ = dyn.predictions(flat_s, flat_a)
    mean = mus.mean(0)
    s_hat = flat_s + mean[:, :-1]
    r_hat = mean[:, -1]
    alive_hat = (~termination(dyn.env_key, s_hat)).float()
    v_hat = v_component(critic, behavior, s_hat)
    scores['det_model_H1'] = (r_hat + gamma * alive_hat * v_hat).reshape(N, K)
    for name in args.recipes:
        for P in args.particles:
            scores[f'model:{name}@{P}'] = score_recipe(states, actions, dyn, behavior, critic, RECIPES[name],
                                                      horizon=H, particles=P, gamma=gamma, seed=args.seed + 1)

    envs = [StateEnv(env_id) for _ in range(min(args.pool, K * R))]
    if L > envs[0].max_steps:
        raise ValueError('--truth-horizon exceeds the environment episode limit.')
    if not (np.allclose(envs[0].action_low, ckpt['action_low']) and np.allclose(envs[0].action_high, ckpt['action_high'])):
        raise ValueError('Dataset and environment action bounds differ.')
    g = torch.Generator(device=device).manual_seed(args.seed + 7)
    actions_np = actions.cpu().numpy()
    obs_np = states.cpu().numpy()
    nq = envs[0].nq
    # Velocities at +-10 were clipped when the dataset was recorded; the reconstructed state is then a
    # different (still valid) physical state, and the replay check will flag it.
    clipped_fraction = float((np.abs(obs_np[:, nq - 1:]) >= 10 - 1e-6).any(-1).mean())
    acc = {k: np.zeros((N, K)) for k in ('truth', 'truth_a', 'truth_b', 'real_H+tail', 'real_H_reward', 'real_H1',
                                          'swap_r', 'swap_s', 'deadH', 'deadL')}
    recon, replay_obs, replay_r = [], [], []
    started = time.perf_counter()
    try:
        for n in range(N):
            replay = replay_check(envs[0], data, pick[n])
            replay_obs.append(replay[0])
            replay_r.append(replay[1])
            tr = real_rollouts(envs, behavior, obs_np[n], actions_np[n], repeats=R, length=L, gamma=gamma, g=g,
                               reset_seed=args.seed + n, device=device, crn=not args.no_crn)
            # The H-step arms use INDEPENDENT short rollouts, so they share no realized noise with the reference.
            hs = real_rollouts(envs, behavior, obs_np[n], actions_np[n], repeats=R, length=H, gamma=gamma, g=g,
                               reset_seed=args.seed + n, device=device, crn=not args.no_crn)
            recon.append(max(tr['recon_err'], hs['recon_err']))
            acc['truth'][n] = tr['ret'].mean(1)
            half = max(1, R // 2)
            acc['truth_a'][n] = tr['ret'][:, :half].mean(1)
            acc['truth_b'][n] = tr['ret'][:, half:].mean(1) if R > 1 else tr['ret'][:, :half].mean(1)
            acc['deadH'][n] = 1 - hs['alive'].mean(1)
            acc['deadL'][n] = 1 - tr['alive'].mean(1)
            acc['real_H_reward'][n] = hs['ret'].mean(1)
            s_H = torch.as_tensor(hs['s_end'].reshape(K * R, -1), device=device)
            tail = tail_value(critic, behavior, s_H, g, args.tail, args.tail_samples).reshape(K, R).cpu().numpy()
            acc['real_H+tail'][n] = (hs['ret'] + gamma ** H * hs['alive'] * tail).mean(1)
            # MuJoCo is deterministic: the first step is identical across repeats; use repeat 0.
            ro = hs
            s1 = torch.as_tensor(ro['s1'][:, 0], device=device)
            v1 = v_component(critic, behavior, s1).cpu().numpy()
            r1, alive1 = ro['r1'][:, 0], ro['alive1'][:, 0].astype(float)
            vh = v_hat.reshape(N, K)[n].cpu().numpy()
            ah = alive_hat.reshape(N, K)[n].cpu().numpy()
            rh = r_hat.reshape(N, K)[n].cpu().numpy()
            acc['real_H1'][n] = r1 + gamma * alive1 * v1
            acc['swap_r'][n] = r1 + gamma * ah * vh
            acc['swap_s'][n] = rh + gamma * alive1 * v1
            if (n + 1) % 8 == 0 or n + 1 == N:
                print(f'  {env_id} seed {ckpt["config"]["seed"]}: {n + 1}/{N} states, {time.perf_counter() - started:.0f}s', flush=True)
    finally:
        for env in envs:
            env.close()

    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    truth = t(acc['truth'])
    q = scores['Q'].cpu()
    rows = []
    all_scores = {**{k: scores[k].cpu() for k in scores},
                  **{k: t(acc[k]) for k in ('truth', 'real_H+tail', 'real_H_reward', 'real_H1', 'swap_r', 'swap_s')}}
    order = ['truth', 'Q', 'real_H+tail', 'real_H_reward', 'real_H1', 'swap_r', 'swap_s', 'det_model_H1'] + \
            [k for k in scores if k.startswith('model:')]
    q_choice = q.argmax(-1)
    truth_q = truth.gather(1, q_choice[:, None]).squeeze(1)
    dead_H, dead_L = t(acc['deadH']), t(acc['deadL'])
    split_half = float(spearman_rows(t(acc['truth_a']), t(acc['truth_b'])).mean())
    reliability = spearman_brown(split_half)
    for name in order:
        x = all_scores[name]
        choice = x.argmax(-1)
        rho = float(spearman_rows(truth, x).mean())
        rows.append(dict(scorer=name,
                         spearman_truth=rho,
                         # Attenuation-corrected: what rho would be against a noise-free reference.
                         spearman_truth_corrected=rho / reliability ** .5 if reliability > 0 and name != 'truth' else (1. if name == 'truth' else None),
                         spearman_q=float(spearman_rows(q, x).mean()),
                         truth_rank=float(_normalized_rank_of_chosen(truth, choice).mean()),
                         truth_regret=float(_normalized_regret_of_chosen(truth, choice).mean()),
                         delta_value_vs_q=float((truth.gather(1, choice[:, None]).squeeze(1) - truth_q).mean()),
                         dead_within_H=float(dead_H.gather(1, choice[:, None]).mean()),
                         dead_within_L=float(dead_L.gather(1, choice[:, None]).mean())))
    report = dict(bundle=str(bundle_path), task=env_id, seed=int(ckpt['config']['seed']), states=N, candidates=K,
                  repeats=R, horizon=H, truth_horizon=L, gamma=gamma, tail=args.tail, tail_samples=args.tail_samples,
                  crn=not args.no_crn, truth_split_half_spearman=split_half, truth_reliability=reliability,
                  truth_candidate_sd=float(truth.std(-1).mean()), q_candidate_sd=float(q.std(-1).mean()),
                  mean_dead_within_H=float(dead_H.mean()), mean_dead_within_L=float(dead_L.mean()),
                  clipped_velocity_fraction=clipped_fraction,
                  reconstruction_obs_error_max=float(max(recon)),
                  replay_next_obs_error_mean=float(np.mean(replay_obs)), replay_next_obs_error_max=float(np.max(replay_obs)),
                  replay_reward_error_mean=float(np.mean(replay_r)),
                  seconds=time.perf_counter() - started, rows=rows,
                  per_state={k: v.tolist() for k, v in all_scores.items()},
                  dead_within_H=acc['deadH'].tolist())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def print_table(rows, header):
    print(header)
    print(f"  {'scorer':<34} {'rho(truth)':>10} {'rho*':>6} {'rho(Q)':>7} {'Trank':>6} {'Tregret':>7} {'dV':>8} {'deadH':>6} {'deadL':>6}")
    for r in rows:
        c = r.get('spearman_truth_corrected')
        print(f"  {r['scorer']:<34} {r['spearman_truth']:>10.3f} {(f'{c:>6.2f}' if c is not None else f'{chr(45):>6}')} "
              f"{r['spearman_q']:>7.3f} {r['truth_rank']:>6.3f} "
              f"{r['truth_regret']:>7.3f} {r['delta_value_vs_q']:>8.3f} {r['dead_within_H']:>6.3f} {r['dead_within_L']:>6.3f}")


def bundle_header(rep):
    return (f"\n### {rep['task']} seed {rep['seed']} ({rep['states']} states x K={rep['candidates']} x R={rep['repeats']}, "
            f"H={rep['horizon']}, L={rep['truth_horizon']}, crn={rep.get('crn', False)}; "
            f"truth split-half {rep['truth_split_half_spearman']:.3f} -> reliability {rep.get('truth_reliability', float('nan')):.3f}, "
            f"truth sd {rep['truth_candidate_sd']:.2f} vs Q sd {rep['q_candidate_sd']:.2f}; "
            f"dead@H {rep['mean_dead_within_H']:.3f} dead@L {rep['mean_dead_within_L']:.3f}; "
            f"clipped-vel states {rep.get('clipped_velocity_fraction', float('nan')):.2f}; "
            f"recon err {rep['reconstruction_obs_error_max']:.1e}, replay s' err mean {rep['replay_next_obs_error_mean']:.1e} "
            f"max {rep['replay_next_obs_error_max']:.1e}, replay r err {rep['replay_reward_error_mean']:.1e}; {rep['seconds']:.0f}s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle')
    parser.add_argument('--data')
    parser.add_argument('--env', help='D4RL env id for --bundle')
    parser.add_argument('--runs-root', help='<root>/<task>/seed_<k>/bundle.pt; task dir name is the env id')
    parser.add_argument('--tasks', nargs='*', default=None)
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--states', type=int, default=32, help='held-out data states per bundle')
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=32, help='real-env continuation repeats per candidate')
    parser.add_argument('--no-crn', action='store_true', help='independent continuation noise per candidate (default: common random numbers)')
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--truth-horizon', type=int, default=300, help='real-env rollout length for the reference value')
    parser.add_argument('--recipes', nargs='*', default=['crn', 'ens_mean+comp_tail+crn'], choices=list(RECIPES))
    parser.add_argument('--particles', nargs='*', type=int, default=[16])
    parser.add_argument('--tail', default='sample', choices=('sample', 'mean_action', 'component_mean'),
                        help='terminal value form for real_H+tail')
    parser.add_argument('--tail-samples', type=int, default=32)
    parser.add_argument('--pool', type=int, default=80, help='simultaneous environment instances')
    parser.add_argument('--summarize-only', action='store_true', help='only re-aggregate existing audit.json files')
    args = parser.parse_args()
    if min(args.states, args.candidates, args.repeats, args.horizon, args.truth_horizon, args.pool, args.tail_samples) < 1:
        parser.error('sizes must be positive')
    if args.horizon > args.truth_horizon:
        parser.error('--horizon must not exceed --truth-horizon')

    reports = []
    if args.summarize_only:
        for path in sorted(Path(args.output).glob('*/seed_*/audit.json')):
            reports.append(json.loads(path.read_text()))
        if not reports:
            parser.error(f'no */seed_*/audit.json under {args.output}')
    else:
        jobs = []
        if args.bundle:
            if not (args.data and args.env):
                parser.error('--bundle requires --data and --env')
            jobs.append((Path(args.bundle), Path(args.data), args.env, Path(args.output)))
        elif args.runs_root:
            root = Path(args.runs_root)
            tasks = args.tasks or sorted(p.name for p in root.iterdir() if (p / 'data.npz').exists())
            for task in tasks:
                for bundle in sorted((root / task).glob('seed_*/bundle.pt')):
                    seed = int(bundle.parent.name.split('_')[1])
                    if args.seeds is not None and seed not in args.seeds:
                        continue
                    jobs.append((bundle, root / task / 'data.npz', task, Path(args.output) / task / bundle.parent.name))
        else:
            parser.error('give --bundle/--data/--env or --runs-root')
        for bundle, data, env_id, out in jobs:
            if (out / 'audit.json').exists():
                print(f'skip {out} (audit.json exists)', flush=True)
                reports.append(json.loads((out / 'audit.json').read_text()))
                continue
            rep = audit_bundle(bundle, data, env_id, out, args)
            print_table(rep['rows'], bundle_header(rep))
            reports.append(rep)

    by_task = {}
    for rep in reports:
        by_task.setdefault(rep['task'], []).append(rep)
    for task, reps in by_task.items():
        if args.summarize_only:
            for rep in reps:
                print_table(rep['rows'], bundle_header(rep))
        names = [r['scorer'] for r in reps[0]['rows']]
        keys = [k for k in reps[0]['rows'][0] if k != 'scorer']
        mean_or_none = lambda vals: float(np.mean(vals)) if all(v is not None for v in vals) else None
        merged = [dict(scorer=name, **{k: mean_or_none([rp['rows'][i].get(k) for rp in reps]) for k in keys})
                  for i, name in enumerate(names)]
        print_table(merged, f"\n=== {task}: mean over {len(reps)} seeds (truth reliability "
                            f"{np.mean([rp.get('truth_reliability', float('nan')) for rp in reps]):.3f}) ===")


if __name__ == '__main__':
    main()
