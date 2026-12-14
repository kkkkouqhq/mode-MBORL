"""Figures for the progress report. Reads result files on the NAS; any figure whose inputs are missing is skipped.

Inputs (defaults under $MBORL_DATA_ROOT):
  mode-probe-runs/<task>/seed_k/evaluation/episodes.jsonl      D4RL validation (fig1)
  mode-probe-gates/diagnose/**/diagnose.json                   D4RL mode-structure diagnostics (fig1b)
  mode-dyna/fork_k3/data.npz                                   fork environment (fig2)
  mode-dyna/{phase1,phase1-controls,phase2,phase2-h5}/<arm>/<learner>/seed_k.json   (fig3-fig6)
  mode-dyna/pool-study/<arm>/<learner>/seed_k.json             data-value study (fig7)

Usage:
    python -m experiments.mode_dyna.make_figures --root $MBORL_DATA_ROOT --out $MBORL_DATA_ROOT/report-figs
Only numpy + matplotlib are needed (no torch, no MuJoCo).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .behaviors import make_choice, policy_from_choice, controller_action
from .fork_env import ForkEnv, HEIGHT, WALL_T

RNG = np.random.default_rng(0)


def ci(v, n=2000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    b = [RNG.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def load_runs(root):
    runs = defaultdict(list)
    root = Path(root)
    if not root.exists():
        return runs
    for f in root.glob('*/*/seed_*.json'):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        runs[(r['arm'], r['learner'])].append(r)
    return runs


def stat(runs, arm, learner, key='normalized'):
    rs = [r for r in runs.get((arm, learner), []) if key in r['final']]
    v = [r['final'][key] for r in rs]
    if not v:
        return None
    lo, hi = ci(v)
    return float(np.mean(v)), lo, hi, len(v)


def paired(runs, arm, ref, learner):
    a = {r['seed']: r['final']['normalized'] for r in runs.get((arm, learner), [])}
    b = {r['seed']: r['final']['normalized'] for r in runs.get((ref, learner), [])}
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    d = np.array([a[s] - b[s] for s in common])
    lo, hi = ci(d)
    return float(d.mean()), lo, hi, int((d > 0).sum()), len(d)


def bars(ax, labels, series, title, ylabel='normalized score', ref=None):
    """series: list of (name, [stat or None per label], color)."""
    x = np.arange(len(labels))
    w = .8 / len(series)
    for i, (name, vals, color) in enumerate(series):
        m = [v[0] if v else np.nan for v in vals]
        err = np.array([[v[0] - v[1], v[2] - v[0]] if v and np.isfinite(v[1]) else [0, 0] for v in vals]).T
        ax.bar(x + (i - (len(series) - 1) / 2) * w, m, w, yerr=err, capsize=2, label=name, color=color)
    if ref is not None:
        for y, lab, st in ref:
            ax.axhline(y, ls=st, color='gray', lw=1)
            ax.text(len(labels) - .5, y, lab, va='bottom', ha='right', fontsize=8, color='gray')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.axhline(0, color='k', lw=.5)


# ---------------------------------------------------------------------------------------------------------------
def fig_d4rl(root, out):
    base = Path(root) / 'mode-probe-runs'
    rows = []
    for f in base.glob('*/seed_*/evaluation/episodes.jsonl'):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get('normalized_score') is not None:
                rows.append((f.parts[-4], r['method'], int(r['horizon']), int(r['seed']), float(r['normalized_score'])))
    if not rows:
        return None
    tasks = sorted({r[0] for r in rows})
    methods = sorted({r[1] for r in rows})
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, task in zip(axes, tasks):
        for m in methods:
            hs = sorted({r[2] for r in rows if r[0] == task and r[1] == m})
            means, los, his = [], [], []
            for h in hs:
                per_seed = defaultdict(list)
                for r in rows:
                    if r[0] == task and r[1] == m and r[2] == h:
                        per_seed[r[3]].append(r[4])
                v = [np.mean(x) for x in per_seed.values()]
                means.append(np.mean(v)); lo, hi = ci(v); los.append(lo); his.append(hi)
            ax.errorbar(hs, means, yerr=[np.array(means) - los, np.array(his) - means], marker='o', capsize=2, label=m, lw=1)
        ax.set_title(task.replace('-v2', ''), fontsize=9)
        ax.set_xlabel('planning horizon H')
    axes[0].set_ylabel('D4RL normalized score')
    axes[-1].legend(fontsize=7)
    fig.suptitle('D4RL validation: H=0 (critic only) vs H>=1 (model rollouts); 5 seeds', fontsize=10)
    fig.tight_layout()
    p = out / 'fig1_d4rl_horizon.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_d4rl_modes(root, out):
    """Gate-2 diagnostics: is the D4RL behaviour data multimodal at the same state, and do modes persist?"""
    base = Path(root) / 'mode-probe-gates'
    files = list((base / 'diagnose').glob('**/diagnose.json')) or list(base.glob('*/**/diagnose.json'))
    per = {}
    for f in files:
        r = json.loads(f.read_text())
        per.setdefault((r['task'], r['seed']), r)          # first file per (task, seed)
    if not per:
        return None
    tasks = sorted({t for t, _ in per})
    agg = lambda fn: [np.mean([fn(r) for (t, _), r in per.items() if t == task]) for task in tasks]
    ge2 = agg(lambda r: r['multimodality']['share_states_ge2_active_at_0p1'])
    eff = agg(lambda r: r['multimodality']['effective_modes']['mean'])
    lag1 = agg(lambda r: r['persistence']['lag1'])
    chance = agg(lambda r: r['persistence']['chance'])
    run = agg(lambda r: r['persistence']['mean_run_length'])
    short = [t.replace('-v2', '').replace('medium-', 'm-').replace('replay', 'r').replace('expert', 'e') for t in tasks]
    x = np.arange(len(tasks))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    axes[0].bar(x, ge2, color='tab:blue')
    axes[0].set_title('share of states with >=2 active modes (alpha>=0.1)', fontsize=9)
    axes[0].set_ylim(0, 1)
    axes[1].bar(x - .2, lag1, .4, label='lag-1 persistence of mode id', color='tab:orange')
    axes[1].bar(x + .2, chance, .4, label='chance level', color='tab:gray')
    axes[1].set_title('does the mode identity persist along trajectories?', fontsize=9)
    axes[1].set_ylim(0, 1); axes[1].legend(fontsize=7)
    axes[2].bar(x, run, color='tab:green')
    axes[2].axhline(5, ls='--', color='gray', lw=1); axes[2].text(-.45, 5, 'rollout H=5', fontsize=7, ha='left', va='bottom', color='gray')
    axes[2].set_title('mean run length of the same mode (steps)', fontsize=9)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(short, rotation=30, ha='right', fontsize=8)
    for i, e in enumerate(eff):
        axes[0].text(i, ge2[i] + .02, f'eff {e:.2f}', ha='center', fontsize=7)
    fig.suptitle('D4RL behaviour data seen through the fitted MDN (gate-2 diagnostics, mean over seeds)', fontsize=10)
    fig.tight_layout()
    p = out / 'fig1b_d4rl_mode_structure.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_env(root, out):
    env = ForkEnv()
    bits = np.array([[0, 1, 0]])
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for i in range(env.k):
        x0, x1 = env.wall_x[i]
        ax.add_patch(plt.Rectangle((x0, env.wall_y[0]), x1 - x0, WALL_T, color='k'))
        y_mud = env.wall_y[1] if bits[0, i] == 0 else 0.
        ax.add_patch(plt.Rectangle((x0, y_mud), x1 - x0, .5 - WALL_T / 2, color='saddlebrown', alpha=.35))
    ax.add_patch(plt.Rectangle((env.goal_x, 0), env.length - env.goal_x, HEIGHT, color='green', alpha=.25))
    ax.add_patch(plt.Rectangle((.05, .1), .4, .8, fill=False, ls='--', color='gray'))
    rng = np.random.default_rng(3)
    s0 = env.reset(1, rng); s0[0, 1] = .55; s0[0, 4:] = bits[0]
    for choice, color, label in (([0, 0, 0], 'tab:blue', 'P_up (always upper)'), ([1, 1, 1], 'tab:orange', 'P_down (always lower)'),
                                 ([1, 0, 1], 'tab:green', 'optimal for this layout (switch)')):
        tr = env.rollout(s0, policy_from_choice(env, np.array([choice]), 0.), rng, record=True)['traj']
        ax.plot(tr['s'][:, 0, 0], tr['s'][:, 0, 1], color=color, lw=2, label=label)
    up, dn = np.zeros((1, 3), np.int64), np.ones((1, 3), np.int64)
    mean_pol = lambda s, t, g: np.clip(.5 * (controller_action(env, s, up, 0., g) + controller_action(env, s, dn, 0., g)), -1, 1)
    tr = env.rollout(s0, mean_pol, rng, steps=60, record=True)['traj']
    ax.plot(tr['s'][:, 0, 0], tr['s'][:, 0, 1], color='red', lw=1.5, ls=':', label='mean of the two styles (hits the wall)')
    ax.set_xlim(0, env.length); ax.set_ylim(0, HEIGHT); ax.set_aspect('equal')
    ax.set_title('Fork corridor (K=3). Brown = mud (layout bit observed). Dataset = P_up 50% / P_down 40% / per-segment random 10%', fontsize=8)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2)
    fig.set_size_inches(8, 3.2)
    fig.tight_layout()
    p = out / 'fig2_fork_env.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_phase1(root, out):
    p1 = load_runs(Path(root) / 'mode-dyna' / 'phase1')
    pc = load_runs(Path(root) / 'mode-dyna' / 'phase1-controls')
    if not p1:
        return None
    src = lambda arm: pc if arm.startswith('M1r-') else p1
    arms = [a for a in ['A', 'bc50', 'lom', 'C', 'D', 'E', 'B', 'M1r-b1', 'M1-b0', 'M1-b0.5', 'M1-b1', 'M1-fork']
            if (a, 'iql') in src(a) or (a, 'bc') in src(a)]
    learner_of = lambda a, lr: 'bc' if a in ('bc50', 'lom') else lr
    series = [('IQL', [stat(src(a), a, learner_of(a, 'iql')) for a in arms], 'tab:blue'),
              ('TD3+BC', [stat(src(a), a, learner_of(a, 'td3bc')) if a not in ('bc50', 'lom') else None for a in arms], 'tab:orange'),
              ('hierarchical deploy', [stat(src(a), a, 'iql', 'hier_normalized') for a in arms], 'tab:green')]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bars(ax, arms, series, 'Phase 1 (true dynamics): value of synthetic data by rollout policy; 5 seeds, 95% CI')
    fig.tight_layout()
    p = out / 'fig3_phase1_arms.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_commitment(root, out):
    p1 = load_runs(Path(root) / 'mode-dyna' / 'phase1')
    pc = load_runs(Path(root) / 'mode-dyna' / 'phase1-controls')
    if not pc:
        return None
    arms = [a for a in ['M1-b1', 'M1-n5', 'M1-fork', 'M1-data0.05', 'M1-data0.1', 'M1-data0.2', 'M1-n20', 'M1-b0'] if (a, 'iql') in pc]
    series = [('IQL on generated data', [stat(pc, a, 'iql') for a in arms], 'tab:blue'),
              ('hierarchical deploy', [stat(pc, a, 'iql', 'hier_normalized') for a in arms], 'tab:green')]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars(ax, arms, series, 'Commitment: when may the mode change? (true dynamics, greedy, 5 seeds)')
    fig.tight_layout()
    p = out / 'fig4_commitment.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_phase2(root, out):
    p1 = load_runs(Path(root) / 'mode-dyna' / 'phase1')
    p20 = load_runs(Path(root) / 'mode-dyna' / 'phase2')
    p5 = load_runs(Path(root) / 'mode-dyna' / 'phase2-h5')
    if not p20:
        return None
    arms = ['C', 'D', 'E', 'B', 'M1-b1']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    series = [('true dynamics (phase 1)', [stat(p1, a, 'iql') for a in arms], 'tab:gray'),
              ('learned model, h=20', [stat(p20, a, 'iql') for a in arms], 'tab:red'),
              ('learned model, h=5', [stat(p5, a, 'iql') for a in arms], 'tab:purple')]
    a_ref = stat(p1, 'A', 'iql')
    bars(axes[0], arms, series, 'Ranking reversal under a learned model (IQL, no penalty)',
         ref=[(a_ref[0], 'A (no synthetic data)', '--')] if a_ref else None)
    pens = ['', '+step1', '+rollout1', '+support1']
    names = ['none', 'step (MOPO)', 'rollout', 'support']
    rows = []
    for a in ['B', 'M1-b1', 'M1-fork']:
        rows.append((a, [stat(p20, a + pen, 'iql') for pen in pens]))
    x = np.arange(len(names))
    for i, (a, vals) in enumerate(rows):
        m = [v[0] if v else np.nan for v in vals]
        axes[1].bar(x + (i - 1) * .27, m, .27, label=a)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=8)
    axes[1].axhline(0, color='k', lw=.5)
    axes[1].set_title('Penalty type (h=20, IQL): support works, disagreement does not', fontsize=10)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = out / 'fig5_phase2_model_and_penalty.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_bootstrap(root, out):
    """Hyper-Q learned from REAL data only, three Bellman targets; deployment score of the greedy selector (hier).
    The selector never sees model data in these arms, so runs from phase2 / phase2-h5, any penalty and any learner
    are pooled (their hier differs only through the random stream)."""
    base = Path(root) / 'mode-dyna'
    runs = defaultdict(list)
    for d in ('phase2', 'phase2-h5'):
        for (arm, _), rs in load_runs(base / d).items():
            for prefix in ('lomq', 'M1real-fork', 'M1real-b1'):
                if arm == prefix or arm.startswith(prefix + '+') or arm.startswith(prefix + '~'):
                    bs = arm.split('~')[1] if '~' in arm else 'max'
                    runs[(prefix, bs)] += [r['final']['hier_normalized'] for r in rs if 'hier_normalized' in r['final']]
    if not runs:
        return None
    groups = [('lomq', 'no synthetic data, switch at forks'), ('M1real-fork', 'switch at forks'), ('M1real-b1', 'switch every step')]
    targets = ['max', 'masked', 'sarsa']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = .27
    for i, (g, label) in enumerate(groups):
        for j, t in enumerate(targets):
            v = runs.get((g, t), [])
            if not v:
                continue
            x = j + (i - 1) * w
            lo, hi = ci(v)
            ax.bar(x, np.mean(v), w, color=['tab:blue', 'tab:orange', 'tab:green'][i], alpha=.8, label=label if j == 0 or not ax.get_legend_handles_labels()[1].count(label) else None)
            ax.errorbar(x, np.mean(v), yerr=[[np.mean(v) - lo], [hi - np.mean(v)]], color='k', capsize=2)
            ax.scatter(np.full(len(v), x) + RNG.uniform(-.06, .06, len(v)), v, s=6, color='k', zorder=3)
    p1 = load_runs(base / 'phase1')
    for arm, txt in (('M1-b1', 'max target + true-dynamics coverage (phase 1), every step'), ('M1-fork', 'same, switch at forks')):
        st = stat(p1, arm, 'iql', 'hier_normalized')
        if st:
            ax.axhline(st[0], ls='--', color='gray', lw=1)
            ax.text(2.45, st[0], txt, fontsize=7, ha='right', va='bottom', color='gray')
    crit = base / 'fork_k3' / 'criteria.json'
    if crit.exists():
        ref = json.loads(crit.read_text())['reference_returns']
        style = 100 * (ref['best_fixed_style'] - ref['data_mean']) / (ref['optimal_route'] - ref['data_mean'])
        ax.axhline(style, ls=':', color='red', lw=1)
        ax.text(2.45, style, 'always one fixed style', fontsize=7, ha='right', va='bottom', color='red')
    ax.set_xticks(range(3))
    ax.set_xticklabels([r"max: $r+\gamma\,\max_{u'}Q_H(s',u')$", r"masked: $r+\gamma\,\max_{u'\in\mathcal{U}(s')}Q_H(s',u')$",
                        r"keep-mode: $r+\gamma\,Q_H(s',u)$"], fontsize=8)
    ax.axhline(0, color='k', lw=.5)
    ax.set_ylabel('deployment score of greedy mode selector')
    ax.set_title('Hyper-Q learned from offline data only: effect of the Bellman target (dots = runs)', fontsize=10)
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    p = out / 'fig7_hyperq_bootstrap.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


POOL_ARMS = [
    ('pool-both-all', 'fixed pool, both modules'),
    ('pool-both-all-refresh2000x5', 'refreshing stream, both'),
    ('pool-value-all', 'value learning only'),
    ('pool-policy-all', 'policy extraction only'),
    ('pool-both-all-shadow', 'state-matched REAL data (shadow)'),
    ('pool-both-decision', 'decision-start rollouts, both'),
    ('pool-both-random0.14', 'same-size random subset, both'),
    ('pool-both-same_decision', 'decision, dominant mode only'),
    ('pool-both-cross_decision', 'decision, other mode only'),
    ('pool-policy-decision', 'decision, policy only (model states)'),
    ('pool-policy-first2&decision', '+1 model step, policy only'),
    ('pool-policy-first1&decision', 'NO MODEL: real state + selected-mode action'),
    ('pool-policy-first1&decision-rand', 'NO MODEL: both modes uniformly'),
    ('pool-policy-decision-shadow', 'NO MODEL: reweight real data to decision states'),
    ('pool-policy-first1&decision-shadowmode', 'NO MODEL: real actions of the selected mode'),
    ('pool-policy-first1', 'NO MODEL: selected-mode action at all starts'),
    ('pool-none-beta10', 'real only, IQL beta=10'),
    ('pool-none-beta30', 'real only, IQL beta=30'),
]


def fig_pool(root, out):
    runs = load_runs(Path(root) / 'mode-dyna' / 'pool-study')
    if not runs:
        return None
    rows = []
    for arm, label in POOL_ARMS:
        ref = 'pool-none'
        d_iql = paired(runs, arm, ref, 'iql')
        d_td3 = paired(runs, arm, ref, 'td3bc')
        if d_iql or d_td3:
            rows.append((label, d_iql, d_td3))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, .38 * len(rows) + 1.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, idx, title in ((axes[0], 1, 'IQL'), (axes[1], 2, 'TD3+BC')):
        his, los = [], []
        for yi, row in zip(y, rows):
            d = row[idx]
            if d is None:
                continue
            color = 'tab:green' if d[1] > 0 else ('tab:red' if d[2] < 0 else 'tab:gray')
            ax.errorbar(d[0], yi, xerr=[[d[0] - d[1]], [d[2] - d[0]]], fmt='o', color=color, capsize=2)
            ax.annotate(f'{d[0]:+.1f} ({d[3]}/{d[4]} wins)', (d[2], yi), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7)
            his.append(d[2]); los.append(d[1])
        if his:
            span = max(his) - min(los)
            ax.set_xlim(min(los) - .05 * span, max(his) + .35 * span)
        ax.axvline(0, color='k', lw=.8)
        ax.set_title(f'{title}: paired difference vs real data only', fontsize=10)
        ax.set_xlabel('score difference (same seeds), 95% bootstrap CI')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8)
    fig.tight_layout()
    p = out / 'fig6_data_value_study.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True, help='$MBORL_DATA_ROOT')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for fn in (fig_d4rl, fig_d4rl_modes, fig_env, fig_phase1, fig_commitment, fig_phase2, fig_pool, fig_bootstrap):
        try:
            p = fn(args.root, out)
            print(f'{fn.__name__:<16} -> {p if p else "skipped (inputs missing)"}', flush=True)
        except Exception as e:                       # one broken input must not block the other figures
            print(f'{fn.__name__:<16} -> FAILED: {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()
