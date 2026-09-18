"""Gate 1 readout for run_penalty_sweep.sh.

Layout read: <sweep_root>/<task>/seed_<k>/<arm>/episodes.jsonl where arm is
`h0` (model-free control) or `h<H>_<kind><coef>` (penalized model rollout).

Per task and arm: mean normalized score over episodes per pipeline seed, then
mean over seeds. The gate statistic is the PAIRED per-seed difference
(arm - h0); a bootstrap CI over seeds is shown when >= 3 seeds exist (crude
with 3, informative with 5). The last block counts, per penalty, how many tasks
have arm >= h0 on the seed-mean, which is the pass criterion for gate 1.

    python -m experiments.mode_probe.gates.summarize_sweep --sweep-root $MBORL_DATA_ROOT/mode-probe-gates/penalty-sweep
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

ARM_RE = re.compile(r'^h(?P<h>\d+)(?:_(?P<kind>state|reward)(?P<coef>[\d.eE+-]+))?$')


def load(sweep_root):
    """{task: {arm: {seed: mean normalized score}}}, {task: {arm: {seed: n_episodes}}}, arm metadata, metric."""
    table, episodes, arms, metric = defaultdict(lambda: defaultdict(dict)), defaultdict(lambda: defaultdict(dict)), {}, 'normalized_score'
    for path in sorted(Path(sweep_root).glob('*/seed_*/*/episodes.jsonl')):
        arm = path.parent.name
        m = ARM_RE.match(arm)
        if not m:
            continue
        task, seed = path.parents[2].name, int(path.parents[1].name.split('_')[1])
        rows = [json.loads(l) for l in path.open(encoding='utf-8')]
        scores = [r['normalized_score'] for r in rows if r.get('normalized_score') is not None]
        if not scores:  # environments without a D4RL normalizer (toy): fall back to raw return
            scores, metric = [r['return'] for r in rows], 'return'
        if not scores:
            continue
        table[task][arm][seed] = float(np.mean(scores))
        episodes[task][arm][seed] = len(scores)
        arms[arm] = (int(m['h']), m['kind'], float(m['coef']) if m['coef'] is not None else None)
    return table, episodes, arms, metric


def bootstrap_ci(values, n=5000, seed=2026):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return None
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (n, len(values)), replace=True).mean(-1)
    return tuple(float(x) for x in np.quantile(boot, [.025, .975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep-root', required=True)
    parser.add_argument('--horizon', type=int, default=None, help='only show arms with this horizon (default: all)')
    parser.add_argument('--control', default='h0')
    args = parser.parse_args()

    table, episodes, arms, metric = load(args.sweep_root)
    if not table:
        raise SystemExit(f'no episodes.jsonl under {args.sweep_root}')
    treatment_arms = sorted((a for a in arms if a != args.control and (args.horizon is None or arms[a][0] == args.horizon)),
                            key=lambda a: (arms[a][0], arms[a][2] if arms[a][2] is not None else -1))
    tasks = sorted(table)
    # An arm still being evaluated has fewer episodes than the largest finished one;
    # its mean covers only the first episodes and is NOT comparable yet.
    full_episodes = max(n for t in episodes.values() for a in t.values() for n in a.values())
    complete = lambda task, arm: all(n >= full_episodes for n in episodes[task][arm].values())
    incomplete_any = False

    print(f"control: {args.control} (model-free critic argmax).  cells: seed-mean {metric}  (paired diff vs control)  [n seeds]"
          f"   '!' = still running (< {full_episodes} episodes), ignore")
    header = f"{'task':<30} {args.control:>11} " + " ".join(f"{a:>23}" for a in treatment_arms)
    print(header)
    print('-' * len(header))
    wins = defaultdict(int)
    diffs_by_arm = defaultdict(list)
    for task in tasks:
        control = table[task].get(args.control, {})
        control_ok = bool(control) and complete(task, args.control)
        incomplete_any |= bool(control) and not control_ok
        line = f"{task:<30} " + (f"{np.mean(list(control.values())):>10.1f}{'' if control_ok else '!'}" if control else f"{'-':>11}")
        for arm in treatment_arms:
            runs = table[task].get(arm, {})
            common = sorted(set(runs) & set(control))
            if not runs:
                line += f" {'-':>23}"
                continue
            mean = np.mean(list(runs.values()))
            ok = complete(task, arm) and control_ok
            incomplete_any |= not ok
            flag = '' if ok else '!'
            if common and ok:
                d = [runs[s] - control[s] for s in common]
                md = float(np.mean(d))
                diffs_by_arm[arm].append(md)
                if md >= 0:
                    wins[arm] += 1
                line += f" {mean:>8.1f} ({md:>+6.1f}) [{len(common)}]{flag:1}"
            else:
                line += f" {mean:>8.1f} {'(n/a)':>9}    {flag:1}"
        print(line)
    print('-' * len(header))
    line = f"{'mean over tasks':<30} " + f"{np.mean([np.mean(list(table[t][args.control].values())) for t in tasks if args.control in table[t]]):>10.1f}"
    for arm in treatment_arms:
        means = [np.mean(list(table[t][arm].values())) for t in tasks if arm in table[t]]
        d = diffs_by_arm[arm]
        line += f" {np.mean(means):>8.1f} ({np.mean(d):>+6.1f})     " if means and d else f" {'-':>23}"
    print(line)
    if incomplete_any:
        print("\n! some arms are still running: their cells are excluded from the gate counts and paired differences below.")

    print("\ngate 1: tasks where arm >= control on the seed-mean (pass if this holds on most tasks for some coefficient)")
    for arm in treatment_arms:
        n_tasks = len(diffs_by_arm[arm])
        print(f"  {arm:<20} {wins[arm]}/{n_tasks} tasks;  mean paired diff {np.mean(diffs_by_arm[arm]):>+6.1f}" if n_tasks else f"  {arm:<20} no paired data")

    print("\nper-seed paired differences (arm - control), with bootstrap 95% CI over seeds when >= 3 seeds:")
    for task in tasks:
        control = table[task].get(args.control, {})
        for arm in treatment_arms:
            runs = table[task].get(arm, {})
            common = sorted(set(runs) & set(control))
            if not common or not (complete(task, arm) and complete(task, args.control)):
                continue
            d = [runs[s] - control[s] for s in common]
            ci = bootstrap_ci(d)
            ci_str = f"CI [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else "CI n/a"
            print(f"  {task:<30} {arm:<20} " + " ".join(f"{x:>+6.1f}" for x in d) + f"   mean {np.mean(d):>+6.1f}  {ci_str}")


if __name__ == '__main__':
    main()
