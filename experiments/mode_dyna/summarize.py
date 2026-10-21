"""Aggregate phase-1 runs: arm x learner table with seed means, bootstrap CIs and synthetic-data diagnostics.

Usage:
    python -m experiments.mode_dyna.summarize --output $MBORL_DATA_ROOT/mode-dyna/phase1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ['A', 'bc10', 'bc50', 'lom', 'lomq', 'C', 'D', 'E', 'M1r-b0', 'M1r-b0.5', 'M1r-b1', 'M1r-fork', 'M1-b0', 'M1-n20', 'M1-n5', 'M1-data', 'M1-b0.1', 'M1-b0.5', 'M1-b1', 'M1-fork', 'M1real-b0', 'M1real-b1', 'M1real-fork', 'B']


def ci(values, rng, n=2000):
    v = np.asarray(values, float)
    if len(v) < 2:
        return (float('nan'), float('nan'))
    means = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--paired-ref', default=None, help='arm name; print same-seed paired differences of every arm against it')
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    rows = {}
    for path in sorted(Path(args.output).glob('*/*/seed_*.json')):
        r = json.loads(path.read_text())
        rows.setdefault((r['arm'], r['learner']), []).append(r)
    if not rows:
        raise SystemExit(f'no runs under {args.output}')
    keys = sorted(rows, key=lambda k: (ORDER.index(k[0].split('+')[0].split('~')[0]) if k[0].split('+')[0].split('~')[0] in ORDER else 99, k[0], k[1]))
    print(f"{'arm':<14} {'learner':<7} {'seeds':>5} {'score':>7} {'CI95':>17} {'return':>7} {'reach':>6} {'coll':>5} | "
          f"{'hier':>7} | {'syn.coll':>8} {'switch':>7} {'ood_p90':>8} {'goal':>6} | {'err@5':>6} {'err@20':>6} {'trueColl':>8} {'rGap':>6} {'unc':>5} {'sup':>5}")
    for arm, learner in keys:
        rs = rows[(arm, learner)]
        score = [r['final']['normalized'] for r in rs]
        lo, hi = ci(score, rng)
        hier = [r['final'].get('hier_normalized') for r in rs if 'hier_normalized' in r['final']]
        d = [r['synthetic_diagnostics'] for r in rs if r.get('synthetic_diagnostics')]
        dm = lambda k: (f"{np.mean([x[k] for x in d if k in x and x[k] == x[k]]):.3f}" if d and any(k in x for x in d) else '-')
        rep = [x for x in d if 'replay_state_error' in x]
        re = lambda k: (f"{np.mean([x['replay_state_error'][k] for x in rep if k in x['replay_state_error']]):.3f}" if rep else '-')
        rk = lambda k: (f"{np.mean([x[k] for x in rep]):.3f}" if rep else '-')
        print(f"{arm:<14} {learner:<7} {len(rs):>5} {np.mean(score):>7.1f} [{lo:>7.1f}, {hi:>7.1f}] "
              f"{np.mean([r['final']['ret'] for r in rs]):>7.1f} {np.mean([r['final']['reach'] for r in rs]):>6.2f} "
              f"{np.mean([r['final']['collisions'] for r in rs]):>5.1f} | "
              f"{(f'{np.mean(hier):>7.1f}' if hier else f'{chr(45):>7}')} | {dm('collision_rate'):>8} {dm('fork_entry_switch_rate'):>7} "
              f"{dm('ood_distance_p90'):>8} {dm('goal_rate'):>6} | {re('5'):>6} {re('20'):>6} {rk('replay_true_collision_rate'):>8} {rk('replay_reward_gap_mean'):>6} "
              f"{dm('mean_unc'):>5} {dm('mean_support'):>5}")
    if args.paired_ref:
        print(f"\npaired same-seed differences vs {args.paired_ref} (score; mean [bootstrap 95% CI], wins):")
        for arm, learner in keys:
            ref = {r['seed']: r['final']['normalized'] for r in rows.get((args.paired_ref, learner), [])}
            cur = {r['seed']: r['final']['normalized'] for r in rows[(arm, learner)]}
            common = sorted(set(ref) & set(cur))
            if len(common) < 2 or arm == args.paired_ref:
                continue
            d = np.array([cur[s] - ref[s] for s in common])
            lo, hi = ci(d, rng)
            print(f"  {arm:<22} {learner:<7} {d.mean():>6.1f} [{lo:>6.1f}, {hi:>6.1f}]  wins {(d > 0).sum()}/{len(d)}")
        hd = [(arm, learner, rs) for (arm, learner), rs in rows.items() if 'hier_decisions_per_episode' in rs[0]['final']]
        if hd:
            print("\nhierarchical deployment: decisions / switches per episode")
            for arm, learner, rs in hd:
                print(f"  {arm:<22} {learner:<7} decisions {np.mean([r['final']['hier_decisions_per_episode'] for r in rs]):6.1f}  "
                      f"switches {np.mean([r['final']['hier_switches_per_episode'] for r in rs]):5.1f}  hier {np.mean([r['final']['hier_normalized'] for r in rs]):6.1f}")
    print('\nscore = 100 * (return - data mean) / (optimal route - data mean); hier = hierarchical deployment of M1 (hyper-Q + oracle styles)\n'
          'err@k = open-loop replay error of the synthetic action sequences in the true env (phase 2 only); trueColl = collisions the true env\n'
          'would have produced on those sequences; rGap = synthetic reward - true reward (positive = model optimism)')


if __name__ == '__main__':
    main()
