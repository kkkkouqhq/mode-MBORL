"""Report pipeline-seed means and PAIRED differences, not pseudoreplicated episodes."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import os
from pathlib import Path

import numpy as np


def confidence_interval(values, seed=2026):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (5000, len(values)), replace=True).mean(-1)
    return tuple(float(x) for x in np.quantile(boot, [.025, .975]))


def summarize(paths, output, plot=True):
    groups, seen = defaultdict(list), set()
    for path in paths:
        with open(path, encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                key = (row['cohort'], row['model'], row['horizon'], row['method'])
                identity = (*key, row['seed'], row['episode'])
                if identity in seen:
                    raise ValueError(f'Duplicate result {identity}; do not double-count copied runs.')
                seen.add(identity)
                groups[key].append(row)
    if not groups:
        raise ValueError('No episode results.')
    summaries, seed_data, paired = [], {}, []
    for key, rows in sorted(groups.items()):
        per_seed = defaultdict(list)
        for row in rows:
            per_seed[row['seed']].append(row)
        seed_means = {s: np.mean([r['return'] for r in rs]) for s, rs in per_seed.items()}
        lo, hi = confidence_interval(list(seed_means.values()))
        summaries.append(dict(cohort=key[0], model=key[1], horizon=key[2], method=key[3],
                              pipeline_seeds=len(seed_means), episodes=len(rows),
                              mean_return=float(np.mean(list(seed_means.values()))), ci_low=lo, ci_high=hi,
                              mean_normalized_score=float(np.mean([np.mean([r['normalized_score'] for r in rs])
                                  for rs in per_seed.values()])) if rows[0]['normalized_score'] is not None else None,
                              success_rate=float(np.mean([np.mean([r['success'] for r in rs])
                                  for rs in per_seed.values()])) if rows[0]['success'] is not None else None))
        seed_data[key] = per_seed
    for key, per_seed in seed_data.items():
        for baseline in ('mixture_action', 'stratified_action'):
            base_key = (*key[:3], baseline)
            if key[3] == baseline or base_key not in seed_data:
                continue
            base = seed_data[base_key]
            if set(per_seed) != set(base):
                raise ValueError('Paired comparison has different training seeds.')
            differences = []
            for seed in sorted(per_seed):
                a = {(r['episode'], r['evaluation_seed']): r['return'] for r in per_seed[seed]}
                b = {(r['episode'], r['evaluation_seed']): r['return'] for r in base[seed]}
                if a.keys() != b.keys():
                    raise ValueError('Paired comparison has different evaluation episodes.')
                differences.append(float(np.mean([a[k] - b[k] for k in a])))
            lo, hi = confidence_interval(differences)
            paired.append(dict(cohort=key[0], model=key[1], horizon=key[2], method=key[3],
                               baseline=baseline, pipeline_seeds=len(differences),
                               mean_return_difference=float(np.mean(differences)), ci_low=lo, ci_high=hi,
                               per_seed_differences=differences))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    payload = dict(summary=summaries, paired=paired,
                   interpretation='95% percentile bootstrap over pipeline-seed means (training and planner RNG). '
                   'CI is unavailable for a single seed and unstable with few seeds. '
                   'Toy results do not establish D4RL performance.')
    (output / 'summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    if plot:
        os.environ.setdefault('MPLCONFIGDIR', str(output / '.mplconfig'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        panels = sorted(set((r['cohort'], r['model'], r['horizon']) for r in summaries))
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.5 * len(panels)), squeeze=False)
        for ax, panel in zip(axes[:, 0], panels):
            rows = [r for r in summaries if (r['cohort'], r['model'], r['horizon']) == panel]
            x = np.arange(len(rows))
            means = np.array([r['mean_return'] for r in rows])
            ax.bar(x, means, color='#466b85')
            for i, r in enumerate(rows):
                if r['ci_low'] is not None:
                    ax.vlines(i, r['ci_low'], r['ci_high'], color='black')
            ax.set_xticks(x, [r['method'].replace('_', '\n') for r in rows], fontsize=9)
            ax.set_ylabel('Episode return (raw reward units)')
            ax.set_xlabel('Decision rule (equal candidate/particle budget per decision)')
            ax.set_title(f'{panel[1]} dynamics | H={panel[2]} | cohort {panel[0]} | '
                         f'{rows[0]["pipeline_seeds"]} pipeline seed(s)')
        fig.text(.01, .005, 'Source: supplied episodes.jsonl files. Bars: mean of seed means. '
                 'Lines: 95% seed-bootstrap CI where available. No performance claim from smoke runs.', fontsize=8)
        fig.tight_layout(rect=(0, .035, 1, 1))
        fig.savefig(output / 'returns.png', dpi=160)
        plt.close(fig)
    return payload
