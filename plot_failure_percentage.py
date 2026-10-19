#!/usr/bin/env python3
"""Plot failed functional synapses (%) by cycle for no-remap vs spread-stress."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def find_campaign(root, method):
    """Find a campaign in either flat or nested results layouts.

    Flat:   <root>/no_remap_60cycles_10k_100filters_stress0005/
    Nested: <root>/no_remap/<campaign_name>/
    Also accepts <root>/no_remap/ itself if it contains cycle folders.
    """
    if not root.is_dir():
        raise FileNotFoundError(f'Missing failure-mode directory: {root}')

    def is_campaign(path):
        return path.is_dir() and any(path.glob('*_mnist/metrics.json'))

    candidates = []
    direct = root / method
    if is_campaign(direct):
        candidates.append(direct)
    if direct.is_dir():
        candidates.extend(p for p in direct.iterdir() if is_campaign(p))
    candidates.extend(p for p in root.glob(method + '_*') if is_campaign(p))
    # Deduplicate paths when layouts overlap.
    candidates = sorted(set(candidates))
    if not candidates:
        raise FileNotFoundError(
            f'No {method} campaign with *_mnist/metrics.json found in {root}. '
            f'Try --{method.replace("_", "-")} PATH.'
        )
    if len(candidates) > 1:
        names = '\n  '.join(str(p) for p in candidates)
        raise ValueError(
            f'Multiple {method} campaigns found:\n  {names}\n'
            f'Specify --{method.replace("_", "-")} PATH to choose one.'
        )
    return candidates[0]


def load_campaign(folder):
    points = {}
    stages = []
    for stage in folder.iterdir():
        match = re.fullmatch(r'(\d+)_mnist', stage.name) if stage.is_dir() else None
        if match and (stage / 'metrics.json').exists():
            stages.append((int(match.group(1)), stage))
    if not stages:
        raise ValueError(f'No numbered MNIST stages with metrics.json in {folder}')
    stages.sort()
    first_mask = stages[0][1] / 'connection_mask.npy'
    if not first_mask.is_file():
        raise FileNotFoundError(f'Need connection mask for denominator: {first_mask}')
    functional_count = int(np.load(first_mask, allow_pickle=False).astype(bool).sum())
    if functional_count == 0:
        raise ValueError(f'Empty connection mask in {first_mask}')
    for cycle, stage in stages:
        data = json.loads((stage / 'metrics.json').read_text(encoding='utf-8-sig'))
        failures = data.get('cumulative_failed_synapses')
        if failures is None:
            failure_path = stage / 'failed_synapses.npy'
            if not failure_path.exists():
                raise ValueError(f'Missing failure count and mask for cycle {cycle}: {stage}')
            failures = int(np.count_nonzero(np.load(failure_path, allow_pickle=False)))
        failures = int(failures)
        if not 0 <= failures <= functional_count:
            raise ValueError(f'Invalid cumulative failures at {stage}: {failures}/{functional_count}')
        points[cycle] = 100.0 * failures / functional_count
    if 0 not in points:
        points[0] = 0.0
    return dict(sorted(points.items())), functional_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failure-mode', choices=['lrs', 'hrs'], required=True)
    p.add_argument('--results-root', type=Path, default=Path('results/hw_failure'))
    p.add_argument('--no-remap', type=Path, help='Override auto-detected no-remap campaign directory')
    p.add_argument('--spread-stress', type=Path, help='Override auto-detected spread-stress directory')
    p.add_argument('--output', type=Path, help='PNG path (default: results/graphs/<mode>_failure_percent.png)')
    p.add_argument('--max-cycle', type=int, default=None)
    a = p.parse_args()
    base = a.results_root / a.failure_mode
    campaigns = {
        'No remap': a.no_remap or find_campaign(base, 'no_remap'),
        'Spread stress': a.spread_stress or find_campaign(base, 'spread_stress'),
    }
    outfile = a.output or Path('results/graphs') / f'{a.failure_mode}_failure_percent.png'
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
    rows = []
    for label, folder in campaigns.items():
        values, total = load_campaign(folder)
        if a.max_cycle is not None:
            values = {cycle: pct for cycle, pct in values.items() if cycle <= a.max_cycle}
        if not values:
            raise ValueError(f'No data available for {label}')
        xs, ys = zip(*values.items())
        ax.plot(xs, ys, linewidth=2.2, label=label)
        rows.extend((label, int(cycle), float(pct), total) for cycle, pct in values.items())
        print(f'{label}: {folder} | {total:,} functional synapses | cycle {xs[-1]}: {ys[-1]:.2f}% failed')
    ax.set(xlabel='Training cycle', ylabel='Failed functional synapses (%)',
           title=f'{a.failure_mode.upper()} synaptic failures — no remap vs spread stress')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(outfile, dpi=220)
    plt.close(fig)
    with outfile.with_suffix('.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['method', 'cycle', 'failed_percent', 'functional_synapses'])
        writer.writerows(sorted(rows, key=lambda r: (r[1], r[0])))
    print(f'Saved: {outfile} and {outfile.with_suffix(".csv")}')


if __name__ == '__main__':
    main()
