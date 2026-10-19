"""Compare campaign accuracy, failures and physical wear without hard-coded run names."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='Campaign or suite roots; searched recursively')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--through-cycle', type=int, help='Only include cycles up to this number')
    a = p.parse_args(argv)
    summaries = sorted({f.resolve() for root in a.runs for f in root.rglob('summary.json')})
    if not summaries:
        p.error('No summary.json files found')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    hist, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    combined = []
    for path in summaries:
        cfg = json.loads((path.parent / 'config.json').read_text())
        rows = json.loads(path.read_text())
        rows = [r for r in rows if a.through_cycle is None or r['epoch'] <= a.through_cycle]
        if not rows:
            continue
        label = f"{path.parent.name}: {cfg.get('dataset', 'mnist')}, {cfg.get('failure_mode')}/{cfg.get('remap_method')}, seed {cfg.get('seed', 0)}"
        x = [r['epoch'] for r in rows]
        axes[0].plot(x, [np.nan if r.get('accuracy') is None else r['accuracy']*100 for r in rows], '.-', label=label)
        axes[1].plot(x, [r['failed_fraction']*100 for r in rows], '.-', label=label)
        axes[2].plot(x, [r['cumulative_mean_per_synapse'] for r in rows], '.-', label=label)
        for row in rows:
            combined.append({'run': str(path.parent), **row})
        stage = path.parent / f"{rows[-1]['epoch']:02d}_{cfg.get('dataset', 'mnist')}"
        counts = np.load(stage / 'cumulative_significant_updates.npy')
        mask = np.load(stage / 'connection_mask.npy').astype(bool)
        ax.hist(counts[mask], bins=50, histtype='step', label=f'{label}, cycle {x[-1]}')
    for axis, ylabel in zip(axes, ['Soft 2-gram accuracy (%)', 'Failed physical synapses (%)', 'Mean cumulative updates / synapse']):
        axis.set_ylabel(ylabel)
        axis.grid(alpha=.2)
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, 100)
    axes[-1].set_xlabel('Independent train/assign/test cycle')
    axes[0].legend(fontsize=7)
    ax.set(xlabel='Cumulative significant updates per physical synapse', ylabel='Synapses')
    ax.legend(fontsize=7)
    fig.savefig(a.output_dir / 'comparison.png', dpi=180)
    hist.savefig(a.output_dir / 'stress_histograms.png', dpi=180)
    plt.close('all')
    if combined:
        with (a.output_dir / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in combined for k in row)))
            writer.writeheader()
            writer.writerows(combined)
    print(f'Reports saved in {a.output_dir.resolve()}')
