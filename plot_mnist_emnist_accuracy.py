#!/usr/bin/env python3
"""Plot original MNIST lifecycle accuracy and EMNIST A-J checkpoint transfer accuracy.

Both series use the soft 2-gram classifier. EMNIST x positions refer to the
*source MNIST aging cycle*, not additional EMNIST training epochs.
"""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def percent(value, source):
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid accuracy in {source}: {value!r}') from exc
    if not 0 <= v <= 100:
        raise ValueError(f'Accuracy out of range in {source}: {v}')
    return 100*v if v <= 1 else v


def read_mnist(root):
    # Numbered cycle folders are authoritative; ignores archived interrupted_cycles.
    results = {}
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        m = re.fullmatch(r'(\d+)_mnist', folder.name)
        if not m:
            continue
        cycle = int(m.group(1))
        path = folder / 'metrics.json'
        if not path.is_file():
            print(f'Warning: skipping cycle {cycle}: missing {path}')
            continue
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        value = data.get('soft_2gram', {}).get('accuracy')
        if value is None:
            value = data.get('accuracy')
        if value is None:
            print(f'Warning: skipping cycle {cycle}: no accuracy in {path}')
            continue
        if cycle in results:
            raise ValueError(f'Duplicate MNIST cycle {cycle}')
        results[cycle] = percent(value, path)
    if not results:
        raise ValueError(f'No numbered *_mnist/metrics.json directories found in {root}')
    return results


def read_emnist(root):
    # Per-cycle JSON takes precedence; summary CSV is supported as a fallback.
    results = {}
    for path in sorted(root.glob('cycle_*/metrics.json')):
        match = re.fullmatch(r'cycle_(\d+)', path.parent.name)
        if not match:
            continue
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        cycle = int(data.get('cycle', int(match.group(1))))
        if cycle != int(match.group(1)):
            raise ValueError(f'Cycle mismatch in {path}')
        value = data.get('soft_2gram', {}).get('accuracy')
        if value is None:
            value = data.get('accuracy')
        if value is None:
            print(f'Warning: skipping EMNIST checkpoint {cycle}: no accuracy in {path}')
            continue
        results[cycle] = percent(value, path)
    if not results:
        path = root / 'summary.csv'
        if not path.is_file():
            raise ValueError(f'No EMNIST metrics.json files or summary.csv in {root}')
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('cycle') and row.get('accuracy'):
                    cycle = int(row['cycle'])
                    results[cycle] = percent(row['accuracy'], path)
    if not results:
        raise ValueError(f'No EMNIST accuracy records in {root}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mnist-run', type=Path, required=True,
                        help='Original 60-cycle MNIST campaign containing 01_mnist etc.')
    parser.add_argument('--emnist-run', type=Path, required=True,
                        help='EMNIST transfer evaluation directory containing cycle_000 etc.')
    parser.add_argument('--output', type=Path, default=Path('results/mnist_vs_emnist_accuracy.png'))
    parser.add_argument('--max-cycle', type=int, default=None)
    parser.add_argument('--title', default='MNIST aging vs EMNIST Letters A–J transfer')
    args = parser.parse_args()
    mnist = read_mnist(args.mnist_run)
    emnist = read_emnist(args.emnist_run)
    if args.max_cycle is not None:
        mnist = {k:v for k,v in mnist.items() if k <= args.max_cycle}
        emnist = {k:v for k,v in emnist.items() if k <= args.max_cycle}
    if not mnist or not emnist:
        raise ValueError('No points remaining after --max-cycle filtering.')

    mx, my = zip(*sorted(mnist.items()))
    ex, ey = zip(*sorted(emnist.items()))
    fig, ax = plt.subplots(figsize=(10, 5.7), constrained_layout=True)
    ax.plot(mx, my, '-', linewidth=2, color='#1f77b4', label='MNIST → MNIST (every cycle)')
    ax.scatter(mx, my, s=14, color='#1f77b4', zorder=3)
    ax.plot(ex, ey, '-o', linewidth=2, markersize=6, color='#d62728',
            label='MNIST-aged hardware → EMNIST Letters A–J')
    ax.set(xlabel='MNIST hardware-aging cycle / inherited checkpoint',
           ylabel='Soft 2-gram test accuracy (%)', title=args.title)
    ax.set_ylim(0, 100)
    ax.set_xlim(left=0, right=max(max(mx), max(ex)))
    ax.set_xticks(sorted(set([0, *range(10, max(max(mx), max(ex))+1, 10), *ex])))
    ax.grid(True, alpha=0.25)
    ax.legend(loc='best')
    ax.text(0.01, -0.17,
            'EMNIST points: one fresh 10k/5k/5k training/evaluation run per inherited MNIST checkpoint.\n'
            'MNIST points: independent 10k/5k/5k lifecycle runs; both use soft 2-gram readout.',
            transform=ax.transAxes, fontsize=8, va='top')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches='tight')
    plt.close(fig)
    csv_path = args.output.with_suffix('.csv')
    with csv_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_mnist_cycle', 'mnist_accuracy_percent', 'emnist_letters_aj_accuracy_percent'])
        for cycle in sorted(mnist.keys() | emnist.keys()):
            writer.writerow([cycle, mnist.get(cycle, ''), emnist.get(cycle, '')])
    print(f'MNIST: {len(mnist)} cycles ({min(mx)}–{max(mx)})')
    print(f'EMNIST: {len(emnist)} checkpoints ({", ".join(map(str,ex))})')
    print(f'Saved plot: {args.output}')
    print(f'Saved data: {csv_path}')

if __name__ == '__main__':
    main()
