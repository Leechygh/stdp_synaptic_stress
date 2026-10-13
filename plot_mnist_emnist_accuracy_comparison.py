#!/usr/bin/env python3
"""Compare MNIST life-cycle and EMNIST Letters A-J transfer accuracies.

Four-series comparison mode generates all-four, MNIST-only, EMNIST-only and per-method PNGs
and an aligned CSV. Supports a legacy single-campaign mode too.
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


def accuracy_percent(value, source):
    try:
        v = float(value)
    except (ValueError, TypeError) as e:
        raise ValueError(f'Invalid accuracy {value!r} in {source}') from e
    if not 0 <= v <= 100:
        raise ValueError(f'Accuracy outside 0..100: {v} in {source}')
    # Matches the original plotter: fractional accuracy => percentage.
    return 100 * v if v <= 1 else v


def extract_accuracy(data, source):
    nested = data.get('soft_2gram')
    value = nested.get('accuracy') if isinstance(nested, dict) else None
    if value is None:
        value = data.get('accuracy')
    return None if value is None else accuracy_percent(value, source)


def read_mnist(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    values = {}
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r'(\d+)_mnist', folder.name)
        if not folder.is_dir() or not match:
            continue
        cycle = int(match.group(1))
        p = folder / 'metrics.json'
        if not p.exists():
            print(f'Warning: no metrics in {p}')
            continue
        value = extract_accuracy(json.loads(p.read_text(encoding='utf-8-sig')), p)
        if value is None:
            print(f'Warning: no accuracy in {p}')
            continue
        if cycle in values:
            raise ValueError(f'Duplicate cycle {cycle} in {root}')
        values[cycle] = value
    if not values:
        raise ValueError(f'No numbered *_mnist/metrics.json records in {root}')
    return values


def read_emnist(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    values = {}
    for p in sorted(root.glob('cycle_*/metrics.json')):
        match = re.fullmatch(r'cycle_(\d+)', p.parent.name)
        if not match:
            continue
        data = json.loads(p.read_text(encoding='utf-8-sig'))
        cycle = int(match.group(1))
        if int(data.get('cycle', cycle)) != cycle:
            raise ValueError(f'Mismatched cycle in {p}')
        value = extract_accuracy(data, p)
        if value is not None:
            values[cycle] = value
    # Fill missing cycles from summary CSV if present.
    p = root / 'summary.csv'
    if p.exists():
        with p.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('cycle') and row.get('accuracy'):
                    cycle = int(row['cycle'])
                    values.setdefault(cycle, accuracy_percent(row['accuracy'], p))
    if not values:
        raise ValueError(f'No EMNIST checkpoint metrics or summary.csv in {root}')
    return values


def plot_curves(curves, title, destination, x_max=None):
    # (label, values, color, marker)
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    all_cycles = set()
    for label, values, color, marker in curves:
        if not values:
            continue
        xs, ys = zip(*sorted(values.items()))
        all_cycles.update(xs)
        ax.plot(xs, ys, linestyle='-', marker=marker, markersize=5 if marker else 0,
                linewidth=2, color=color, label=label)
    if not all_cycles:
        raise ValueError(f'No data available for {destination}')
    right = x_max if x_max is not None else max(all_cycles)
    ax.set(xlim=(0, max(1, right)), ylim=(0, 100),
           xlabel='MNIST hardware-aging cycle / inherited checkpoint',
           ylabel='Soft 2-gram test accuracy (%)', title=title)
    ax.set_xticks(sorted(set([0, *range(10, right+1, 10),
                              *(c for c in all_cycles if c % 10 == 0)])))
    ax.grid(alpha=.25)
    ax.legend(loc='best')
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {destination}')


def save_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(data)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source_mnist_cycle', *keys])
        for cycle in sorted(set().union(*(v.keys() for v in data.values()))):
            writer.writerow([cycle, *(data[k].get(cycle, '') for k in keys)])
    print(f'Saved {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnist-no-remap', type=Path)
    p.add_argument('--mnist-spread-stress', type=Path)
    p.add_argument('--emnist-no-remap', type=Path)
    p.add_argument('--emnist-spread-stress', type=Path)
    p.add_argument('--output-dir', type=Path, default=Path('results/emnist_letters_transfer/comparison'))
    p.add_argument('--max-cycle', type=int)
    # Backwards compatible original single-run invocation
    p.add_argument('--mnist-run', type=Path)
    p.add_argument('--emnist-run', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    new_mode = any((args.mnist_no_remap, args.mnist_spread_stress,
                    args.emnist_no_remap, args.emnist_spread_stress))
    if new_mode:
        if not all((args.mnist_no_remap, args.mnist_spread_stress,
                    args.emnist_no_remap, args.emnist_spread_stress)):
            p.error('Four-curve mode requires all four --mnist/--emnist no-remap/spread-stress paths.')
        raw = {
            'mnist_no_remap': read_mnist(args.mnist_no_remap),
            'mnist_spread_stress': read_mnist(args.mnist_spread_stress),
            'emnist_no_remap': read_emnist(args.emnist_no_remap),
            'emnist_spread_stress': read_emnist(args.emnist_spread_stress),
        }
        datasets = {name: {k:v for k,v in values.items()
                           if args.max_cycle is None or k <= args.max_cycle}
                    for name, values in raw.items()}
        for name, values in datasets.items():
            if not values:
                raise ValueError(f'No points in {name} after filtering')
            print(f'{name}: {len(values)} points; cycles {min(values)}–{max(values)}')
        mn_nr = ('MNIST · no remap', datasets['mnist_no_remap'], '#1f77b4', None)
        mn_ss = ('MNIST · spread stress', datasets['mnist_spread_stress'], '#ff7f0e', None)
        em_nr = ('EMNIST A–J · no remap', datasets['emnist_no_remap'], '#d62728', 'o')
        em_ss = ('EMNIST A–J · spread stress', datasets['emnist_spread_stress'], '#2ca02c', 's')
        directory = args.output_dir
        plot_curves([mn_nr, mn_ss, em_nr, em_ss], 'MNIST aging and EMNIST Letters transfer · both strategies',
                    directory/'all_four_accuracy.png', args.max_cycle)
        plot_curves([mn_nr, mn_ss], 'MNIST classification · no remap vs spread stress',
                    directory/'mnist_two_methods_accuracy.png', args.max_cycle)
        plot_curves([em_nr, em_ss], 'EMNIST Letters A–J transfer · no remap vs spread stress',
                    directory/'emnist_two_methods_accuracy.png', args.max_cycle)
        plot_curves([mn_ss, em_ss], 'Spread stress · MNIST vs EMNIST Letters A–J',
                    directory/'spread_stress_mnist_vs_emnist_accuracy.png', args.max_cycle)
        plot_curves([mn_nr, em_nr], 'No remap · MNIST vs EMNIST Letters A–J',
                    directory/'no_remap_mnist_vs_emnist_accuracy.png', args.max_cycle)
        save_csv(directory/'all_four_accuracy.csv', {k+'_percent':v for k,v in datasets.items()})
    else:
        if args.mnist_run is None or args.emnist_run is None:
            p.error('Provide --mnist-run and --emnist-run, or all four comparison paths.')
        mnist = read_mnist(args.mnist_run)
        emnist = read_emnist(args.emnist_run)
        if args.max_cycle is not None:
            mnist = {k:v for k,v in mnist.items() if k <= args.max_cycle}
            emnist = {k:v for k,v in emnist.items() if k <= args.max_cycle}
        if not mnist or not emnist:
            raise ValueError('No points after filtering')
        out = args.output or Path('results/mnist_vs_emnist_accuracy.png')
        plot_curves([('MNIST → MNIST', mnist, '#1f77b4', None),
                     ('MNIST-aged → EMNIST A–J', emnist, '#d62728', 'o')],
                    'MNIST aging vs EMNIST Letters A–J transfer', out, args.max_cycle)
        save_csv(out.with_suffix('.csv'), {'mnist_accuracy_percent':mnist,
                                           'emnist_letters_aj_accuracy_percent':emnist})


if __name__ == '__main__':
    main()
