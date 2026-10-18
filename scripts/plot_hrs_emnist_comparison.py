#!/usr/bin/env python3
"""Plot HRS MNIST-aging and EMNIST Letters A-J transfer comparisons.

Loads the standard XX_mnist/metrics.json and cycle_XXX/metrics.json files.
Optional --lrs-* paths add polarity comparisons. Never alters input files.
"""
import argparse
import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def percent(value):
    value = float(value)
    return value * 100 if value <= 1 else value


def read(root, kind):
    pattern = re.compile(r'(\d+)_mnist' if kind == 'mnist' else r'cycle_(\d+)')
    values = {}
    for folder in root.iterdir():
        match = pattern.fullmatch(folder.name) if folder.is_dir() else None
        if not match or not (folder / 'metrics.json').is_file():
            continue
        cycle = int(match.group(1))
        data = json.loads((folder / 'metrics.json').read_text())
        soft = data.get('soft_2gram') or {}
        acc = soft.get('accuracy', data.get('accuracy'))
        if acc is None:
            raise ValueError(f'Missing accuracy in {folder}')
        row = {'accuracy': percent(acc)}
        for key in ('initial_failed_synapses', 'final_failed_synapses',
                    'initial_failure_fraction','final_failure_fraction',
                    'letters_significant_updates','new_failed_synapses',
                    'cumulative_failed_synapses','failed_fraction',
                    'cumulative_significant_updates'):
            if key in data and data[key] is not None:
                row[key] = float(data[key])
        if kind == 'mnist':
            counts = folder / 'cumulative_significant_updates.npy'
            failed = folder / 'failed_synapses.npy'
            mask = folder / 'connection_mask.npy'
            if counts.is_file():
                row['total_wear'] = float(np.load(counts, mmap_mode='r').sum())
            if failed.is_file() and mask.is_file():
                ff = np.load(failed, mmap_mode='r')
                mm = np.load(mask, mmap_mode='r')
                row['failure_percent'] = 100 * np.count_nonzero(ff & mm) / np.count_nonzero(mm)
        else:
            frac = row.get('initial_failure_fraction')
            if frac is not None:
                row['failure_percent'] = 100 * frac
        values[cycle] = row
    if not values:
        raise ValueError(f'No completed {kind} records in {root}')
    return values


def plot(series, path, title, ylabel, field='accuracy', ylim=None):
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    all_cycles = set()
    plotted = False
    for label, data, style in series:
        points = [(c, v[field]) for c, v in sorted(data.items()) if field in v]
        if not points:
            continue
        x, y = zip(*points)
        ax.plot(x, y, label=label, linewidth=2, **style)
        all_cycles.update(x)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set(title=title, xlabel='MNIST hardware-aging cycle / inherited checkpoint', ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, max(all_cycles))
    ax.set_xticks([0, *range(10, max(all_cycles) + 1, 10)])
    ax.grid(alpha=.25)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('Saved', path)


def scatter(series, path):
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    seen = False
    for label, data, style in series:
        points = [(r['failure_percent'], r['accuracy']) for r in data.values() if 'failure_percent' in r]
        if not points:
            continue
        xx, yy = zip(*points)
        ax.plot(xx, yy, label=label, linewidth=2, **style)
        seen = True
    if not seen:
        plt.close(fig)
        return
    ax.set(xlabel='Inherited failed functional synapses (%) for EMNIST; current failures for MNIST',
           ylabel='Soft 2-gram accuracy (%)', title='Accuracy versus synaptic failures', ylim=(0, 100))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print('Saved', path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('hrs_mnist_no_remap','hrs_mnist_spread_stress', 'hrs_emnist_no_remap', 'hrs_emnist_spread_stress',
                 'lrs_mnist_no_remap','lrs_mnist_spread_stress','lrs_emnist_no_remap','lrs_emnist_spread_stress'):
        p.add_argument('--'+name.replace('_','-'), type=Path,
                       required=name.startswith('hrs_'))
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    a = {}
    for mode in ('hrs','lrs'):
        for ds in ('mnist', 'emnist'):
            for method in ('no_remap', 'spread_stress'):
                name = '_'.join((mode, ds, method))
                path = getattr(args, name)
                if path is not None:
                    a[name] = read(path, ds)
    hrs_mn = [('HRS MNIST · '+m.replace('_',' '), a['hrs_mnist_'+m], {'marker':None}) for m in ('no_remap','spread_stress')]
    hrs_em = [('HRS EMNIST A–J · '+m.replace('_',' '), a['hrs_emnist_'+m], {'marker':'o'}) for m in ('no_remap','spread_stress')]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plot(hrs_mn, out/'hrs_mnist_two_methods.png', 'HRS · MNIST learning under accumulated failures', 'Accuracy (%)', ylim=(0,100))
    plot(hrs_em, out/'hrs_emnist_two_methods.png', 'HRS · EMNIST learning on MNIST-aged hardware', 'Accuracy (%)', ylim=(0,100))
    plot(hrs_mn+hrs_em, out/'hrs_all_four_accuracy.png', 'HRS · MNIST and EMNIST A–J', 'Accuracy (%)', ylim=(0,100))
    for m in ('no_remap','spread_stress'):
        plot([x for x in hrs_mn+hrs_em if x[0].endswith(m.replace('_',' '))],
             out/f'hrs_{m}_mnist_vs_emnist.png', f'HRS · {m} · MNIST vs EMNIST A–J', 'Accuracy (%)', ylim=(0,100))
    plot(hrs_mn, out/'hrs_mnist_failures_vs_cycle.png', 'HRS · accumulated failures', 'Failed functional synapses (%)', field='failure_percent')
    plot(hrs_mn, out/'hrs_mnist_cumulative_stress.png', 'HRS · cumulative significant STDP updates', 'Cumulative significant updates', field='total_wear')
    scatter(hrs_em, out/'hrs_emnist_accuracy_vs_inherited_failures.png')
    for ds in ('mnist','emnist'):
        combined = []
        for mode in ('lrs','hrs'):
            for method in ('no_remap','spread_stress'):
                key = f'{mode}_{ds}_{method}'
                if key in a:
                    combined.append((f'{mode.upper()} · {method.replace("_"," ")}', a[key],
                                     {'marker':'o' if ds=='emnist' else None, 'linestyle':'-' if mode=='hrs' else '--'}))
        if len(combined)>2:
            plot(combined,out/f'{ds}_hrs_vs_lrs_accuracy.png',
                 f'{ds.upper()} · HRS versus LRS', 'Accuracy (%)', ylim=(0,100))
            scatter(combined,out/f'{ds}_hrs_vs_lrs_accuracy_vs_failures.png')
    with (out/'all_runs.csv').open('w',newline='') as f:
        fields = ['mode','dataset','method','cycle','accuracy_percent','failure_percent','total_wear',
                  'initial_failed_synapses','final_failed_synapses','letters_significant_updates']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key, data in sorted(a.items()):
            mode, ds, method = key.split('_',2)
            for cycle, row in sorted(data.items()):
                writer.writerow(dict(mode=mode,dataset=ds,method=method,cycle=cycle,
                                     accuracy_percent=row['accuracy'], failure_percent=row.get('failure_percent',''),
                                     total_wear=row.get('total_wear',''),
                                     initial_failed_synapses=row.get('initial_failed_synapses',''),
                                     final_failed_synapses=row.get('final_failed_synapses',''),
                                     letters_significant_updates=row.get('letters_significant_updates','')))
    print('Saved',out/'all_runs.csv')

if __name__=='__main__': main()
