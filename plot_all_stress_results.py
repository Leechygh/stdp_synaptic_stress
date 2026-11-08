#!/usr/bin/env python3
"""Plot hardware-stress runs under ROOT/{hrs,lrs,mrs}.
Includes optional spread_until_failure runs; differences use paired epochs only.
Requires numpy and matplotlib. Accuracies in summary.json must be fractions.
Run: python plot_all_stress_results.py --root /home/friell/Bureau/stdp_synaptic_stress/stress_5class
Use --show on a desktop to open figures; SSH works without a display.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def discover(root, method, optional=False):
    candidates = []
    for summary in sorted(root.rglob('summary.json')):
        if 'interrupted_cycles' in summary.parts:
            continue
        config = summary.parent / 'config.json'
        cfg = read_json(config) if config.exists() else {}
        if cfg.get('remap_method', '') == method or (not cfg.get('remap_method') and method in str(summary.parent)):
            candidates.append(summary.parent)
    if not candidates and optional:
        return None
    if len(candidates) != 1:
        raise ValueError(f'Expected one {method} run under {root}; found {len(candidates)}. '
                         'Keep exactly one run per strategy under each failure-mode directory.\n'
                         + '\n'.join(map(str, candidates)))
    return candidates[0]


def load_run(root):
    rows = read_json(root / 'summary.json')
    results = {}
    for row in rows:
        epoch = int(row['epoch'])
        if epoch in results:
            raise ValueError(f'Duplicate epoch {epoch} in {root}')
        value = row.get('accuracy')
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Expected fractional accuracy in [0,1], got {value} in {root}')
        results[epoch] = value
    cfg = read_json(root / 'config.json') if (root / 'config.json').exists() else {}
    return results, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/home/friell/Bureau/stdp_synaptic_stress/stress_5class'))
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--through-epoch', type=int, default=30, choices=range(1, 31), metavar='1..30', help='Last epoch to include (default 30; maximum 30)')
    p.add_argument('--show', action='store_true', help='Open saved PNGs with the desktop viewer (requires a graphical session)')
    a = p.parse_args()
    root = a.root.expanduser()
    out = (a.output_dir or root/'all_plots').expanduser()
    modes = tuple(m for m in ('hrs', 'lrs', 'mrs') if (root/m).is_dir())
    methods = ('no_remap', 'spread_stress', 'spread_until_failure')
    if not modes:
        p.error(f'No hrs/lrs/mrs directories under {root}')
    names = {'no_remap': 'No remap', 'spread_stress': 'Spread stress', 'spread_until_failure': 'Spread until failure'}
    colors = {'no_remap': '#D55E00', 'spread_stress': '#0072B2', 'spread_until_failure': '#009E73'}
    runs = {}
    try:
        for mode in modes:
            for method in methods:
                directory = discover(root/mode, method, optional=method == 'spread_until_failure')
                if directory is None:
                    continue
                accuracy, cfg = load_run(directory)
                if cfg.get('failure_mode', mode) != mode:
                    raise ValueError(f'{directory}: failure_mode does not match {mode}')
                rows = {int(r['epoch']): r for r in read_json(directory/'summary.json')}
                if a.through_epoch is not None:
                    accuracy = {e: v for e, v in accuracy.items() if e <= a.through_epoch}
                if not accuracy:
                    raise ValueError(f'No evaluated epochs in {directory}')
                runs[mode, method] = (directory, accuracy, cfg, rows)
                print(f'{mode.upper()} / {names[method]}: {directory} ({len(accuracy)} epochs)')
        pairs = {}
        for mode, method in runs:
            if method == 'no_remap':
                continue
            left, n, nc, _ = runs[mode, 'no_remap']
            right, s, sc, _ = runs[mode, method]
            keys = ('dataset','seed','classes_per_cycle','class_policy','train_limit','assign_limit',
                    'test_limit','failure_after_updates','significant_update_threshold','n_filters',
                    'kernel_size','stride','crop_size','time_steps','max_rate_hz','w_min',
                    'nu_pre','nu_post','theta_scale')
            mismatch = [k for k in keys if k in nc and k in sc and nc[k] != sc[k]]
            if mismatch:
                raise ValueError(f'{mode}: unmatched settings: {mismatch}')
            epochs = sorted(n.keys() & s.keys())
            if not epochs:
                raise ValueError(f'{mode}: no common evaluated epochs')
            skipped = sorted(n.keys() ^ s.keys())
            if skipped:
                print(f'{mode}: difference plot skips unpaired epochs {skipped}')
            verified = 0
            for e in epochs:
                folder = f"{e:02d}_{nc.get('dataset', 'mnist')}"
                lf, rf = left/folder, right/folder
                if (lf/'classes.json').exists() and (rf/'classes.json').exists():
                    if read_json(lf/'classes.json') != read_json(rf/'classes.json'):
                        raise ValueError(f'{mode}: class mismatch at epoch {e}')
                    verified += 1
                for file in ('train_indices.npy','assign_indices.npy','test_indices.npy'):
                    if (lf/file).exists() and (rf/file).exists():
                        if not np.array_equal(np.load(lf/file), np.load(rf/file)):
                            raise ValueError(f'{mode}: {file} differs at epoch {e}')
            if verified < len(epochs):
                print(f'{mode}: class metadata unavailable for some epochs; pairing cannot be fully verified')
            pairs[mode, method] = (np.array(epochs), np.array([100*(s[e]-n[e]) for e in epochs]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(fig, name):
        fig.savefig(out/f'{name}.png', dpi=200, bbox_inches='tight')
        saved.append(out/f'{name}.png')
        plt.close(fig)

    def style(ax):
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel('Epoch / lifecycle')

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for (mode, method), (_, values, _, _) in runs.items():
        epochs = sorted(values)
        ax.plot(epochs, [100*values[e] for e in epochs], color=colors[method],
                linestyle={'hrs': '-', 'lrs': '--', 'mrs': ':'}[mode],
                marker={'hrs': 'o', 'lrs': 's', 'mrs': '^'}[mode],
                ms=3, lw=1.3, label=f'{mode.upper()} — {names[method]}')
    ax.set(title='Accuracy comparison — all runs', ylabel='Accuracy (%)')
    ax.legend(ncol=2)
    style(ax)
    save(fig, 'accuracy_all_runs')

    fig, axes = plt.subplots(3, len(modes), figsize=(6*len(modes), 11), squeeze=False, constrained_layout=True)
    for col, mode in enumerate(modes):
        for method in methods:
            if (mode, method) not in runs:
                continue
            _, values, _, rows = runs[mode, method]
            for row, key, scale, label in ((0, 'accuracy', 100, 'Accuracy (%)'),
                                           (1, 'failed_fraction', 100, 'Failed synapses (%)'),
                                           (2, 'cumulative_mean_per_synapse', 1, 'Mean cumulative updates / synapse')):
                epochs = sorted(e for e in values if rows[e].get(key) is not None)
                axes[row,col].plot(epochs, [scale*rows[e][key] for e in epochs], '.-',
                                   color=colors[method], label=names[method], lw=1.3)
                axes[row,col].set_ylabel(label)
                style(axes[row,col])
        axes[0,col].set_title(mode.upper())
        axes[0,col].legend()
        axes[0,col].set_ylim(0,100)
        axes[1,col].set_ylim(0,100)
    fig.suptitle('Accuracy, failures and synaptic stress')
    save(fig, 'overview')

    comparison_methods = [m for m in methods[1:] if any(method == m for mode, method in pairs)]
    fig, axes = plt.subplots(len(comparison_methods), len(modes),
                             figsize=(8*len(modes), 4.5*len(comparison_methods)),
                             squeeze=False, constrained_layout=True)
    limit = max(1., max(float(np.abs(d).max()) for x,d in pairs.values())*1.35)
    csv_rows = []
    for row, method in enumerate(comparison_methods):
        for col, mode in enumerate(modes):
            ax = axes[row,col]
            if (mode, method) not in pairs:
                ax.axis('off')
                ax.text(.5, .5, f'{mode.upper()}: {names[method]} not available',
                        ha='center', va='center', transform=ax.transAxes)
                continue
            x, delta = pairs[mode, method]
            tie = np.isclose(delta, 0, atol=1e-9, rtol=0)
            wins = (delta > 0) & ~tie
            losses = (delta < 0) & ~tie
            print(f'{mode.upper()} / {names[method]}: mean advantage {delta.mean():+.3f} pp; '
                  f'method wins {wins.sum()}, no remap wins {losses.sum()}, ties {tie.sum()} '
                  f'(paired cycles {x[0]}–{x[-1]})')
            ax.bar(x, delta, width=.72,
                   color=[('#888888' if tie[i] else colors[method] if wins[i] else colors['no_remap'])
                          for i in range(len(x))])
            ax.axhline(0,color='#333333',lw=1)
            for i, e in enumerate(x):
                ax.annotate('0.00' if tie[i] else f'{delta[i]:+.2f}', (e,delta[i]),
                            xytext=(0,4 if delta[i]>=0 else -4),textcoords='offset points',
                            rotation=90,ha='center',va='bottom' if delta[i]>=0 else 'top',fontsize=7)
            ax.set(ylim=(-limit,limit), xlim=(x[0]-1,x[-1]+1),
                   title=f'{mode.upper()} — {names[method]} vs no remap',
                   ylabel='Accuracy difference (percentage points)', xlabel='Epoch / lifecycle')
            ax.set_xticks(x)
            if mode == 'lrs' and method == 'spread_until_failure':
                ax.set_xlim(0, a.through_epoch + 1)
                ax.set_xticks(range(0, a.through_epoch + 1))
            ax.tick_params(axis='x',labelsize=7)
            ax.grid(axis='y',alpha=.2)
            no, other = runs[mode,'no_remap'][1], runs[mode,method][1]
            for i,e in enumerate(x):
                csv_rows.append([mode,method,int(e),100*no[e],100*other[e],delta[i],
                                 'tie' if tie[i] else method if wins[i] else 'no_remap'])
    fig.suptitle('Per-epoch accuracy advantage over no remap\nAbove zero: compared method better; below zero: no remap better',fontsize=14)
    save(fig,'accuracy_difference')
    with (out/'accuracy_difference.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['failure_mode','comparison_method','epoch','no_remap_accuracy_percent',
                    'method_accuracy_percent','method_minus_no_remap_pp','winner'])
        w.writerows(csv_rows)
    combined=[]
    for (mode,method),(directory,values,cfg,rows) in runs.items():
        combined.extend({**rows[e],'run':str(directory),'failure_mode':mode,'remap_method':method} for e in sorted(values))
    with (out/'all_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in combined for k in r)))
        w.writeheader();w.writerows(combined)
    print(f'Saved figures (PNG) and CSV tables in {out.resolve()}')
    print('Differences describe these runs; they do not establish statistical significance.')
    if a.show:
        import os, subprocess
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            print('No graphical display. Download the saved PNG files to view locally.')
        else:
            for path in saved:
                subprocess.run(['xdg-open',str(path)],check=False)


if __name__ == '__main__':
    main()
