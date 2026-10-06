#!/usr/bin/env python3
"""Compare saved epoch accuracies across remapping methods, separated by dataset."""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt

METHODS = ('no_remap', 'random', 'spread_stress')
COLORS = {'no_remap': '#4477AA', 'random': '#EE7733', 'spread_stress': '#228833'}


def flatten(data, prefix=''):
    """Read scalar metrics; skip arrays such as confusion matrices."""
    if isinstance(data, dict):
        for key, value in data.items():
            yield from flatten(value, f'{prefix}.{key}' if prefix else str(key))
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        yield prefix, float(data)


def load_records(root, methods, max_epoch=None):
    records = []
    for method in methods:
        directory = root / method
        if not directory.is_dir():
            raise ValueError(f'Missing method directory: {directory}')
        found = 0
        for folder in sorted(directory.iterdir()):
            match = re.fullmatch(r'(\d+)_(.+)', folder.name)
            if not folder.is_dir() or not match:
                continue
            if max_epoch is not None and int(match[1]) > max_epoch:
                continue
            path = folder / 'metrics.json'
            if not path.is_file():
                print(f'Warning: missing {path}')
                continue
            try:
                data = json.loads(path.read_text(encoding='utf-8-sig'))
            except (OSError, ValueError) as exc:
                raise ValueError(f'Cannot read {path}: {exc}') from exc
            metrics = dict(flatten(data))
            failure_metrics = {key: metrics.get(key) for key in ('new_failed_synapses', 'cumulative_failed_synapses', 'failed_fraction')}
            key = 'soft_2gram.accuracy'
            if key not in metrics:
                print(f'Warning: missing {key} in {path}')
                continue
            accuracies = {key: metrics[key]}
            for key, value in accuracies.items():
                if not 0 <= value <= 100:
                    print(f'Warning: ignoring invalid accuracy {key}={value} in {path}')
                    continue
                records.append(dict(method=method, dataset=match[2], epoch=int(match[1]),
                                    metric=key, accuracy=value, source=str(path),
                                    **failure_metrics))
                found += 1
        print(f'{method}: loaded {found} accuracy values')
    if not records:
        raise ValueError('No soft_2gram.accuracy values found in the selected metrics files.')
    # Infer units per metric across all methods and epochs, not separately per value.
    for key in {r['metric'] for r in records}:
        series = [r for r in records if r['metric'] == key]
        scale = 100 if max(r['accuracy'] for r in series) <= 1 else 1
        for record in series:
            record['accuracy_percent'] = record['accuracy'] * scale
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/local_failure/lrs'))
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--accuracy-units', choices=('auto', 'fraction', 'percent'), default='auto',
                        help='auto infers units per metric; override if all values use known units')
    parser.add_argument('--max-epoch', '--stop-epoch', type=int, default=None,
                        help='Include global epochs up to this number (inclusive); default: all epochs')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.max_epoch is not None and args.max_epoch < 1:
        parser.error('--max-epoch must be positive')
    methods = args.methods or [m for m in METHODS if (args.root / m).is_dir()]
    if len(methods) not in (2, 3) or len(set(methods)) != len(methods):
        parser.error('Select two or three distinct methods, or provide their folders under --root.')
    try:
        records = load_records(args.root, methods, args.max_epoch)
    except ValueError as exc:
        parser.error(str(exc))
    if args.accuracy_units != 'auto':
        for record in records:
            record['accuracy_percent'] = record['accuracy'] * (100 if args.accuracy_units == 'fraction' else 1)
            if record['accuracy_percent'] > 100:
                parser.error('Accuracy exceeds 100% with selected units.')
    output_name = 'accuracy_comparison'
    if args.max_epoch is not None:
        output_name += f'_through_epoch_{args.max_epoch}'
    output = args.output_dir or args.root / output_name
    output.mkdir(parents=True, exist_ok=True)
    records.sort(key=lambda r: (r['dataset'], r['metric'], r['method'], r['epoch']))
    with (output / 'accuracies.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for dataset in sorted({r['dataset'] for r in records}):
        subset = [r for r in records if r['dataset'] == dataset]
        metrics = sorted({r['metric'] for r in subset})
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, max(4, 3.5 * len(metrics))),
                                 sharex=True, squeeze=False, layout='constrained')
        for ax, metric in zip(axes[:, 0], metrics):
            for method in methods:
                points = sorted((r for r in subset if r['metric'] == metric and r['method'] == method),
                                key=lambda r: r['epoch'])
                if not points:
                    print(f'Warning: {dataset}/{metric}: no values for {method}')
                    continue
                ax.plot([r['epoch'] for r in points], [r['accuracy_percent'] for r in points],
                        marker='o', linewidth=1.8, color=COLORS[method], label=method)
            ax.set_title('accuracy')
            ax.set_ylabel('Accuracy (%)')
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.25)
            ax.legend()
        epochs = sorted({r['epoch'] for r in subset})
        axes[-1, 0].set_xticks(epochs)
        axes[-1, 0].set_xlabel('Global training epoch (campaign folder number)')
        fig.suptitle(dataset.replace('_', ' '))
        filename = re.sub(r'[^a-zA-Z0-9_-]', '_', dataset)
        path = output / f'accuracy_{filename}.png'
        fig.savefig(path, dpi=220)
        print(f'Saved: {path}')
        if args.no_show:
            plt.close(fig)
    # Synaptic failure plots, using the same epoch records as the accuracy comparison.
    # Deduplicate because one metrics.json can contribute multiple accuracy metrics.
    failure_records = {}
    for r in records:
        failure_records[(r['method'], r['dataset'], r['epoch'])] = r
    failure_records = list(failure_records.values())

    failure_fields = (
        ('new_failed_synapses', 'New failed synapses', 'failures_new'),
        ('cumulative_failed_synapses', 'Cumulative failed synapses', 'failures_cumulative'),
    )
    for field, ylabel, stem in failure_fields:
        available = [r for r in failure_records if r.get(field) is not None]
        if not available:
            print(f'Warning: no {field} values found; skipping failure plot')
            continue
        fig, ax = plt.subplots(figsize=(14, 5), layout='constrained')
        for method in methods:
            points = sorted((r for r in available if r['method'] == method), key=lambda r: r['epoch'])
            if points:
                ax.plot([r['epoch'] for r in points], [r[field] for r in points],
                        marker='o', linewidth=1.8, color=COLORS[method], label=method)
        epochs_f = sorted({r['epoch'] for r in available})
        labels_f = {epoch: sorted({r['dataset'] for r in available if r['epoch'] == epoch})
                    for epoch in epochs_f}
        ax.set_xticks(epochs_f)
        ax.set_xticklabels([str(e) + '\n' + '/'.join(labels_f[e]) for e in epochs_f],
                           rotation=45, ha='right', fontsize=8)
        ax.set_xlabel('Global training epoch and dataset')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} after each epoch')
        ax.grid(alpha=0.25)
        ax.legend()
        path = output / f'{stem}_all_datasets.png'
        fig.savefig(path, dpi=220)
        print(f'Saved: {path}')
        if args.no_show:
            plt.close(fig)

    # Save one row per method/dataset/epoch for direct inspection of failures.
    failure_csv = output / 'synaptic_failures.csv'
    with failure_csv.open('w', newline='', encoding='utf-8') as handle:
        fields = ['method', 'dataset', 'epoch', 'new_failed_synapses',
                  'cumulative_failed_synapses', 'failed_fraction', 'source']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in sorted(failure_records, key=lambda x: (x['epoch'], x['method'])):
            writer.writerow({k: r.get(k) for k in fields})
    print(f'Saved: {failure_csv}')

    # One combined figure: global epoch order across the alternating datasets.
    metrics = sorted({r['metric'] for r in records})
    datasets = sorted({r['dataset'] for r in records})
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '*')
    marker_by_dataset = {name: markers[i % len(markers)] for i, name in enumerate(datasets)}
    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, max(5, 4 * len(metrics))),
                             sharex=True, squeeze=False, layout='constrained')
    epochs = sorted({r['epoch'] for r in records})
    labels = {epoch: sorted({r['dataset'] for r in records if r['epoch'] == epoch})
              for epoch in epochs}
    for ax, metric in zip(axes[:, 0], metrics):
        for method in methods:
            points = sorted((r for r in records if r['metric'] == metric and r['method'] == method),
                            key=lambda r: r['epoch'])
            if not points:
                continue
            ax.plot([r['epoch'] for r in points], [r['accuracy_percent'] for r in points],
                    color=COLORS[method], linewidth=1.8, label=method)
            for dataset in datasets:
                dataset_points = [r for r in points if r['dataset'] == dataset]
                ax.scatter([r['epoch'] for r in dataset_points],
                           [r['accuracy_percent'] for r in dataset_points],
                           color=COLORS[method], marker=marker_by_dataset[dataset], s=55, zorder=3)
        from matplotlib.lines import Line2D
        dataset_handles = [Line2D([], [], color='gray', marker=marker_by_dataset[dataset],
                                  linestyle='None', label=dataset) for dataset in datasets]
        handles, legend_labels = ax.get_legend_handles_labels()
        ax.legend(handles + dataset_handles,
                  legend_labels + datasets, ncol=min(3, len(methods) + len(datasets)))
        ax.set_title('accuracy')
        ax.set_ylabel('Accuracy (%)')
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    axes[-1, 0].set_xticks(epochs)
    axes[-1, 0].set_xticklabels(
        [str(epoch) + '\n' + '/'.join(labels[epoch]) for epoch in epochs],
        rotation=45, ha='right', fontsize=8)
    axes[-1, 0].set_xlabel('Global training epoch and dataset')
    fig.suptitle('Accuracy comparison — all datasets in training order')
    combined_path = output / 'accuracy_all_datasets.png'
    fig.savefig(combined_path, dpi=220)
    print(f'Saved: {combined_path}')
    if args.no_show:
        plt.close(fig)
    print(f'Saved: {output / "accuracies.csv"}')
    if not args.no_show:
        plt.show()
        plt.close('all')


if __name__ == '__main__':
    main()
