"""Compare soft 1-gram and 2-gram voting on identical frozen spike recordings."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from . import core
from .campaign import fresh_lifecycle_network, subset_loader, atomic_json


def predict_soft_1gram(sequence, neuron_counts):
    """Each spike votes with its neuron's assignment-time class distribution."""
    counts = np.asarray(neuron_counts, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    frequency = np.bincount(sequence, minlength=len(counts))
    votes = frequency @ probabilities
    return int(votes.argmax()), votes


@torch.no_grad()
def compare_readouts(network, loader, pair_counts, neuron_counts, classes, args, device):
    n_classes = len(classes)
    matrices = {name: np.zeros((n_classes, n_classes), dtype=np.int64)
                for name in ('soft_1gram', 'soft_2gram')}
    no_vote = {name: np.zeros(n_classes, dtype=np.int64) for name in matrices}
    non_silent = {name: np.zeros_like(matrix) for name, matrix in matrices.items()}
    voted = {name: np.zeros_like(matrix) for name, matrix in matrices.items()}
    silent = np.zeros(n_classes, dtype=np.int64)
    rows = []
    with core.frozen_theta(network):
        for image, label in tqdm(loader, desc='Soft 1-gram / 2-gram comparison'):
            sequence, retries = core.run_evaluation_sample(network, image, args, device)
            original_label = int(label.item())
            target = args.label_map[original_label]
            silent[target] += int(not sequence)
            predictions = {
                'soft_1gram': predict_soft_1gram(sequence, neuron_counts),
                'soft_2gram': core.predict_2gram(sequence, pair_counts, neuron_counts, n_classes, True)[:2],
            }
            row = {'true_class': original_label, 'spikes': len(sequence),
                   'active_neurons': len(set(sequence)), 'retries': retries,
                   'silent': not sequence}
            for name, (prediction, votes) in predictions.items():
                has_votes = bool(votes.sum() > 0)
                matrices[name][target, prediction] += 1
                no_vote[name][target] += int(not has_votes)
                if sequence:
                    non_silent[name][target, prediction] += 1
                if has_votes:
                    voted[name][target, prediction] += 1
                row[name + '_prediction'] = int(classes[prediction])
                row[name + '_no_decision'] = not has_votes
            rows.append(row)
    metrics = {}
    for name, matrix in matrices.items():
        scored = core.classification_metrics(voted[name])
        metrics[name] = {
            **core.classification_metrics(matrix),
            'no_vote_samples': int(no_vote[name].sum()),
            'no_vote_by_true_class': dict(zip(map(str, classes), map(int, no_vote[name]))),
            'non_silent': core.classification_metrics(non_silent[name]),
            'with_votes': scored,
            'accuracy_counting_no_decision_as_wrong': scored['correct'] / max(int(matrix.sum()), 1),
        }
    return metrics, matrices, rows, dict(zip(map(str, classes), map(int, silent)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True,
                   help='Saved cycle directory or its local_diehl_cook_conductance.pth')
    p.add_argument('--data-dir', type=Path, help='Override the saved dataset location')
    p.add_argument('--output-dir', type=Path, help='Default: CYCLE/readout_comparison; must be empty')
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default=None)
    p.add_argument('--threads', type=int)
    p.add_argument('--retry-rate-multiplier', type=float, default=1.0,
                   help='Multiply image input rate after each silent attempt; >1 rebuilds assignment tables')
    p.add_argument('--max-retries', type=int,
                   help='Silent retries after the first attempt; default inherits checkpoint')
    p.add_argument('--theta-scale', type=float,
                   help='Override evaluation adaptive-theta scale (>=0); rebuild assignment readouts')
    p.add_argument('--rebuild-assignment', action='store_true',
                   help='Always regenerate 1/2-gram assignment counts under current evaluation settings')
    cli = p.parse_args(argv)
    if cli.theta_scale is not None and (not math.isfinite(cli.theta_scale) or cli.theta_scale < 0):
        p.error('--theta-scale must be finite and >= 0')
    if not math.isfinite(cli.retry_rate_multiplier) or cli.retry_rate_multiplier < 1:
        p.error('--retry-rate-multiplier must be finite and >= 1')
    if cli.max_retries is not None and cli.max_retries < 0:
        p.error('--max-retries must be nonnegative')
    checkpoint_path = cli.checkpoint
    if checkpoint_path.is_dir():
        checkpoint_path /= 'local_diehl_cook_conductance.pth'
    stage = checkpoint_path.parent
    # The user's own campaign checkpoint contains NumPy assignment tables.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if any(key not in checkpoint for key in ('pair_counts', 'neuron_counts', 'model_state_dict', 'args')):
        p.error('Requires a completed train/assign/test checkpoint with saved assignment counts')
    args = argparse.Namespace(**checkpoint['args'])
    if cli.data_dir is not None:
        args.data_dir = cli.data_dir
    args.train_only = False
    saved_retries = args.max_retries
    args.retry_rate_multiplier = cli.retry_rate_multiplier
    if cli.max_retries is not None:
        args.max_retries = cli.max_retries
    saved_scale = float(checkpoint.get('evaluation_theta', {}).get('scale', args.theta_scale))
    scale = saved_scale if cli.theta_scale is None else cli.theta_scale
    theta_changed = scale != saved_scale
    retry_changed = cli.retry_rate_multiplier != 1.0 or args.max_retries != saved_retries
    rebuild = theta_changed or retry_changed or cli.rebuild_assignment
    if args.dataset == 'nmnist' and retry_changed:
        p.error('Rate-boost retries apply to Poisson-coded MNIST/KMNIST, not N-MNIST events')
    try:
        highest_rate = args.max_rate_hz * cli.retry_rate_multiplier ** args.max_retries
    except OverflowError:
        p.error('Retry rate schedule is too large')
    if not math.isfinite(highest_rate) or (retry_changed and highest_rate > 1000):
        p.error('Retry rates must be finite and <= 1000 Hz for 1 ms encoding')
    args.device = cli.device or getattr(args, 'device', 'cpu')
    args.threads = cli.threads or getattr(args, 'threads', 2)
    if args.threads <= 0 or cli.threads == 0:
        p.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    device = core.choose_device(args.device)
    classes = list(map(int, checkpoint.get('selected_classes', getattr(args, 'selected_classes', list(range(10))))))
    args.label_map = {label: i for i, label in enumerate(classes)}
    counts = np.asarray(checkpoint['neuron_counts'], dtype=np.float64)
    network = fresh_lifecycle_network(args, device)
    if counts.shape != (network.n_neurons, len(classes)) or not np.isfinite(counts).all() or (counts < 0).any():
        p.error('Invalid assignment neuron counts')
    network.load_state_dict(checkpoint['model_state_dict'])
    network.eval()
    network.reset_state()
    # Checkpoints store original training theta, restored after evaluation.
    # Changing the scale affects both training-free neuron/pair assignment and testing.
    network.exc_neurons.theta.mul_(scale)
    train, test, _ = core.make_datasets(args)
    if args.dataset == 'nmnist':
        manifest = next((path for path in (stage/'dataset_manifest.json', stage.parent/'dataset_manifest.json') if path.exists()), None)
        if manifest is None or json.loads(manifest.read_text())['test'] != test.files:
            p.error('N-MNIST test file ordering does not match the saved manifest')
    ids = np.load(stage/'test_indices.npy', allow_pickle=False)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids) or (ids < 0).any() or (ids >= len(test)).any():
        p.error('Invalid saved test indices')
    targets = np.asarray(test.targets)[ids]
    if not np.isin(targets, classes).all():
        p.error('Saved test labels do not match checkpoint classes')
    if cli.output_dir is not None:
        out = cli.output_dir
    elif theta_changed:
        tag = format(scale, 'g').replace('.', 'p')
        out = stage / f'readout_theta_{tag}'
    elif cli.rebuild_assignment:
        out = stage / 'readout_assignment_rebuilt'
    else:
        out = stage / ('readout_rate_boost' if retry_changed else 'readout_comparison')
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory must be empty: {out}')
    loader = subset_loader(test, ids, getattr(args, 'num_workers', 0))
    epoch = int(checkpoint['epoch'])
    pair_counts = checkpoint['pair_counts']
    assignment_stats = None
    if rebuild:
        assign_ids = np.load(stage/'assign_indices.npy', allow_pickle=False)
        if (assign_ids.ndim != 1 or not np.issubdtype(assign_ids.dtype, np.integer)
                or not len(assign_ids) or (assign_ids < 0).any() or (assign_ids >= len(train)).any()
                or not np.isin(np.asarray(train.targets)[assign_ids], classes).all()):
            p.error('Invalid saved assignment indices or labels')
        assign_loader = subset_loader(train, assign_ids, getattr(args, 'num_workers', 0))
        core.seed_everything(args.seed + epoch * 3 + 1)
        _, _, pair_counts, counts, _, assignment_stats = core.build_ngram_tables(
            network, assign_loader, len(classes), args, device)
    core.seed_everything(args.seed + epoch * 3 + 2)
    metrics, matrices, rows, silent = compare_readouts(
        network, loader, pair_counts, counts, classes, args, device)
    rebuild_reasons = (['theta scale'] if theta_changed else []) + (['retry policy'] if retry_changed else [])
    if cli.rebuild_assignment:
        rebuild_reasons.append('explicit request')
    result = {'checkpoint': str(checkpoint_path.resolve()), 'theta_scale': scale,
              'checkpoint_theta_scale': saved_scale,
              'selected_classes': classes,
              'assignment_tables': 'rebuilt with ' + ' and '.join(rebuild_reasons) if rebuild else 'reused from checkpoint',
              'assignment_rebuild_reasons': rebuild_reasons,
              'assignment_retry_stats': assignment_stats,
              'retry_rate_multiplier': args.retry_rate_multiplier,
              'max_retries': args.max_retries,
              'attempt_rates_hz': [args.max_rate_hz * args.retry_rate_multiplier ** i
                                   for i in range(args.max_retries + 1)],
              'silent_samples': sum(silent.values()),
              'retried_samples': sum(row['retries'] > 0 for row in rows),
              'total_retries': sum(row['retries'] for row in rows),
              'silent_by_true_class': silent,
              'zero_vote_policy': 'For legacy accuracy, argmax returns first selected class. No-decision metrics are also reported.',
              **metrics}
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out/'metrics.json', result)
    for row, index in zip(rows, ids):
        row['test_index'] = int(index)
    core.save_csv(rows, out/'predictions.csv')
    for name, matrix in matrices.items():
        np.save(out/f'{name}_confusion.npy', matrix)
        core.plot_confusion(matrix, metrics[name]['accuracy'], list(map(str, classes)),
                            out/f'{name}_confusion.png', name.replace('_', ' ').capitalize())
        print(f"{name}: {metrics[name]['accuracy']:.2%}; "
              f"no-vote samples: {metrics[name]['no_vote_samples']}; "
              f"no-decision counted wrong: {metrics[name]['accuracy_counting_no_decision_as_wrong']:.2%}")
    print(f"Silent test samples: {sum(silent.values())}/{len(rows)}; theta scale: {scale}")
    print(f'Saved comparison to {out}')


if __name__ == '__main__':
    main()
