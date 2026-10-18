"""No-STDP random-weight classification baselines for MNIST and EMNIST Letters A-J.

Copy to stdp_synaptic_stress repository root and run there.
Uses the same architecture and soft 2-gram readout as the HW-aware life-cycle tests.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

from tests import hw_stress_core as core
from tests import train_test_sequence_hw_aware as campaign


class TenLetters(torch.utils.data.Subset):
    def __init__(self, base):
        idx = torch.where((base.targets >= 1) & (base.targets <= 10))[0]
        super().__init__(base, idx.tolist())
        self.targets = (base.targets[idx] - 1).clone()  # balancing only; __getitem__ uses 1..10


def datasets_for(name, cfg, data_dir):
    steps = []
    if cfg.crop_size != 28:
        steps.append(transforms.CenterCrop(cfg.crop_size))
    steps.append(transforms.ToTensor())
    transform = transforms.Compose(steps)
    if name == 'mnist':
        return (datasets.MNIST(str(data_dir), train=True, download=True, transform=transform),
                datasets.MNIST(str(data_dir), train=False, download=True, transform=transform),
                [str(i) for i in range(10)])
    tr = datasets.EMNIST(str(data_dir), split='letters', train=True, download=True, transform=transform)
    te = datasets.EMNIST(str(data_dir), split='letters', train=False, download=True, transform=transform)
    return TenLetters(tr), TenLetters(te), list('ABCDEFGHIJ')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True, help='config.json from original 60-cycle campaign')
    p.add_argument('--data-dir', type=Path, default=Path('datasets'))
    p.add_argument('--output-dir', type=Path, default=Path('results/random_weight_baselines'))
    p.add_argument('--weight-max', type=float, nargs='+', default=[0.3, 0.6, 1.0])
    p.add_argument('--assign-limit', type=int, default=5000)
    p.add_argument('--test-limit', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    args = SimpleNamespace(**cfg)
    args.data_dir = str(a.data_dir)
    args.max_retries = int(cfg.get('max_retries', 2))
    args.theta_scale = float(cfg.get('theta_scale', .5))
    args.seed = a.seed
    args.failure_mode = 'none'
    args.remap_method = 'no_remap'
    args.epochs = 0
    args.num_workers = a.num_workers
    torch.set_num_threads(a.threads)
    device = core.choose_device(a.device)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset_name in ('mnist', 'emnist_letters'):
        train, test, names = datasets_for(dataset_name, args, a.data_dir)
        rng_assign = np.random.default_rng(np.random.SeedSequence([a.seed, 11, 0 if dataset_name == 'mnist' else 1]))
        rng_test = np.random.default_rng(np.random.SeedSequence([a.seed, 12, 0 if dataset_name == 'mnist' else 1]))
        assign_ids = campaign.balanced_indices(train.targets, a.assign_limit, rng_assign)
        test_ids = campaign.balanced_indices(test.targets, a.test_limit, rng_test)
        for upper in a.weight_max:
            if not args.w_min <= upper <= 1.0:
                p.error(f'weight maximum {upper} must be between {args.w_min} and 1.0')
            name = f'{dataset_name}_wmax_{upper:g}'.replace('.', 'p')
            stage = a.output_dir / name
            metrics_path = stage / 'metrics.json'
            if metrics_path.is_file() and not a.overwrite:
                print('Skipping existing', stage)
                rows.append({k:v for k,v in json.loads(metrics_path.read_text()).items() if k != 'soft_2gram' and k != 'assignment_retry_stats'})
                continue
            stage.mkdir(parents=True, exist_ok=True)
            core.seed_everything(a.seed)
            network = campaign.fresh_lifecycle_network(args, device)
            # Identical random draws for every upper bound, rescaled by its span.
            gen = torch.Generator(device='cpu').manual_seed(a.seed + 12345)
            mask = network.connection_mask
            with torch.no_grad():
                random_matrix = torch.rand(tuple(mask.shape), generator=gen, dtype=torch.float32)
                new_weights = args.w_min + (upper - args.w_min) * random_matrix.to(device)
                network.input_exc.weight.copy_(torch.where(mask, new_weights, torch.zeros_like(new_weights)))
                network.significant_update_counts.zero_()
                network.failed_synapses.zero_()
                network.cumulative_absolute_changes.zero_()
                network.reset_state()
            np.save(stage/'weights.npy', network.input_exc.weight.detach().cpu().numpy())
            np.save(stage/'assign_indices.npy', assign_ids)
            np.save(stage/'test_indices.npy', test_ids)
            args.dataset = dataset_name
            assign_loader = campaign.subset_loader(train, assign_ids, a.num_workers)
            test_loader = campaign.subset_loader(test, test_ids, a.num_workers)
            # No STDP, no training. Readout assignment is supervised, as in the original runs.
            core.seed_everything(a.seed + 1)
            _, _, pair_counts, neuron_counts, assigned, retry_info = core.build_ngram_tables(
                network, assign_loader, 10, args, device)
            core.seed_everything(a.seed + 2)
            results, confusion = core.evaluate(network, test_loader, pair_counts, neuron_counts, 10, args, device)
            score = results['soft_2gram']
            row = {'dataset':dataset_name, 'weight_min':args.w_min, 'weight_max':upper,
                   'accuracy':score['accuracy'], 'balanced_accuracy':score['balanced_accuracy'],
                   'macro_f1':score['macro_f1'], 'mean_test_spikes':score['mean_excitatory_spikes'],
                   'test_silent_samples':score['silent_samples'], 'assigned':assigned,
                   'tested':score['tested'], 'seed':a.seed,
                   'plasticity':False, 'failed_synapses':0,
                   'theta_scale':args.theta_scale, 'max_retries':args.max_retries}
            metrics_path.write_text(json.dumps({**row, 'soft_2gram':score,
                                               'assignment_retry_stats':retry_info}, indent=2))
            np.save(stage/'soft_2gram_confusion.npy', confusion['soft_2gram'])
            core.plot_confusion(confusion['soft_2gram'], score['accuracy'], names,
                                stage/'soft_2gram_confusion.png', 'Soft 2-gram')
            print(f'{name}: accuracy={score["accuracy"]*100:.2f}% '
                  f'mean spikes={score["mean_excitatory_spikes"]:.1f} '
                  f'silent={score["silent_samples"]}/{score["tested"]}', flush=True)
            rows.append(row)
            with (a.output_dir/'summary.csv').open('w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    fig, ax = plt.subplots(figsize=(8,5))
    for name in ('mnist','emnist_letters'):
        data = sorted([r for r in rows if r['dataset']==name], key=lambda r:r['weight_max'])
        ax.plot([r['weight_max'] for r in data], [100*r['accuracy'] for r in data], 'o-', label=name)
    ax.set(xlabel='Upper bound of uniform initial weights', ylabel='Soft 2-gram accuracy (%)',
           title='Random fixed weights — no STDP', ylim=(0,100))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(a.output_dir/'accuracy_comparison.png', dpi=180); plt.close(fig)
    print('Results saved in', a.output_dir)

if __name__ == '__main__':
    main()
