"""Independent EMNIST Letters A-J learning trials on MNIST-aged physical hardware snapshots.

Run as: python3 -m tests.run_emnist_letters_transfer --snapshots ... --output-dir ...
Does not modify the source MNIST campaign or snapshot archives.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tests import hw_stress_core as core
from tests import train_test_sequence_hw_aware as campaign
from torch.utils.data import Subset
from torchvision import datasets, transforms

SCIENTIFIC_KEYS = ('crop_size','kernel_size','stride','n_filters','time_steps',
                   'max_rate_hz','w_min','nu_pre','nu_post','theta_plus','tau',
                   'tau_theta','tau_trace','exc_threshold','inh_threshold',
                   'exc','local_inhibition','theta_scale','max_retries',
                   'significant_update_threshold','failure_mode',
                   'failure_after_updates','remap_method','seed')

class TenLetterSubset(Subset):
    """Index-preserving 10-letter subset with zero-based targets for balancing.

    __getitem__ deliberately returns the original torchvision labels 1..10,
    which hw_stress_core.build_ngram_tables/evaluate convert to 0..9.
    """
    def __init__(self, base):
        chosen = torch.where((base.targets >= 1) & (base.targets <= 10))[0]
        super().__init__(base, chosen.tolist())
        self.targets = (base.targets[chosen] - 1).clone()


def make_letters_datasets(args):
    transform_steps = []
    if args.crop_size != 28:
        transform_steps.append(transforms.CenterCrop(args.crop_size))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)
    common = dict(root=str(args.data_dir), download=True, transform=transform, split='letters')
    train = TenLetterSubset(datasets.EMNIST(train=True, **common))
    test = TenLetterSubset(datasets.EMNIST(train=False, **common))
    return train, test, [chr(ord('A')+i) for i in range(10)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshots', required=True, type=Path,
                        help='Directory produced by prepare_kmnist_transfer.py')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--data-dir', default='datasets', type=Path)
    parser.add_argument('--cycles', type=int, nargs='+', default=[0,10,20,30,40,50,60])
    parser.add_argument('--train-limit', type=int, default=10000)
    parser.add_argument('--assign-limit', type=int, default=5000)
    parser.add_argument('--test-limit', type=int, default=5000)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--stress-save-every', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true', help='Rerun previously finished trials')
    a = parser.parse_args(argv)
    a.snapshots = a.snapshots.resolve()
    a.output_dir = a.output_dir.resolve()
    if a.output_dir == a.snapshots or a.output_dir == a.snapshots.parent:
        parser.error('Output must not replace source snapshots')
    if not (a.snapshots / 'source_config.json').is_file():
        parser.error('Missing source_config.json in snapshot directory')
    cfg = json.loads((a.snapshots / 'source_config.json').read_text())
    missing = [key for key in SCIENTIFIC_KEYS if key not in cfg]
    if missing:
        parser.error('Source configuration missing required parameters: '+', '.join(missing))
    if cfg['failure_mode'] not in ('lrs','hrs'):
        parser.error('Source must use permanent LRS or HRS faults')
    for k in SCIENTIFIC_KEYS:
        setattr(a, k, cfg[k])
    a.dataset = 'emnist_letters'
    a.epochs = 1
    a.train_only = False
    a.stop_on_failure = False
    for k in ('train_limit','assign_limit','test_limit'):
        if getattr(a,k) <= 0 or getattr(a,k)%10:
            parser.error(f'{k} must be positive and divisible by 10')
    torch.set_num_threads(a.threads)
    device = core.choose_device(a.device)
    core.seed_everything(a.seed)
    train, test, names = make_letters_datasets(a)
    # Identical EMNIST Letters examples and exposure order for all starting hardware states.
    rngs = [np.random.default_rng(np.random.SeedSequence([a.seed, 0, j])) for j in range(3)]
    train_ids = campaign.balanced_indices(train.targets, a.train_limit, rngs[0])
    assign_ids = campaign.balanced_indices(train.targets, a.assign_limit, rngs[1])
    test_ids = campaign.balanced_indices(test.targets, a.test_limit, rngs[2])
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for label, indices in (('train',train_ids),('assign',assign_ids),('test',test_ids)):
        filename = a.output_dir / (label+'_indices.npy')
        if filename.exists() and not np.array_equal(np.load(filename), indices):
            raise ValueError('Existing subset indices differ: '+str(filename))
        np.save(filename, indices)
    with (a.output_dir/'experiment_config.json').open('w') as f:
        json.dump({'source_config':cfg,'dataset':'emnist_letters_aj', 'protocol':'independent fresh SNN on inherited physical state',
                   'cycles':a.cycles,'train_limit':a.train_limit,'assign_limit':a.assign_limit,
                   'test_limit':a.test_limit,'seed':a.seed,'remapping_rule':'recompute from inherited wear and EMNIST Letters training activity',
                   'snapshots':str(a.snapshots)}, f, indent=2)
    for cycle in a.cycles:
        snap_dir = a.snapshots / f'cycle_{cycle:03d}'
        snap_file = snap_dir / 'hardware_snapshot.npz'
        if not snap_file.is_file():
            raise FileNotFoundError(snap_file)
        stage = a.output_dir / f'cycle_{cycle:03d}'
        if (stage/'metrics.json').exists() and not a.overwrite:
            print(f'Cycle {cycle}: results exist; skipping (use --overwrite to rerun)')
            continue
        stage.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        network = campaign.fresh_lifecycle_network(a, device)
        physical = network.connection_mask.detach().cpu().numpy().astype(bool)
        with np.load(snap_file, allow_pickle=False) as z:
            required = ('connection_mask','failed_synapses','cumulative_significant_updates',
                        'cumulative_absolute_changes')
            if any(key not in z.files for key in required):
                raise ValueError(f'Incomplete snapshot {snap_file}: need {required}')
            if not np.array_equal(z['connection_mask'].astype(bool), physical):
                raise ValueError('Snapshot physical connectivity incompatible with network')
            failed = z['failed_synapses']
            wear = z['cumulative_significant_updates']
            absol = z['cumulative_absolute_changes']
            if failed.dtype != np.bool_ or not np.issubdtype(wear.dtype, np.integer):
                raise ValueError('Fault and stress state dtypes must be boolean/integer')
            for key, val in (('failed_synapses',failed),('significant_update_counts',wear),
                             ('cumulative_absolute_changes',absol)):
                target = getattr(network,key)
                if val.shape != tuple(target.shape) or not np.isfinite(val).all() or (val[~physical]!=0).any():
                    raise ValueError(f'Invalid {key} shape/values in snapshot')
                if key!='failed_synapses' and (val<0).any():
                    raise ValueError(f'Negative accumulated state: {key}')
                with torch.no_grad():
                    target.copy_(torch.as_tensor(val, device=device, dtype=target.dtype))
            if np.any(failed & ~physical):
                raise ValueError('Faults outside physical synapses')
        with torch.no_grad():
            failure_locations = network.failed_synapses & network.connection_mask
            network.input_exc.weight[failure_locations] = 1.0 if a.failure_mode == 'lrs' else a.w_min
        network.reset_state()
        initial_failed = int(failed[physical].sum())
        np.save(stage/'initial_failed_synapses.npy',failed)
        np.save(stage/'initial_cumulative_significant_updates.npy',wear)
        # Same algorithm as main life-cycle runner; compute new EMNIST Letters A-J routing for spread_stress.
        mode = 'no_remap' if cycle == 0 else a.remap_method
        routing = campaign.local_routing(network, train, train_ids, mode, a.seed+cycle)
        network.set_input_routes(routing['input_routes'])
        for key, value in routing.items():
            np.save(stage/(key+'.npy'),value)
        train_loader = campaign.subset_loader(train,train_ids,a.num_workers)
        assign_loader = campaign.subset_loader(train,assign_ids,a.num_workers)
        test_loader = campaign.subset_loader(test,test_ids,a.num_workers)
        initial_counts = network.significant_update_counts.cpu().numpy().copy()
        initial_abs = float(network.cumulative_absolute_changes.sum())
        a.output_dir = stage
        core.seed_everything(a.seed)  # matched Poisson stream and initial network parameters
        print(f'EMNIST Letters A-J transfer cycle {cycle}: initial failures {initial_failed:,}/{physical.sum():,}; '
              f'train/assign/test {len(train_ids)}/{len(assign_ids)}/{len(test_ids)}', flush=True)
        history = core.train_unsupervised(network, train_loader, a, device)
        train_sec = time.perf_counter()-started
        original_theta = network.exc_neurons.theta.detach().clone()
        with torch.no_grad():
            network.exc_neurons.theta.mul_(a.theta_scale)
        try:
            core.seed_everything(a.seed+1)
            pair_labels, neuron_labels, pair_counts, neuron_counts, n_assigned, retry_stats = (
                core.build_ngram_tables(network,assign_loader,10,a,device))
            core.seed_everything(a.seed+2)
            evaluations, matrices = core.evaluate(network,test_loader,pair_counts,neuron_counts,10,a,device)
        finally:
            with torch.no_grad():
                network.exc_neurons.theta.copy_(original_theta)
            network.reset_state()
        result = evaluations['soft_2gram']
        final_failed = network.failed_synapses.cpu().numpy()
        final_counts = network.significant_update_counts.cpu().numpy()
        row = {'cycle':cycle, 'dataset':'emnist_letters_aj','remap_method':mode,
               'accuracy':result['accuracy'], 'balanced_accuracy':result['balanced_accuracy'],
               'macro_f1':result['macro_f1'], 'initial_failed_synapses':initial_failed,
               'initial_failure_fraction':initial_failed/int(physical.sum()),
               'new_failed_synapses':int((final_failed & ~failed & physical).sum()),
               'final_failed_synapses':int(final_failed[physical].sum()),
               'final_failure_fraction':float(final_failed[physical].mean()),
               'initial_significant_updates':int(initial_counts[physical].sum()),
               'letters_significant_updates':int((final_counts-initial_counts)[physical].sum()),
               'final_significant_updates':int(final_counts[physical].sum()),
               'letters_absolute_weight_change':float(network.cumulative_absolute_changes.sum())-initial_abs,
               'mean_train_spikes':history[0]['mean_excitatory_spikes'],
               'mean_test_spikes':result['mean_excitatory_spikes'],
               'training_seconds':train_sec, 'total_seconds':time.perf_counter()-started,
               'train_samples':len(train_ids),'assign_samples':n_assigned,'test_samples':result['tested'],
               'theta_scale':a.theta_scale, 'failure_mode':a.failure_mode}
        np.save(stage/'final_failed_synapses.npy',final_failed)
        np.save(stage/'final_cumulative_significant_updates.npy',final_counts)
        np.save(stage/'letters_incremental_updates.npy',final_counts-initial_counts)
        np.save(stage/'weights.npy', network.input_exc.weight.detach().cpu().numpy())
        np.save(stage/'soft_2gram_confusion.npy',matrices['soft_2gram'])
        core.save_csv(history, stage/'training_history.csv')
        core.plot_confusion(matrices['soft_2gram'],result['accuracy'],names,
                            stage/'soft_2gram_confusion.png','Soft 2-gram')
        core.plot_local_maps(network,network.failed_synapses.float(),stage/'failed_synapse_heatmaps.png',
                             'Inherited + new permanent faults',400,'Reds')
        core.plot_local_maps(network,network.significant_update_counts,stage/'cumulative_stress_heatmaps.png',
                             'Cumulative physical wear after EMNIST Letters A-J',400,'magma')
        with (stage/'metrics.json').open('w') as f:
            json.dump({**row,'soft_2gram':result,'assignment_retry_stats':retry_stats},f,indent=2)
        # Save completed trial for independent reproducibility.
        torch.save({'model_state_dict':network.state_dict(), 'dataset':'emnist_letters_aj',
                    'cycle':cycle,'metrics':row,'pair_counts':pair_counts,'neuron_counts':neuron_counts},
                   stage/'local_diehl_cook_conductance.pth')
        print(f'Cycle {cycle}: EMNIST Letters A-J accuracy {row["accuracy"]:.3%}, faults '
              f'{initial_failed:,} -> {row["final_failed_synapses"]:,}',flush=True)
        a.output_dir = stage.parent
        summarize(a.output_dir)
    summarize(a.output_dir)

def summarize(root):
    rows = [json.loads(p.read_text()) for p in sorted(root.glob('cycle_*/metrics.json'))]
    if not rows:
        return
    columns = ['cycle','accuracy','balanced_accuracy','initial_failed_synapses',
               'initial_failure_fraction','new_failed_synapses','final_failed_synapses',
               'final_failure_fraction','letters_significant_updates','mean_train_spikes',
               'mean_test_spikes','training_seconds','total_seconds']
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(sorted(rows,key=lambda x:x['cycle']))
    rows.sort(key=lambda x:x['cycle'])
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    ax.plot([r['cycle'] for r in rows],[100*r['accuracy'] for r in rows],'-o')
    ax.set(xlabel='Source MNIST aging cycle',ylabel='EMNIST Letters A-J soft 2-gram accuracy (%)',
           title='EMNIST Letters A-J learning on MNIST-aged hardware',ylim=(0,100))
    ax.grid(alpha=.25)
    fig.savefig(root/'emnist_letters_accuracy_vs_cycle.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    ax.plot([100*r['initial_failure_fraction'] for r in rows],[100*r['accuracy'] for r in rows],'-o')
    ax.set(xlabel='Inherited functional synapses stuck (%)',ylabel='EMNIST Letters A-J soft 2-gram accuracy (%)',
           title='EMNIST Letters A-J transfer versus inherited hardware damage',ylim=(0,100))
    ax.grid(alpha=.25)
    fig.savefig(root/'emnist_letters_accuracy_vs_initial_failures.png',dpi=180)
    plt.close(fig)

if __name__ == '__main__':
    main()
