#!/usr/bin/env python3
"""Prepare immutable hardware snapshots from a synaptic-stress lifetime campaign.

This script does NOT train the SNN: integration into the existing native
train/assign/test pipeline is necessary to preserve identical neural dynamics.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

CHECKPOINT_FILES = {
    'cumulative_significant_updates': 'cumulative_significant_updates.npy',
    'failed_synapses': 'failed_synapses.npy',
    'connection_mask': 'connection_mask.npy',
}
OPTIONAL_FILES = {
    'cumulative_absolute_changes': 'cumulative_absolute_changes.npy',
    'reference_synapse_wear': 'reference_synapse_wear.npy',
    'reference_field_wear': 'reference_field_wear.npy',
    'physical_field_pixels': 'physical_field_pixels.npy',
    'field_assignment': 'field_assignment.npy',
    'input_routes': 'input_routes.npy',
}

def load_cycle(source, cycle):
    candidates = sorted(
        p for p in source.glob('*_*')
        if p.is_dir()
        and p.name.split('_')[0].isdigit()
        and int(p.name.split('_')[0]) == cycle
    )

    if not candidates:
        raise FileNotFoundError(
            f'Checkpoint for cycle {cycle} not found in {source}'
        )

    d = candidates[0]
    arrays = {}
    for k, filename in CHECKPOINT_FILES.items():
        p = d / filename
        if not p.exists():
            raise FileNotFoundError(f'Required checkpoint field missing: {p}')
        arrays[k] = np.load(p, allow_pickle=False)
    for k, filename in OPTIONAL_FILES.items():
        p = d / filename
        if p.exists():
            arrays[k] = np.load(p, allow_pickle=False)
    return arrays, d

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--cycles', type=int, nargs='+', default=[0,10,20,30,40,50,60])
    ap.add_argument('--failure-mode', choices=['lrs','hrs','mrs'], default='lrs')
    args=ap.parse_args()
    src=args.source.expanduser().resolve()
    out=args.output_dir.expanduser().resolve()
    if src==out: ap.error('Source and output directory must differ')
    out.mkdir(parents=True,exist_ok=True)
    cfg_path = src/'config.json'
    if not cfg_path.exists(): raise FileNotFoundError(cfg_path)
    config=json.loads(cfg_path.read_text())
    if config.get('failure_mode') != args.failure_mode:
        ap.error(f"Failure mode mismatch: source config={config.get('failure_mode')!r}, argument={args.failure_mode!r}")
    (out/'source_config.json').write_text(json.dumps(config, indent=2))
    rows=[]
    template=None
    for cycle in args.cycles:
        if cycle == 0:
            # Validate and derive the correct physical shape from the first saved cycle.
            if template is None:
                first=min([int(p.name.split('_')[0]) for p in src.glob('*_*') if p.name.split('_')[0].isdigit()], default=None)
                if first is None: raise FileNotFoundError('No completed *_mnist checkpoints found')
                template,_=load_cycle(src,first)
            cm=np.asarray(template['connection_mask']).astype(bool)
            arrays={
                'connection_mask': cm,
                'failed_synapses': np.zeros_like(cm, dtype=bool),
                'cumulative_significant_updates': np.zeros_like(template['cumulative_significant_updates']),
            }
            for k in ('cumulative_absolute_changes','reference_field_wear','reference_synapse_wear'):
                if k in template: arrays[k]=np.zeros_like(template[k])
            for k in ('physical_field_pixels','field_assignment','input_routes'):
                if k in template: arrays[k]=template[k].copy()
            origin='synthetic pristine baseline'
        else:
            arrays,folder=load_cycle(src,cycle)
            origin=str(folder)
        mask=np.asarray(arrays['connection_mask']).astype(bool)
        fail=np.asarray(arrays['failed_synapses']).astype(bool)
        wear=np.asarray(arrays['cumulative_significant_updates'])
        if not (mask.shape==fail.shape==wear.shape):
            raise ValueError(f'Cycle {cycle}: mask/fail/wear shape mismatch: {mask.shape}, {fail.shape}, {wear.shape}')
        if np.any(fail & ~mask):
            raise ValueError(f'Cycle {cycle}: failures found outside functional mask')
        if np.any(wear < 0):
            raise ValueError(f'Cycle {cycle}: negative wear values')
        if cycle > 0 and 'failure_after_updates' in config:
            threshold = int(config['failure_after_updates'])
            if np.any(fail & (wear < threshold)):
                print(f'Warning: cycle {cycle} has failed devices below threshold {threshold} in saved wear; inspect remapping semantics.')
        dest=out/f'cycle_{cycle:03d}'
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/'hardware_snapshot.npz', **arrays)
        manifest={'source_campaign':str(src),'source_checkpoint':origin,'cycle':cycle,'failure_mode':args.failure_mode,
            'shape':list(mask.shape),'physical_slots':int(mask.size),'functional_synapses':int(mask.sum()),
            'initial_failures':int((fail&mask).sum()),'initial_failure_fraction':float((fail&mask).sum()/max(1,mask.sum())),
            'saved_fields':sorted(arrays)}
        (dest/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2))
        rows.append({'cycle':cycle,'initial_failures':manifest['initial_failures'],
            'functional_synapses':manifest['functional_synapses'],
            'initial_failure_percent':round(100*manifest['initial_failure_fraction'],4)})
        print(f"Cycle {cycle:3d}: {manifest['initial_failures']:7,d}/{manifest['functional_synapses']:,} failed ({rows[-1]['initial_failure_percent']:.2f}%)")
    with (out/'checkpoint_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    print(f'Snapshots prepared in {out}')

if __name__=='__main__': main()
