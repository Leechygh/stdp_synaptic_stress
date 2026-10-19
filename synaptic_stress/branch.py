#!/usr/bin/env python3
"""Branch a fault-free prefix of an LRS life-cycle run into an HRS run.

Compatible with synaptic_stress run resume format.
Original campaign results are never modified.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

REQUIRED = (
    'metrics.json', 'local_diehl_cook_conductance.pth',
    'cumulative_significant_updates.npy', 'cumulative_absolute_changes.npy',
    'failed_synapses.npy', 'connection_mask.npy',
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--destination', required=True, type=Path)
    ap.add_argument('--through-cycle', type=int, required=True)
    ap.add_argument('--target-cycles', type=int, default=60)
    ap.add_argument('--full-copy', action='store_true',
                    help='Also copy figures and other files from the prefix')
    a = ap.parse_args()
    src, dst = a.source.resolve(), a.destination.resolve()
    if not src.is_dir():
        ap.error(f'Source does not exist: {src}')
    if dst.exists():
        ap.error(f'Destination already exists (will not overwrite): {dst}')
    if src == dst or src in dst.parents or dst in src.parents:
        ap.error('Source and destination must be separate directories')
    if not 1 <= a.through_cycle < a.target_cycles:
        ap.error('Require 1 <= through-cycle < target-cycles')
    cfg = json.loads((src / 'config.json').read_text())
    if cfg.get('failure_mode') != 'lrs':
        ap.error('Source must be an LRS run')
    if cfg.get('full_snn_reset_between_cycles') is not True:
        ap.error('Source does not declare independent life-cycle training')
    rows = json.loads((src / 'summary.json').read_text())
    by_cycle = {int(r['epoch']): r for r in rows}
    if len(by_cycle) != len(rows):
        ap.error('Duplicate cycle numbers in summary')
    stages = []
    for cycle in range(1, a.through_cycle + 1):
        candidates = [p for p in src.glob('*_*') if p.is_dir()
                      and p.name.split('_')[0].isdigit()
                      and int(p.name.split('_')[0]) == cycle]
        if len(candidates) != 1:
            ap.error(f'Expected one directory for cycle {cycle}; found {len(candidates)}')
        stage = candidates[0]
        missing = [name for name in REQUIRED if not (stage / name).is_file()]
        if missing:
            ap.error(f'Missing required files in {stage}: {missing}')
        if cycle not in by_cycle:
            ap.error(f'Missing cycle {cycle} in summary.json')
        metrics = json.loads((stage / 'metrics.json').read_text())
        if int(metrics['epoch']) != cycle:
            ap.error(f'Epoch mismatch for {stage}')
        failures = np.load(stage / 'failed_synapses.npy', allow_pickle=False)
        mask = np.load(stage / 'connection_mask.npy', allow_pickle=False).astype(bool)
        counts = np.load(stage / 'cumulative_significant_updates.npy', allow_pickle=False)
        if failures.shape != mask.shape or counts.shape != mask.shape:
            ap.error(f'Mismatched array shape in {stage}')
        if np.count_nonzero(failures) or int(metrics['cumulative_failed_synapses']) != 0:
            ap.error(f'Cycle {cycle} already has failures; cannot branch fault-free prefix')
        if (counts[mask] >= int(cfg['failure_after_updates'])).any():
            ap.error(f'Cycle {cycle} contains threshold-crossing wear without recorded faults')
        stages.append(stage)
    print(f'Validated {len(stages)} fault-free cycles from {src}')
    print(f'Wear at cycle {a.through_cycle}: '
          f'{int(counts[mask].sum()):,} cumulative significant updates; '
          f'max {int(counts[mask].max())} on any synapse')
    # All validations are finished before touching the destination.
    dst.mkdir(parents=True)
    if (src / 'dataset_manifest.json').exists():
        shutil.copy2(src / 'dataset_manifest.json', dst / 'dataset_manifest.json')
    for stage in stages:
        out = dst / stage.name
        if a.full_copy:
            shutil.copytree(stage, out)
        else:
            out.mkdir()
            for name in (*REQUIRED, 'classes.json', 'train_indices.npy', 'assign_indices.npy', 'test_indices.npy'):
                if (stage / name).exists():
                    shutil.copy2(stage / name, out / name)
    selected = [by_cycle[k] for k in range(1, a.through_cycle + 1)]
    (dst / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    with (dst / 'summary.csv').open('w', newline='') as f:
        fieldnames = list(dict.fromkeys(k for row in selected for k in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    cfg['failure_mode'] = 'hrs'
    cfg['epochs'] = a.target_cycles
    cfg['output_dir'] = str(dst)
    cfg['resume'] = str(dst)
    (dst / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    (dst / 'branch_provenance.json').write_text(json.dumps({
        'source_lrs_run': str(src),
        'inherited_cycles': [1, a.through_cycle],
        'starting_cycle': a.through_cycle + 1,
        'target_cycle': a.target_cycles,
        'original_fault_mode': 'lrs',
        'new_fault_mode': 'hrs',
        'inherited_failed_synapses': 0,
        'note': 'Prefix summary and metrics remain historical LRS records; '
                'the prefix is fault-free so the physical wear state is identical.'
    }, indent=2) + '\n')
    print(f'Created HRS branch: {dst}')
    print(f'Ready to resume at cycle {a.through_cycle + 1} through {a.target_cycles}')

if __name__ == '__main__':
    main()
