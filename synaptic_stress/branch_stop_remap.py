"""Reuse a spread-stress prefix, then stop remapping after the first failure cycle."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from .branch import REQUIRED


def create_branch(source, destination, target_cycles, through_cycle=None):
    src, dst = Path(source).resolve(), Path(destination).resolve()
    if not src.is_dir():
        raise ValueError(f"Source does not exist: {src}")
    if dst.exists() or src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("Destination must be new and separate from the source")
    cfg = json.loads((src / 'config.json').read_text())
    if cfg.get('remap_method') != 'spread_stress':
        raise ValueError('Source must use spread_stress')
    if cfg.get('failure_mode') not in ('lrs', 'mrs', 'hrs'):
        raise ValueError('Source must have permanent failures enabled')
    if cfg.get('full_snn_reset_between_cycles') is not True:
        raise ValueError('Source must use independent life-cycle training')
    single_cycle = (src / 'metrics.json').is_file()
    if single_cycle:
        metrics = json.loads((src / 'metrics.json').read_text())
        cycle = metrics.get('epoch')
        if type(cycle) is not int or cycle < 1 or cfg.get('epoch') != cycle:
            raise ValueError('Invalid cycle number or cycle/config mismatch')
        if metrics.get('cumulative_failed_synapses') != 0:
            raise ValueError('Single-cycle source must be fault-free; cannot establish first failure from one failed cycle')
        if through_cycle is not None and through_cycle != cycle:
            raise ValueError('--through-cycle must match the supplied cycle folder')
        if target_cycles <= cycle:
            raise ValueError('target-cycles must exceed the supplied cycle number')
        rows = [{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}]
        cutoff, first_failure = cycle, None
    else:
        rows = json.loads((src / 'summary.json').read_text())
        if not rows or [r['epoch'] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError('Source summary must contain contiguous ordered cycles starting at 1')
        first_failure = next((r['epoch'] for r in rows if r['cumulative_failed_synapses'] > 0), None)
        cutoff = through_cycle if through_cycle is not None else (first_failure or len(rows))
        if not 1 <= cutoff <= len(rows) or target_cycles <= cutoff:
            raise ValueError('Require 1 <= through-cycle <= saved cycles and target-cycles > through-cycle')
        if first_failure is not None and cutoff > first_failure:
            raise ValueError('Cannot inherit cycles after the first failure: they already remapped again')
    manifest = src / 'dataset_manifest.json'
    if single_cycle and not manifest.exists():
        manifest = src.parent / 'dataset_manifest.json'
    if cfg.get('dataset') == 'nmnist' and not manifest.is_file():
        raise ValueError('N-MNIST requires dataset_manifest.json beside the cycle folder or inside it')
    stages = []
    previous_counts = previous_failed = previous_mask = None
    for row in rows[:cutoff]:
        cycle = row['epoch']
        candidates = [src] if single_cycle else [p for p in src.iterdir() if p.is_dir() and
                      p.name.split('_')[0].isdigit() and int(p.name.split('_')[0]) == cycle]
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one directory for cycle {cycle}')
        stage = candidates[0]
        if any(not (stage / name).is_file() for name in REQUIRED):
            raise ValueError(f'Incomplete checkpoint: {stage}')
        metrics = json.loads((stage / 'metrics.json').read_text())
        for key in ('epoch', 'accuracy', 'cumulative_failed_synapses', 'cumulative_significant_updates'):
            if metrics.get(key) != row.get(key):
                raise ValueError(f'Summary/metrics mismatch for {key}: {stage}')
        mask = np.load(stage / 'connection_mask.npy', allow_pickle=False)
        counts = np.load(stage / 'cumulative_significant_updates.npy', allow_pickle=False)
        failed = np.load(stage / 'failed_synapses.npy', allow_pickle=False)
        changes = np.load(stage / 'cumulative_absolute_changes.npy', allow_pickle=False)
        if mask.dtype != np.bool_ or failed.dtype != np.bool_ or not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f'Invalid physical array dtypes: {stage}')
        for a in (counts, failed, changes):
            if a.shape != mask.shape or not np.isfinite(a).all() or (a < 0).any() or a[~mask].any():
                raise ValueError(f'Invalid physical arrays: {stage}')
        if int(counts.sum()) != row['cumulative_significant_updates'] or int(failed.sum()) != row['cumulative_failed_synapses']:
            raise ValueError(f'Physical arrays disagree with metrics: {stage}')
        if not np.array_equal(failed, mask & (counts >= cfg['failure_after_updates'])):
            raise ValueError(f'Failure mask disagrees with wear threshold: {stage}')
        if previous_mask is not None:
            if not np.array_equal(mask, previous_mask) or (counts < previous_counts).any() or (previous_failed & ~failed).any():
                raise ValueError(f'Physical history is not persistent: {stage}')
        previous_counts, previous_failed, previous_mask = counts, failed, mask
        stages.append(stage)
    # Validate everything before creating the independent output directory.
    dst.mkdir(parents=True)
    for stage in stages:
        if single_cycle:
            out = dst / f"{cutoff:02d}_{cfg.get('dataset', 'mnist')}"
            out.mkdir()
            # Copy only the state needed by resume, avoiding diagnostic figures.
            for name in (*REQUIRED, 'config.json'):
                shutil.copy2(stage / name, out / name)
        else:
            shutil.copytree(stage, dst / stage.name)
    if manifest.is_file():
        shutil.copy2(manifest, dst / 'dataset_manifest.json')
    selected = rows[:cutoff]
    (dst / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    with (dst / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in selected for k in row)))
        writer.writeheader()
        writer.writerows(selected)
    cfg.update(remap_method='spread_until_failure', epochs=target_cycles,
               output_dir=str(dst), resume=str(dst), stop_on_failure=False)
    (dst / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    provenance = dict(source=str(src), inherited_through_cycle=cutoff,
                      single_cycle_source=single_cycle,
                      first_failure_cycle=first_failure if first_failure and first_failure <= cutoff else None,
                      strategy='spread_until_failure', after_failure_routing='identity',
                      note='Historical prefix is unchanged. Only physical wear and faults are restored; SNN weights reset each cycle.')
    (dst / 'branch_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Copied cycles {cutoff if single_cycle else 1}..{cutoff}; resume cycles {cutoff + 1}..{target_cycles}: {dst}')
    return provenance


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Complete spread-stress run OR one fault-free cycle folder')
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--target-cycles', type=int, default=30)
    p.add_argument('--through-cycle', type=int, help='Optional earlier prefix; default includes first failure cycle, or all saved cycles if fault-free')
    a = p.parse_args(argv)
    try:
        create_branch(a.source, a.destination, a.target_cycles, a.through_cycle)
    except (ValueError, OSError, KeyError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
