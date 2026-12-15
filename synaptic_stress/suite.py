"""Run a matched Cartesian product sequentially to avoid CPU oversubscription."""
import argparse
from pathlib import Path
import subprocess
import sys
import shlex


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=['none', 'lrs', 'hrs', 'mrs'], default=['none', 'lrs', 'hrs'])
    p.add_argument('--methods', nargs='+', choices=['no_remap', 'random', 'spread_stress', 'spread_until_failure'], default=['no_remap', 'random', 'spread_stress'])
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a, extra = p.parse_known_args(argv)
    if extra[:1] == ['--']:
        extra = extra[1:]
    forbidden = ['--seed', '--failure-mode', '--remap-method', '--output-dir', '--resume']
    if any(t.split('=')[0] in forbidden for t in extra):
        p.error('Set suite seeds/modes/methods/output/resume using suite options, before --')
    jobs = []
    for seed in dict.fromkeys(a.seeds):
        for mode in dict.fromkeys(a.modes):
            for method in dict.fromkeys(a.methods):
                root = a.output_dir / f'seed_{seed}' / mode / method
                args = [*extra, '--seed', str(seed), '--failure-mode', mode, '--remap-method', method,
                        '--output-dir', str(root)]
                if a.resume and (root / 'config.json').exists():
                    args += ['--resume', str(root)]
                jobs.append((root, args))
    # Validate every configuration before starting any expensive job.
    from .campaign import parse_args, resume_history
    validated = [(root, args, parse_args(args)) for root, args in jobs]
    for root, args, cfg in validated:
        if cfg.resume:
            rows, _, _ = resume_history(root, allow_empty=True)
            if len(rows) >= cfg.epochs or (cfg.stop_on_failure and rows and rows[-1]['cumulative_failed_synapses']):
                continue
        command = [sys.executable, '-m', 'synaptic_stress', 'run', *args]
        print(shlex.join(command), flush=True)
        if not a.dry_run:
            subprocess.run(command, check=True)
