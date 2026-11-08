"""Small lazy dispatcher: python -m synaptic_stress COMMAND --help."""
import importlib
import sys


def main():
    commands = {'evaluate-readouts': 'evaluate_readouts', 'run': 'campaign', 'suite': 'suite', 'report': 'report',
                'branch': 'branch', 'branch-stop-remap': 'branch_stop_remap', 'snapshots': 'snapshots'}
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print('Usage: python -m synaptic_stress {run,suite,report,branch,branch-stop-remap,snapshots,evaluate-readouts} [options]')
        print('run: one campaign; suite: matched failure/remapping campaigns; report: comparison plots')
        return
    command = sys.argv.pop(1)
    if command not in commands:
        raise SystemExit(f'Unknown command: {command}')
    importlib.import_module('.' + commands[command], __package__).main()


if __name__ == '__main__':
    main()
