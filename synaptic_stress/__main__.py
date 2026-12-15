"""Small lazy dispatcher: python -m synaptic_stress COMMAND --help."""
import importlib
import sys


def main():
    commands = {
        "run": "campaign",
        "study": "studies",
        "suite": "suite",
        "paper": "paper",
        "seed-report": "seed_report",
        "seed-export": "seed_export",
        "report": "report",
        "summarize": "summarize",
        "pixel-correlation": "pixel_correlation",
        "pixel-plots": "pixel_plots",
        "branch": "branch",
        "branch-stop-remap": "branch_stop_remap",
        "snapshots": "snapshots",
        "evaluate-readouts": "evaluate_readouts",
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(f"Usage: python -m synaptic_stress {{{','.join(commands)}}} [options]")
        return
    command = sys.argv.pop(1)
    if command not in commands:
        raise SystemExit(f'Unknown command: {command}')
    importlib.import_module('.' + commands[command], __package__).main()


if __name__ == '__main__':
    main()
