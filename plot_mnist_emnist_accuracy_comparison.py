#!/usr/bin/env python3
"""Compatibility launcher; implementation lives in scripts/."""
from pathlib import Path
import runpy
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parent / 'scripts' / 'plot_mnist_emnist_accuracy_comparison.py'), run_name='__main__')
