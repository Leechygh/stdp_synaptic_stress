# Synaptic stress — Local Diehl & Cook

This repository implements Local Diehl & Cook SNNs, hardware-aware soft-bounded STDP,
physical synaptic wear/failure life cycles, wear-based remapping, and transfer tests.

**For the current 4 MNIST + 4 EMNIST experiment, start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md).**

Existing workflows remain available:

```bash
python3 -m tests.train_test_sequence_hw_aware --help
python3 -m tests.run_emnist_letters_transfer --help
python3 report_all.py --results results --output-dir reports/failure_60_cycles --heatmaps
```

Legacy research notes are preserved in `README_hw_failure.md`.
