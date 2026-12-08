# Experiments

| Module | Functionality |
| --- | --- |
| [`mnist.py`](mnist.py) | Train and save one model or load a saved model for evaluation |
| [`run_sweep.py`](run_sweep.py) | Run independent MNIST configurations using worker processes |
| [`step06_mixing.py`](step06_mixing.py) | Select sparse, direct dense, hidden mixing, and composed MNIST conditions |
| [`step07_communication.py`](step07_communication.py) | Run inertia, topology, information preservation, encoding, and depth comparisons |
| [`step08_composition.py`](step08_composition.py), [`step08_credit_benchmark.py`](step08_credit_benchmark.py) | Run credit, state, and selector comparisons and packed fan-out timing |
| [`step08_inference.py`](step08_inference.py) | Resolve static selectors and compare loaded inference traces and predictions |
| [`step09_learning.py`](step09_learning.py), [`step09_probe.py`](step09_probe.py) | Run packed credit, coherent instruction, and operand access comparisons and frozen probes |
| [`step10_learning.py`](step10_learning.py), [`epoch_data.py`](epoch_data.py), [`training_checkpoint.py`](training_checkpoint.py) | Run fixed-protocol dense learning, prepare shared epoch orders, and persist executable and optimizer state |
| [`step10_kernel.py`](step10_kernel.py), [`step10_diagnostics.py`](step10_diagnostics.py), [`step10_replay.py`](step10_replay.py), [`step10_curves.py`](step10_curves.py) | Benchmark dense arithmetic, reconstruct selected frozen and actual updates, and render curves |
| [`results/`](results/README.md) | Machine-readable outputs |
| [`__init__.py`](__init__.py) | Enables module execution from the repository root |

Run an experiment module with `python -m experiments.<module> --help` from the repository root.
See the [report index](../docs/reports/README.md) for commands and historical
revisions.
