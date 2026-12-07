# Experiments

| Module | Functionality |
| --- | --- |
| [`mnist.py`](mnist.py) | Train and save one model or load a saved model for evaluation |
| [`run_sweep.py`](run_sweep.py) | Run independent MNIST configurations using worker processes |
| [`results/`](results/README.md) | Machine-readable outputs |
| [`__init__.py`](__init__.py) | Enables module execution from the repository root |

Run `python -m experiments.mnist --help` or
`python -m experiments.run_sweep --help` from the repository root.
See the [report index](../docs/reports/README.md) for commands and historical
revisions.
