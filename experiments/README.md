# Experiments

| Module | Functionality |
| --- | --- |
| [`step02_credit.py`](step02_credit.py) | Credit agreement, coordination, and parameter diagnostic runner |
| [`step02_tasks.py`](step02_tasks.py) | Fixed-routing tasks, target generation, observation splits, and paired initialization |
| [`step02_learning.py`](step02_learning.py) | Seeded learning comparisons, search baselines, budget accounting, and JSON output |
| [`step03_diagnostics.py`](step03_diagnostics.py) | DAG oracle comparisons and backward timing |
| [`step03_tasks.py`](step03_tasks.py) | Fixed DAG teachers, datasets, and architecture metadata |
| [`step03_learning.py`](step03_learning.py) | DAG learning schedules, baselines, and budgeted evaluation |
| [`step04_tasks.py`](step04_tasks.py) | Fixed study tasks and separate teacher embedding witnesses |
| [`step04_controls.py`](step04_controls.py) | Structural replica controls and narrow model ensembles |
| [`step04_learning.py`](step04_learning.py) | Frozen global training, schedule controls, and budgeted search comparisons |
| [`step04_perturbations.py`](step04_perturbations.py) | Functional damage, parameter interactions, and population diagnostics |
| [`step05_tasks.py`](step05_tasks.py) | Fixed training tasks, confirmation teachers, and embedding verification |
| [`step05_controls.py`](step05_controls.py) | Flat ensembles of independently trained narrow models |
| [`step05_learning.py`](step05_learning.py) | Staged objective and optimizer comparisons with matched budgets |
| [`step05_diagnostics.py`](step05_diagnostics.py) | Frozen-state cross-scoring and learning perturbation replay |
| [`__init__.py`](__init__.py) | Enables module execution from the repository root |

Find machine-readable outputs in [`results/`](results/README.md).
See the [investigation reports](../docs/reports/README.md) for run configurations and results.
