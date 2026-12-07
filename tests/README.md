# Tests

| File | Coverage |
| --- | --- |
| [`test_lut.py`](test_lut.py) | Scalar and packed LUT evaluation and input validation |
| [`test_program.py`](test_program.py) | Program composition, intermediate signals, and routing validation |
| [`test_data_and_loss.py`](test_data_and_loss.py) | Packed conversions, dataset ordering, observation masks, and Hamming loss |
| [`test_fitting.py`](test_fitting.py) | Local fitting, tie behavior, and an exhaustive reference oracle |
| [`test_credit.py`](test_credit.py) | Packed interventions, reverse cost agreement, and inverse targets |
| [`test_joint_credit.py`](test_joint_credit.py) | Joint enumeration, relational inference, and topology validation |
| [`test_learning.py`](test_learning.py) | Parameter oracles and simultaneous update behavior |
| [`test_step02_experiments.py`](test_step02_experiments.py) | Held-out label isolation and matched-budget endpoint checks |
| [`test_dag_credit.py`](test_dag_credit.py) | DAG credit, tree equivalence, and weighted fitting |
| [`test_dag_oracle.py`](test_dag_oracle.py) | Scalar intervention and exhaustive multi-output one-LUT checks |
| [`test_step03_tasks.py`](test_step03_tasks.py) | Teacher arithmetic, routing, dataset splits, and initialization |
| [`test_dag_learning.py`](test_dag_learning.py) | Frozen fitting, deterministic cycles, and held-out label isolation |
| [`test_overparameterization.py`](test_overparameterization.py) | Replica embeddings, fixed readouts, and aggregation semantics |
| [`test_step04_learning.py`](test_step04_learning.py) | Frozen global proposals, fixed state detection, and observation-mask isolation |
| [`test_step04_perturbations.py`](test_step04_perturbations.py) | Direct reference checks for perturbation and interaction metrics |
| [`test_step04_controls.py`](test_step04_controls.py) | Structural replica connectivity and independent population-credit checks |
| [`test_margin_loss.py`](test_margin_loss.py) | Scalar vote losses, direct intervention credit, and observation masks |
| [`test_integer_inertia.py`](test_integer_inertia.py) | Pressure timing, immediate-fit equivalence, and transactional state |
| [`test_step05_diagnostics.py`](test_step05_diagnostics.py) | Frozen-state cross-scoring and readout reconstruction |
| [`test_step05_tasks.py`](test_step05_tasks.py) | Confirmation teacher selection, representability, and table isolation |
| [`test_step05_learning.py`](test_step05_learning.py) | Optimizer dynamics, checkpoint selection, and held-out isolation |
| [`test_step05_controls.py`](test_step05_controls.py) | Flat ensemble membership and CPU accounting |
| [`__init__.py`](__init__.py) | Enables standard `unittest` discovery from the root |

Run the suite from the repository root with `python -m unittest discover -s tests -v`.
