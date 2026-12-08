# Correctness checks

Run `python -m unittest discover` from the repository root. The packed
execution and data tests use the Python standard library. The array and
training checks require NumPy.

- `test_aggregation.py`, `test_architecture.py`, `test_program.py`,
  `test_objectives.py`, and `test_mnist.py` cover packed execution, exact
  integer counts, model files, and data loading.
- `test_learner.py`, `test_raw_credit.py`, and `test_statistical.py`
  cover programmable LUT learning, stable raw-count CE, and grouped moments.
- `test_count_learning.py`, `test_adaptation.py`, and `test_step122_diagnostics.py`
  cover normalized count CE, additive credit, evidence scales, independent commits, and read-only replay.
- `test_checkpoint.py` and `test_step122_checkpoint.py` cover optimizer continuation and validation.
- [`step05_replay.json`](step05_replay.json) is a historical replay fixture.
  Its runner is available at `step05-research`.

The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates older test suites.
