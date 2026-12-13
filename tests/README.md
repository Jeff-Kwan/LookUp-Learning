# Correctness checks

Run `python -m unittest discover` from the repository root. The packed
execution and data tests use the Python standard library. The array and
training checks require NumPy.

[`test_unary_count.py`](test_unary_count.py) checks unary affine counts, input wishes,
first and second moments, RMS evidence, and deterministic transitions against scalar calculations.

- `test_aggregation.py`, `test_architecture.py`, `test_program.py`,
  `test_objectives.py`, and `test_mnist.py` cover packed execution, exact
  integer counts, model files, and data loading.
- `test_learner.py`, `test_raw_credit.py`, and `test_statistical.py`
  cover programmable LUT learning, stable raw-count CE, and grouped moments.
- `test_count_learning.py`, `test_adaptation.py`, and `test_stability.py`
  cover count CE, evidence, and commitment used by constructive learning and its comparisons.
- `test_sign_history.py` and `test_receiving_basis.py` cover reference optimizer and checkpoint behavior.
- [`test_step12c_transactions.py`](test_step12c_transactions.py) verifies program transactions, assessment, interference, and replay.
- [`test_step12d_plasticity.py`](test_step12d_plasticity.py) checks isolated presence gain, additive decay and thresholds, simultaneous transitions, recycler lineage, and checkpoint continuation.
- [`test_count_quant.py`](test_count_quant.py) checks normalized addressing, midpoint ties, exact interventions, packed export, and constructive checkpoint continuation.
- [`test_surrogate.py`](test_surrogate.py) checks raw-count slopes, four-count boundary support, and grouped surrogate evidence.
- [`test_residual.py`](test_residual.py) checks integer voting and VoteNorm, residual credit, and checkpoint continuation.
- [`test_unified.py`](test_unified.py) verifies the unified architecture against scalar counts, mass accounting and backward credit, and checks mass-aware readiness.
- [`test_tirn.py`](test_tirn.py) checks scalar and packed affine equivalence, L1 normalization, surrogate credit, and discrete structural actions.
- [`test_step12b_constructive.py`](test_step12b_constructive.py) covers independent batched evidence, softmax numeric ties, exact cancellation, and publication and resume semantics.
- [`test_step12a_constructive.py`](test_step12a_constructive.py) covers constructive execution, intervention evidence, checkpoint continuation, and exact consolidation.

The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates older test suites.
