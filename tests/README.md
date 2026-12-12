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
- `test_count_learning.py`, `test_adaptation.py`, and `test_step122_diagnostics.py`
  cover normalized count CE, additive credit, evidence scales, independent commits, and read-only replay.
- `test_checkpoint.py` and `test_step122_checkpoint.py` cover optimizer continuation and validation.
- [`test_step123_composition.py`](test_step123_composition.py) covers matched identity initialization,
  connected finite interventions, packed execution, read-only restorations, and checkpoint continuation.
- [`test_sign_history.py`](test_sign_history.py) covers scalar and packed counts, graded current gating,
  overflow, and resumed updates.
- [`test_step123_priority.py`](test_step123_priority.py) covers support-dependent probabilities,
  current gating, scaled-state resets, and resumed draws.
- [`test_step123_forgetting.py`](test_step123_forgetting.py) covers example-level weights,
  frozen-stream repartitioning, unchanged current gating, and optimizer continuation.
- [`test_receiving_basis.py`](test_receiving_basis.py) covers invertible count-domain transforms,
  scalar coefficient interventions, grouped moments, numerical range, and checkpoint continuation.
- [`test_step124_composition.py`](test_step124_composition.py) covers fixed-state information preservation,
  exact packed execution, and graph intervention and continuation fixtures.
- [`test_step124_mechanisms.py`](test_step124_mechanisms.py) covers matched frozen calibration,
  inherited history, and resumed stochastic and exposure-weighted updates.
- [`test_stability.py`](test_stability.py) covers provisional commitment, per-family evidence and history resets,
  atomicity, and resumed commitment schedules.
- [`test_step125_replay.py`](test_step125_replay.py) and [`test_step125_drift.py`](test_step125_drift.py)
  cover paired proposal replay, immutability, retained evidence cohorts, exact receiver decomposition,
  and leave-one-edit-out effects.
- [`test_step126_geometry.py`](test_step126_geometry.py) and [`test_step126_landscape.py`](test_step126_landscape.py)
  cover packed finite differences, objective and displacement bounds, and exact subcube analysis.
- [`test_step126_learning.py`](test_step126_learning.py) and [`test_step126_repair.py`](test_step126_repair.py)
  cover synthetic teachers, soft count evidence, checkpoint continuation, and constructive repairs.
- [`test_step127_behavior.py`](test_step127_behavior.py) and [`test_step127_refactor.py`](test_step127_refactor.py)
  cover module algebra, compatibility, equivalent edits, address reachability, and neutral preservation.
- [`test_step127_policies.py`](test_step127_policies.py) and [`test_step127_learning.py`](test_step127_learning.py)
  cover commitment controls, behavioral moment semantics, and lossless synthetic run continuation.
- [`test_step12c_transactions.py`](test_step12c_transactions.py) verifies program transactions, assessment, interference, and replay.
- [`test_step12d_plasticity.py`](test_step12d_plasticity.py) checks isolated presence gain, additive decay and thresholds, simultaneous transitions, recycler lineage, and checkpoint continuation.
- [`test_count_quant.py`](test_count_quant.py) checks normalized addressing, midpoint ties, exact interventions, packed export, and constructive checkpoint continuation.
- [`test_surrogate.py`](test_surrogate.py) checks raw-count slopes, four-count boundary support, and grouped surrogate evidence.
- [`test_residual.py`](test_residual.py) checks integer voting and VoteNorm, residual credit, and stochastic continuation.
- [`test_unified.py`](test_unified.py) verifies the unified architecture against scalar counts, mass accounting and backward credit, and checks mass-aware readiness.
- [`test_tirn.py`](test_tirn.py) checks scalar and packed affine equivalence, L1 normalization, surrogate credit, and discrete structural actions.
- [`test_step12b_constructive.py`](test_step12b_constructive.py) covers independent batched evidence, softmax numeric ties, exact cancellation, and publication and resume semantics.
- [`test_step12a_constructive.py`](test_step12a_constructive.py) covers constructive execution, intervention evidence, checkpoint continuation, and exact consolidation.
- [`step05_replay.json`](step05_replay.json) is a historical replay fixture.
  Its runner is available at `step05-research`.

The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates older test suites.
