# Correctness checks

Run `python -m unittest discover` from the repository root. The packed
execution, data, and local LUT tests use the Python standard library.
The array and synthesis checks use NumPy.

- `test_program.py`, `test_lut.py`, `test_variable_lut.py`, `test_fixed_ops.py`,
  and `test_aggregation.py` cover packed execution, lookup tables, count
  encodings, and finite interventions.
- `test_architecture.py`, `test_mnist.py`, `test_objectives.py`, and
  `test_data_and_loss.py` cover model files, data loading, and scoring.
- `test_fitting.py`, `test_learner.py`, `test_oracle11.py`, and
  `test_rewrite11.py` cover fitting, credit, and synthesis.
- `test_programmable12.py`, `test_statistical.py`, `test_step12_checkpoint.py`,
  and `test_step12_diagnostics.py` cover
  unary projection, receiving-LUT fitting, statistical support, continuation, and program analysis.
- [`step05_replay.json`](step05_replay.json) is the archived Step 5 replay fixture.
  Its runner is available at `step05-research`.

The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates the test suites for earlier implementations.
