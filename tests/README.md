# Correctness checks

Run `python -m unittest discover` from the repository root with NumPy installed.

- [test_unified.py](test_unified.py) checks packed and affine execution, count addressing, dense references for terminal credit, and structural changes.
- [test_bit_learning.py](test_bit_learning.py) checks direct updates, threshold scheduling, readiness retention, and training telemetry.
- [test_icl.py](test_icl.py) checks affine and packed projections, scalar intervention credit, residual count and mass propagation, fixed-slot publication, and frozen replay.
- [test_tape.py](test_tape.py) checks packed tape execution, scalar directional interventions, evidence moments, per-family telemetry, and structural changes at local bank widths.
- [test_unary_count.py](test_unary_count.py) checks projected counts, input wishes, evidence moments, and deterministic transitions.
- [test_zoom_norm.py](test_zoom_norm.py) checks vote normalization, tied-extrema credit, and UD-LCL placement and executable round trips.
- [test_mnist.py](test_mnist.py) checks dataset parsing and splitting.
