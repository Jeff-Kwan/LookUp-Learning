# Correctness checks

Run `python -m unittest discover` from the repository root with NumPy installed.

- [test_unified.py](test_unified.py) checks packed and affine execution, count addressing, scalar backward credit, and mass-aware structural changes.
- [test_tape.py](test_tape.py) checks packed tape execution, scalar directional interventions, evidence moments, per-family telemetry, and structural changes at local bank widths.
- [test_unary_count.py](test_unary_count.py) checks projected counts, input wishes, evidence moments, and deterministic transitions.
- [test_mnist.py](test_mnist.py) checks dataset parsing and splitting.
