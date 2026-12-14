# Correctness checks

Run `python -m unittest discover` from the repository root.

- [test_icl.py](test_icl.py) checks affine and packed count execution, checkpoint round trips, residual credit, and bit evidence against scalar references.
- [test_bit_learning.py](test_bit_learning.py) checks frozen update order, readiness, threshold schedules, and runner telemetry.
- [test_zoom_norm.py](test_zoom_norm.py) checks integer normalization and tied-extrema credit.
- [test_mnist.py](test_mnist.py) checks archive verification, parsing, and splitting.

Historical learner tests are available in the
[earlier checkout](../docs/reports/README.md#historical-checkout).
