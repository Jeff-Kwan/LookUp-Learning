# Tests

| Files | Coverage |
| --- | --- |
| [`test_program.py`](test_program.py), [`test_lut.py`](test_lut.py), [`test_fitting.py`](test_fitting.py), [`test_data_and_loss.py`](test_data_and_loss.py) | LUT semantics, program validation, packed data, local fitting, and masked loss |
| [`test_credit.py`](test_credit.py), [`test_integer_inertia.py`](test_integer_inertia.py) | Scalar consensus reference, LUT evidence, and integer pressure and flips |
| [`test_architecture.py`](test_architecture.py), [`test_objectives.py`](test_objectives.py) | Balanced routing, model round trip, integer scoring, ties, masks, and scalar vote interventions |
| [`test_mnist.py`](test_mnist.py), [`test_training.py`](test_training.py) | IDX checks, encoding and split, epoch coverage, pressure persistence, and independent processes |
| [`test_variable_lut.py`](test_variable_lut.py), [`test_aggregation.py`](test_aggregation.py), [`test_mixing.py`](test_mixing.py) | Variable-arity reference execution, exact threshold credit, dense coverage, and mixed-model serialization |
| [`test_communication.py`](test_communication.py), [`test_fixed_ops.py`](test_fixed_ops.py), [`test_count_mixing.py`](test_count_mixing.py) | Grouped routing, reversibility, retention, XOR and binary/Gray sensitivity, and mixed serialization |
| [`test_majority.py`](test_majority.py), [`test_composition.py`](test_composition.py), [`test_routing.py`](test_routing.py) | Independent exact credit checks, accumulating pools, static selectors, frozen route evidence, and resolved model equivalence |
| [`test_graded_credit.py`](test_graded_credit.py), [`test_coherent.py`](test_coherent.py) | Signed path arithmetic, weighted evidence, exact joint proposals, and pressure transitions |
| [`test_composition9.py`](test_composition9.py), [`test_coherent_diagnostics.py`](test_coherent_diagnostics.py), [`test_hierarchy.py`](test_hierarchy.py) | Bank-balanced operands, frozen instruction replays, and path-sensitive reuse |
| [`test_step05_replay.py`](test_step05_replay.py), [`step05_replay.json`](step05_replay.json) | Historical fixture for checking the full Boolean and optimizer trajectory |
| [`test_dense_kernel.py`](test_dense_kernel.py), [`test_dense_architecture10.py`](test_dense_architecture10.py), [`test_dense_diagnostics.py`](test_dense_diagnostics.py) | Scalar equivalence, dense stage composition and serialization, frozen-family updates, and exact diagnostic replays |
| [`test_training_checkpoint.py`](test_training_checkpoint.py) | Training order, pressure persistence, and checkpoint continuation |
| [`test_objectives105.py`](test_objectives105.py), [`test_credit105.py`](test_credit105.py) | Finite vote interventions, fixed-point packing, and scalar checks for graded propagation |
| [`test_adaptation105.py`](test_adaptation105.py), [`test_centered105.py`](test_centered105.py), [`test_learning105.py`](test_learning105.py) | Mixer edit selection, fixed-threshold centering, and graded training integration |

Run the suite from the repository root with `python -m unittest discover -s tests -v`.

- [`test_kernels106.py`](test_kernels106.py), [`test_credit106.py`](test_credit106.py), [`test_optimizer106.py`](test_optimizer106.py), and [`test_learning106.py`](test_learning106.py) cover exact array equivalence, float precision, optimizer rules, and continuation.

- [`test_precision107.py`](test_precision107.py), [`test_prefix107.py`](test_prefix107.py), [`test_composition107.py`](test_composition107.py), and [`test_standard107.py`](test_standard107.py) cover the numerical, proposal, and composition fixtures and the standard learner.
