# Lookup–Routing–Popcount

Boolean Learning implements discrete programs with variable-arity Boolean
lookup tables, fixed count encoders, and XOR operations. It includes packed
execution, ternary and signed path credit, static operand selectors,
integer inertia, joint table-and-selector updates, and dense
unary lookup, count, and activation receivers. The MNIST drivers
support single-epoch sweeps and checkpointed continuation.

| Path | Contents |
| --- | --- |
| [`lrp/`](lrp/README.md) | Execution, learning, data encoding, and model files |
| [`tests/`](tests/README.md) | Correctness checks and the historical replay fixture |
| [`examples/`](examples/README.md) | Small executable programs, local fitting, and packed execution benchmarks |
| [`experiments/`](experiments/README.md) | MNIST command-line drivers and machine-readable outputs |
| [`docs/`](docs/README.md) | Research synthesis and step report index |
| [`pyproject.toml`](pyproject.toml) | Package metadata and build configuration |

Use Python 3.11 or newer. From the repository root, import `lrp` directly or
install it with `python -m pip install .`. See the [experiment inventory](experiments/README.md)
for MNIST commands and the [report index](docs/reports/README.md) for historical
checkouts.
