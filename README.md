# Unified Deep LCL

Unified Deep Lookup–Count–Lookup (UD-LCL) trains discrete Boolean programs.
A trainable Unary–Count embedding initializes an integer residual stream.
Constructive banks read the stream through 16-entry LUTs and learn through
additive bit inertia and reference–candidate readiness.

| Path | Contents |
| --- | --- |
| [lcl](lcl/README.md) | UD-LCL execution and training primitives |
| [experiments](experiments/README.md) | MNIST runner and unary projection profiler |
| [tests](tests/README.md) | Correctness checks |
| [docs](docs/README.md) | Step 12.f report and historical research notes |

Use Python 3.11 or newer and run `python -m pip install .` to install the library.
The [historical checkout guide](docs/reports/README.md#historical-checkout)
locates earlier architectures in Git.
