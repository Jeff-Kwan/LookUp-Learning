# Boolean Learning

Unified Deep Lookup–Count–Lookup (UD-LCL) trains discrete Boolean programs.
A trainable Unary–Count embedding initializes an integer residual stream.
Constructive banks read the stream through 16-entry LUTs and learn through
additive bit inertia and reference–candidate readiness.
Dense Tape LCL (DT-LCL) uses the same constructive banks to append Boolean
features to a tape shared by later stages and the classifier.
Integer Count LookUp (ICL) composes fixed-width count projections and
trains each published slot through a paired refinement candidate.

| Path | Contents |
| --- | --- |
| [lcl](lcl/README.md) | UD-LCL, DT-LCL, and ICL execution and learning |
| [experiments](experiments/README.md) | Training runners, inference probes, profiling, and archived outputs |
| [data](data/README.md) | Local dataset cache |
| [artifacts](artifacts/README.md) | Local output directories and file formats |
| [tests](tests/README.md) | Correctness checks |
| [docs](docs/README.md) | Investigation reports and research syntheses |

Use Python 3.11 or newer and run `python -m pip install .` to install the library.
The [historical checkout guide](docs/reports/README.md#historical-checkout)
locates earlier architectures in Git.
