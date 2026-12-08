# Lookup–Routing–Popcount

Boolean Learning implements discrete programs with packed Boolean lookup
tables, count encoders, thresholds, and XOR. Its NumPy learner trains dense
unary-lookup/count/LUT banks and a dense unary class projection with bounded
FP32 finite-intervention credit, ordinary historical pressure, and
simultaneous executable updates. The inherited LUT-3 readout remains available
for historical and matched comparisons.

| Path | Contents |
| --- | --- |
| [`lrp/`](lrp/README.md) | Execution, synthesis, learning, data encoding, and model files |
| [`tests/`](tests/README.md) | Active correctness checks |
| [`examples/`](examples/README.md) | Small executable programs, local fitting, and packed execution benchmarks |
| [`experiments/`](experiments/README.md) | MNIST runners, checkpoint tools, and outputs |
| [`docs/`](docs/README.md) | Research reports and quest syntheses |
| [`pyproject.toml`](pyproject.toml) | Package metadata and build configuration |

Use Python 3.11 or newer. Install the package with `python -m pip install .`
or include NumPy with `python -m pip install '.[mnist]'`. See the
[experiment inventory](experiments/README.md) for commands and
the [report index](docs/reports/README.md#historical-checkout) for historical tags.
