# Lookup–Count–Lookup

Lookup–Count–Lookup (LCL) trains discrete Boolean programs. Each hidden
receiver counts programmable unary LUT contributions and reads a
programmable LUT at that count. The output projection counts unary
contributions for each class. Constructive training develops prospective modules and publishes them through
readiness gates. Unified Deep LCL uses trainable count readers and an integer
residual stream.

| Path | Contents |
| --- | --- |
| [`lcl/`](lcl/README.md) | Exact execution, learning, model files, and data encoding |
| [`tests/`](tests/README.md) | Packed and array correctness checks |
| [`experiments/`](experiments/README.md) | Training, checkpointing, and verification tools |
| [`docs/`](docs/README.md) | Engineering and research reports |
| [`pyproject.toml`](pyproject.toml) | Package metadata and build configuration |

Use Python 3.11 or newer. Install the packed runtime with
`python -m pip install .` or include NumPy with
`python -m pip install '.[mnist]'`. See the
[experiment inventory](experiments/README.md) for runnable commands and
the [historical checkout guide](docs/reports/README.md#historical-checkout)
for earlier Lookup–Routing–Popcount sources.
