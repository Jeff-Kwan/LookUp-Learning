# Lookup–Routing–Popcount

Boolean Learning is a Python reference implementation for deterministic Boolean
programs. Cells compute Boolean functions by lookup, routing connects their
signals, and popcount measures mismatch and supplies counts for local fitting.

## Repository map

| Path | Contents |
| --- | --- |
| [`lrp/`](lrp/README.md) | Reference implementation, public API, and bit conventions |
| [`tests/`](tests/README.md) | Correctness and validation tests |
| [`examples/`](examples/README.md) | Runnable demonstration and benchmark scripts |
| [`experiments/`](experiments/README.md) | Research runners and structured outputs |
| [`docs/`](docs/README.md) | Investigation briefs and reports |
| [`pyproject.toml`](pyproject.toml) | Package metadata and build configuration |
| [`.gitignore`](.gitignore) | Local Python and build artifacts excluded from version control |

## Use the package

Use Python 3.11 or newer. From the repository root, import `lrp` directly or
install the package with `python -m pip install .`. The runtime uses the Python
standard library.
