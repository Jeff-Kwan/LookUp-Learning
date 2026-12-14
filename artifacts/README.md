# Local experiment outputs

The [experiment commands](../experiments/README.md) write output here by
default. Open a run directory for its file inventory.

| Output | Contents |
| --- | --- |
| `metrics.json` | Run configuration, per-epoch metrics, and telemetry |
| `model.json.gz` | Saved executable for inference |
| `summary.json` | Inference probe aggregates |
| `examples.npz` | Inference probe arrays by example |
| `*.log` | Runner output |

The [results directory](results/README.md) holds historical run files and their
Git-tracked inventories. Run files are local. See the
[report index](../docs/reports/README.md) for analysis.
