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

Use the [output inventories](../experiments/results/README.md) for
local checkpoint filenames and the [report index](../docs/reports/README.md) for analysis.
