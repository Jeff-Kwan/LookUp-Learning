# Dense Tape LCL run archive

This inventory uses local filenames. Use the report's commands to reproduce outputs in a fresh checkout.

The metrics contain per-epoch accuracy, count cross-entropy, runtime, logical
bits, widths, actions, and evidence counts. Load the compressed JSON executables
with `lcl.TapeProgram.from_payload`.

| Depth | Metrics | Final executable |
| ---: | --- | --- |
| 1 | `depth-1-metrics.json` | `depth-1-model.json.gz` |
| 2 | `depth-2-metrics.json` | `depth-2-model.json.gz` |
| 4 | `depth-4-metrics.json` | `depth-4-model.json.gz` |

The [Step 12.g report](../../../docs/reports/step12-g-dense-tape-lcl.md) describes
the configurations and [archived telemetry fields](../../../docs/reports/step12-g-dense-tape-lcl.md#archived-telemetry-fields).
Return to the [experiment output index](../README.md).

## Classifier restricted to intermediate outputs

- Depth 2 `exports-only-depth-2-metrics.json` and `exports-only-depth-2-model.json.gz`
- Depth 4 `exports-only-depth-4-metrics.json` and `exports-only-depth-4-model.json.gz`

## Classifier restricted to intermediate outputs with one initial published module per block

- Depth 2 `seeded-exports-depth-2-metrics.json` and `seeded-exports-depth-2-model.json.gz`
- Depth 4 `seeded-exports-depth-4-metrics.json` and `seeded-exports-depth-4-model.json.gz`

## Full tape with one initial published module per intermediate bank

- Depth 2 `seeded-full-depth-2-metrics.json` and `seeded-full-depth-2-model.json.gz`
- Depth 4 `seeded-full-depth-4-metrics.json` and `seeded-full-depth-4-model.json.gz`

## BinaryVote with voting-proportion credit

- Depth 1 `binary-vote-depth-1-metrics.json` and `binary-vote-depth-1-model.json.gz`
- Depth 2 `binary-vote-depth-2-metrics.json` and `binary-vote-depth-2-model.json.gz`
- Depth 4 `binary-vote-depth-4-metrics.json` and `binary-vote-depth-4-model.json.gz`

## CQLUT with UD-LCL smoothed credit

- Depth 1 `smooth-depth-1-metrics.json` and `smooth-depth-1-model.json.gz`
- Depth 2 `smooth-depth-2-metrics.json` and `smooth-depth-2-model.json.gz`
- Depth 4 `smooth-depth-4-metrics.json` and `smooth-depth-4-model.json.gz`
