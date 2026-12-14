# Unified Deep LCL run archive

This inventory uses local filenames. Use the report's commands to reproduce outputs in a fresh checkout.

Each run includes metrics JSON and a compressed executable. Load the
executable with `lcl.UnifiedProgram.from_payload`.

| Depth | Corrected run | Initial run |
| ---: | --- | --- |
| 1 | `corrected-depth-1-metrics.json` · `corrected-depth-1-model.json.gz` | `initial-depth-1-metrics.json` · `initial-depth-1-model.json.gz` |
| 2 | `corrected-depth-2-metrics.json` · `corrected-depth-2-model.json.gz` | `initial-depth-2-metrics.json` · `initial-depth-2-model.json.gz` |
| 4 | `corrected-depth-4-metrics.json` · `corrected-depth-4-model.json.gz` | `initial-depth-4-metrics.json` · `initial-depth-4-model.json.gz` |

The [Step 12.f report](../../../docs/reports/step12-f-unified-deep-lcl.md)
describes the current implementation and reproduction command. The
[initial benchmark](../../../docs/reports/unified-deep-lcl.md) documents
the earlier configuration.

## 100-epoch runs at 1M bits per bank

- Depth 1 `100ep-depth-1-metrics.json` and `100ep-depth-1-model.json.gz`
- Depth 2 `100ep-depth-2-metrics.json` and `100ep-depth-2-model.json.gz`
- Depth 4 `100ep-depth-4-metrics.json` and `100ep-depth-4-model.json.gz`

## 100-epoch runs at 100k bits per bank

- Depth 1 `100ep-100k-depth-1-metrics.json` and `100ep-100k-depth-1-model.json.gz`
- Depth 2 `100ep-100k-depth-2-metrics.json` and `100ep-100k-depth-2-model.json.gz`
- Depth 4 `100ep-100k-depth-4-metrics.json` and `100ep-100k-depth-4-model.json.gz`

## 100-epoch runs at 100k bits per bank with no readiness decay

- Depth 1 `100ep-100k-no-decay-depth-1-metrics.json` and `100ep-100k-no-decay-depth-1-model.json.gz`
- Depth 2 `100ep-100k-no-decay-depth-2-metrics.json` and `100ep-100k-no-decay-depth-2-model.json.gz`
- Depth 4 `100ep-100k-no-decay-depth-4-metrics.json` and `100ep-100k-no-decay-depth-4-model.json.gz`

Return to the [experiment output index](../README.md).
