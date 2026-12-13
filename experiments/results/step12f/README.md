# Unified Deep LCL run archive

Each depth has a metrics JSON with epoch evaluations, settings, timings,
and learning diagnostics, plus a compressed executable for inference.

| Depth | Corrected run | Initial run |
| ---: | --- | --- |
| 1 | [Metrics](corrected-depth-1-metrics.json) · [Executable](corrected-depth-1-model.json.gz) | [Metrics](initial-depth-1-metrics.json) · [Executable](initial-depth-1-model.json.gz) |
| 2 | [Metrics](corrected-depth-2-metrics.json) · [Executable](corrected-depth-2-model.json.gz) | [Metrics](initial-depth-2-metrics.json) · [Executable](initial-depth-2-model.json.gz) |
| 4 | [Metrics](corrected-depth-4-metrics.json) · [Executable](corrected-depth-4-model.json.gz) | [Metrics](initial-depth-4-metrics.json) · [Executable](initial-depth-4-model.json.gz) |

The [Step 12.f report](../../../docs/reports/step12-f-unified-deep-lcl.md)
describes the current implementation and reproduction command. The
[initial benchmark](../../../docs/reports/unified-deep-lcl.md) documents
the earlier configuration.

## 100-epoch runs

- Depth 1 [metrics](100ep-depth-1-metrics.json) and [final executable](100ep-depth-1-model.json.gz)
- Depth 2 [metrics](100ep-depth-2-metrics.json) and [final executable](100ep-depth-2-model.json.gz)
- Depth 4 [metrics](100ep-depth-4-metrics.json) and [final executable](100ep-depth-4-model.json.gz)

### 100k-bit additive runs

- Depth 1 [metrics](100ep-100k-depth-1-metrics.json) and [final executable](100ep-100k-depth-1-model.json.gz)
- Depth 2 [metrics](100ep-100k-depth-2-metrics.json) and [final executable](100ep-100k-depth-2-model.json.gz)
- Depth 4 [metrics](100ep-100k-depth-4-metrics.json) and [final executable](100ep-100k-depth-4-model.json.gz)

## 100k-bit additive runs with no readiness decay

- Depth 1 [metrics](100ep-100k-no-decay-depth-1-metrics.json) and [final executable](100ep-100k-no-decay-depth-1-model.json.gz)
- Depth 2 [metrics](100ep-100k-no-decay-depth-2-metrics.json) and [final executable](100ep-100k-no-decay-depth-2-model.json.gz)
- Depth 4 [metrics](100ep-100k-no-decay-depth-4-metrics.json) and [final executable](100ep-100k-no-decay-depth-4-model.json.gz)
