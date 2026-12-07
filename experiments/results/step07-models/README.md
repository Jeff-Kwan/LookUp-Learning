# Step 7 executable models

These JSON files store executable LUT tables, fixed operations, routes,
and architecture metadata. Load them with
`python -m experiments.mnist evaluate --split validation --model <path> --output <metrics.json>`.

| File | Architecture |
| --- | --- |
| [`lut5-h32-43.json`](lut5-h32-43.json) | Sparse LUT-5, 128×128, H=32, circuit seed 43 |
| [`independent-s2-42.json`](independent-s2-42.json) | Two independently wired communication stages |
| [`grouped-s2-42.json`](grouped-s2-42.json) | Two random-grouped communication stages |
| [`rev-grouped-random-s2-42.json`](rev-grouped-random-s2-42.json) | Two reversible random-grouped stages with random corrections |
| [`rev-butterfly-identity-s5-42.json`](rev-butterfly-identity-s5-42.json) | Five reversible butterfly stages with identity initialization |
| [`butterfly-s2-shuffled-42.json`](butterfly-s2-shuffled-42.json) | Two butterfly stages with a fixed permutation of real input coordinates |
| [`count-binary-42.json`](count-binary-42.json) | One dense hidden block with full binary counts |
| [`count-gray-42.json`](count-gray-42.json) | Paired dense hidden block with full Gray counts |

See the [result index](../README.md) for run archives.
