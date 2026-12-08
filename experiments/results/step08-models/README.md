# Step 8 executable models

These files store the runnable LUT program and its routes. Full static
selector models also store candidate banks, chosen selectors and architecture
metadata. Resolved models store the chosen operand references.

| File | Configuration |
| --- | --- |
| [`shallow-consensus-42.json`](shallow-consensus-42.json) | Two layered LUT-5 banks with consensus |
| [`xor-majority-42.json`](xor-majority-42.json) | Dense XOR controls with majority credit |
| [`body4-fixed-42.json`](body4-fixed-42.json) | Four accumulating hidden banks and a final-stage head |
| [`all4-frozen-42.json`](all4-frozen-42.json) | Four accumulating banks with an all-state head and frozen selectors |
| [`all4-adaptive-42.json`](all4-adaptive-42.json) | Four accumulating banks with an all-state head and learned selectors |
| [`all4-resolved-42.json`](all4-resolved-42.json) | Selected-route executable corresponding to the full adaptive all-state model |
| [`body4-adaptive-majority-42.json`](body4-adaptive-majority-42.json) | Accumulating body with a final-stage head, learned selectors, and majority credit |
| [`body4-majority-resolved-42.json`](body4-majority-resolved-42.json) | Selected-route executable corresponding to the combined body model |
| [`body4-frozen-supermajority-42.json`](body4-frozen-supermajority-42.json) | Final-stage head, frozen selectors, and 2:1 credit |
| [`body4-adaptive-supermajority-42.json`](body4-adaptive-supermajority-42.json) | Final-stage head, trained selectors, and 2:1 credit |
| [`body4-supermajority-resolved-42.json`](body4-supermajority-resolved-42.json) | Selected-route executable corresponding to the adaptive 2:1 body model |

See the [result index](../README.md) for the training and inference archives.
