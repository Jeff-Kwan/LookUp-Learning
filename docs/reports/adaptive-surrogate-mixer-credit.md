# Adaptive surrogate mixer credit

The optional surrogate builds a slope table for the Boolean receiver $H(s)$ on raw counts from $0$ through $N$. Each integer count represents a unit-width cell. A constant region of $w$ cells has its Boolean value at the region midpoint and connects linearly to 0.5 at each transition boundary. The slope on a transition-facing half is $\pm1/w$. The first and last regions extend constantly outside their midpoints, and an integer exactly at a region midpoint receives zero slope. A one-count region therefore has zero slope at its only sampled count. For CountQuant, the regions come from the raw-count expansion of the LUT, so unreachable LUT addresses have no effect.

The learner caches these tables by packed activation, input width, and resolution. Each receiver-example pair looks up its slope once. Mixer credit then uses the exact downstream wish $q$ times the slope $D_H(s)$ times the bit's signed count displacement $\delta_b$. The first and second moments use $qD_H(s)\delta_b$ and its square, retaining differences in slope magnitude across regions. Forward execution, receiver and head evidence, readiness, and the count-loss objective still use the Boolean program.

## Five-epoch MNIST comparison

All three surrogate runs started empty with additive reference–candidate learning, seed 42, batch size 512, and a 500,000-bit antisymmetric budget. Each exact control used the same receiver and configuration. Fixed receivers used the existing full-width frozen encoding for budget decisions.

| Receiver | Mixer credit | Train / validation accuracy | Train / validation cross-entropy | Modules / logical bits | Mixer flips / refinements |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed threshold | Exact | 86.82% / 86.42% | 1.05220 / 1.06267 | 76 / 180,348 | 98,760 / 240 |
| Fixed threshold | Surrogate | 58.71% / 58.26% | 1.72609 / 1.72965 | 30 / 71,190 | 1,438,957 / 11 |
| CountQuant, 16 entries | Exact | 86.34% / 86.26% | 1.15520 / 1.15968 | 60 / 96,240 | 88,272 / 221 |
| CountQuant, 16 entries | Surrogate | 70.72% / 70.02% | 1.39598 / 1.40512 | 82 / 131,528 | 879,937 / 67 |
| Full programmable | Exact | 85.53% / 84.76% | 1.16954 / 1.17698 | 58 / 137,634 | 127,651 / 215 |
| Full programmable | Surrogate | 78.90% / 78.28% | 1.22171 / 1.22921 | 84 / 199,332 | 592,363 / 96 |

The surrogate lowered validation accuracy by 28.16, 16.24, and 6.48 percentage points for fixed threshold, CountQuant, and full programmable receivers, respectively. It produced substantially more mixer flips and fewer published refinements in each run. The fixed-threshold model made zero structural changes in epoch five.

At the surrogate endpoints, we ran the prospective bank on validation and checked whether moving the raw count by one in either direction changed the activation. The surrogate slope was nonzero while both exact count sensitivities were zero for 25.69% of fixed-threshold candidate-example pairs, 42.53% of CountQuant pairs, and 43.08% of full-resolution pairs. This measures the difference in support between the rules, independent of whether the downstream wish was nonzero. The wider support and higher flip rates accompanied worse five-epoch fit in this seed.

Full-split score checks and packed execution probes reproduced all six endpoints. The surrogate checkpoints also passed the training state round-trip check. To reproduce the experiment, run the command below and add `--fixed-threshold` for the fixed receiver or `--receiving-entries 16` for CountQuant. Use a separate destination per receiver.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12d_learning \
  --epochs 5 --batch-size 512 --retirement-budget-bits 500000 \
  --budget-admission-offset --surrogate-mixer-credit \
  --destination artifacts/step12d-adaptive-surrogate-500k-5e/full
```

## Narrow fixed-threshold follow-up

The narrow slope is $1/4$ for integer counts from $\tau-2$ through $\tau+1$ and zero elsewhere. The fixed receiver switches at $\tau=392$, so the active counts are 390–393. The run started empty and used the same additive reference–candidate configuration, seed 42, batch size 512, and 500,000-bit budget as the saved fixed-threshold controls.

| Mixer credit | Train / validation accuracy | Train / validation cross-entropy | Modules / logical bits | Mixer flips / refinements |
| --- | ---: | ---: | ---: | ---: |
| Exact | 86.82% / 86.42% | 1.05220 / 1.06267 | 76 / 180,348 | 98,760 / 240 |
| Narrow surrogate | 87.78% / 87.16% | 1.00085 / 1.00953 | 90 / 213,570 | 286,139 / 189 |
| Adaptive surrogate | 58.71% / 58.26% | 1.72609 / 1.72965 | 30 / 71,190 | 1,438,957 / 11 |

The narrow surrogate beat exact credit by 0.74 percentage points in validation accuracy at epoch five and lowered validation cross-entropy by 0.05314. It had 14 more active modules. At epoch one the width was already closely matched, with 54 narrow modules at 79.80% validation accuracy versus 55 exact modules at 77.06%. This seed supports the importance of locality and shows that a shared additive slope can work near the boundary.

At the narrow endpoint, 2.89% of prospective candidate–validation pairs had nonzero slope. In 1.48% of all pairs that slope was nonzero while neither one-count direction would change the activation. That latter share was 25.69% at the adaptive endpoint. All three checkpoints passed the full-split and packed score audits, and the narrow checkpoint round-tripped with the four-count rule.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12d_learning \
  --epochs 5 --batch-size 512 --fixed-threshold --surrogate-mixer-credit narrow \
  --retirement-budget-bits 500000 --budget-admission-offset \
  --destination artifacts/step12d-narrow-surrogate-fixed-500k-5e
```

## Narrow surrogate across all three activations

Each raw-count transition at $\tau$ contributes $(H(\tau)-H(\tau-1))/4$ on counts $\tau-2$ through $\tau+1$. Opposing contributions cancel where transition bands overlap. CountQuant computes transitions after mapping the raw counts to LUT addresses. This rule gives exactly the same slopes for the fixed midpoint, so its saved narrow result is included alongside two new cold-start runs. All runs used the matched five-epoch additive reference–candidate setup with seed 42, batch size 512, and the 500,000-bit budget.

| Activation | Exact validation accuracy / loss | Adaptive validation accuracy / loss | Narrow train / validation accuracy | Narrow train / validation loss | Narrow modules / bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed threshold | 86.42% / 1.06267 | 58.26% / 1.72965 | 87.78% / 87.16% | 1.00085 / 1.00953 | 90 / 213,570 |
| CountQuant, 16 entries | 86.26% / 1.15968 | 70.02% / 1.40512 | 87.35% / 86.92% | 1.03863 / 1.04921 | 80 / 128,320 |
| Full programmable | 84.76% / 1.17698 | 78.28% / 1.22921 | 86.81% / 86.26% | 1.07758 / 1.08632 | 69 / 163,737 |

The narrow rule improved accuracy and loss for all three activations in this seed. The final accuracy gains over exact credit were 0.74, 0.66, and 1.50 percentage points. Final widths rose from 76 to 90, 60 to 80, and 58 to 69, respectively. CountQuant had the smallest narrow program. In the full programmable run, overlapping bands canceled on 1.50% of prospective candidate–validation pairs that had an exact one-count sensitivity.

Both new runs passed the executable score, packed score, and checkpoint round-trip audits. To reproduce them, use `--surrogate-mixer-credit narrow` without `--fixed-threshold` and with `--receiving-entries 16` for CountQuant. Their checkpoints are under `artifacts/step12d-narrow-surrogate-programmable-500k-5e`.

## Two-, four-, and eight-count neighborhoods

A radius $r$ gives each raw-count transition a signed slope of magnitude $1/4$ on counts $\tau-r$ through $\tau+r-1$. The six new runs changed the radius to 1 or 4 and started empty. The radius-2 rows use the saved four-count runs. All conditions used five MNIST epochs, seed 42, batch size 512, additive reference–candidate learning, and the 500,000-bit budget.

| Activation | Radius (counts) | Train / validation accuracy | Train / validation cross-entropy | Modules / logical bits |
| --- | ---: | ---: | ---: | ---: |
| Fixed threshold | 1 (2) | 86.37% / 86.52% | 1.05054 / 1.05849 | 78 / 185,094 |
| Fixed threshold | 2 (4) | 87.78% / 87.16% | 1.00085 / 1.00953 | 90 / 213,570 |
| Fixed threshold | 4 (8) | 87.95% / 87.66% | 0.94547 / 0.95626 | 96 / 227,808 |
| CountQuant, 16 entries | 1 (2) | 86.75% / 86.18% | 1.14665 / 1.15528 | 63 / 101,052 |
| CountQuant, 16 entries | 2 (4) | 87.35% / 86.92% | 1.03863 / 1.04921 | 80 / 128,320 |
| CountQuant, 16 entries | 4 (8) | 87.67% / 87.16% | 1.02019 / 1.02986 | 80 / 128,320 |
| Full programmable | 1 (2) | 86.98% / 86.60% | 1.10741 / 1.11588 | 68 / 161,364 |
| Full programmable | 2 (4) | 86.81% / 86.26% | 1.07758 / 1.08632 | 69 / 163,737 |
| Full programmable | 4 (8) | 87.58% / 86.98% | 1.00276 / 1.01211 | 83 / 196,959 |

Radius 4 gave the highest final validation accuracy and lowest loss for all three activations in this seed. The fixed and full-resolution programs grew relative to radius 2. CountQuant finished with 80 modules at both radii and gained 0.24 percentage points with radius 4. The two-count full-resolution run achieved higher validation accuracy than the four-count run, with higher cross-entropy.

All nine epoch-five executables passed full-split and packed score audits. The six new checkpoints also round-tripped with their radii and matched their structural event ledgers. To reproduce the new runs, use `--surrogate-mixer-credit narrow --surrogate-radius 1` or `--surrogate-radius 4` with the matching receiver configuration and a separate destination. The new checkpoints are under `artifacts/step12d-narrow-radius-500k-5e`.
