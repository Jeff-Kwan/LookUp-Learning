# Step 13.1 — Unified LCL depth on MNIST

Step 13.1 opens with a matched-config depth sweep of the canonical UD-LCL learner. It establishes a baseline for how depth affects training and validation performance, published width, and structural turnover after 20 epochs.

## Setup

Depth counts all constructive banks, including the output bank. The depth-1 model has a trainable embedding and output bank. Depths 2, 4, and 8 add one, three, and seven residual banks, respectively.

All runs started with empty published banks. They used pre-norm ZoomNorm at every stream reader, exhaustive retirement, the shared terminal count CE credit implementation, and 128 prospective candidates per bank. Bit inertia and module readiness both retained 0.99 per update, with thresholds of 0.5 and 1.0, respectively. The pre-RMS module penalty was `3e-5`, random prospect restart probability was `1e-3`, and reflected replacement was enabled.

The runs shared seed 42, the binarized MNIST split of 55,000 training and 5,000 validation examples, and the deterministic order with minibatches of 512.

## Results at epoch 20

Widths are final published module counts. Commits and retirements are cumulative across all 20 epochs, in the same bank order as the widths. The output bank is last. Count CE is the ordinary evaluation loss.

| Depth | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Final bank widths | Commits | Retirements |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 96.26% | 94.84% | 0.5285 | 0.5640 | 161 | 203 | 42 |
| 2 | 95.39% | 94.02% | 0.5429 | 0.5687 | 98 / 163 | 110 / 215 | 12 / 52 |
| 4 | 95.59% | 94.34% | 0.5683 | 0.5931 | 29 / 38 / 68 / 158 | 48 / 56 / 77 / 200 | 19 / 18 / 9 / 42 |
| 8 | 94.95% | 93.56% | 0.5530 | 0.5866 | 5 / 12 / 19 / 27 / 12 / 33 / 52 / 157 | 12 / 24 / 44 / 41 / 25 / 50 / 65 / 196 | 7 / 12 / 25 / 14 / 13 / 17 / 13 / 39 |

Depth 1 had the highest accuracy and lowest count CE on both splits. The output banks finished with 157 to 163 modules. Depths 2, 4, and 8 retained 98, 135, and 160 residual modules, respectively, and finished 0.50 to 1.28 percentage points behind depth 1 in validation accuracy.

Depth 8 retained 52 modules in the last residual bank and five in the first. Its seven residual banks logged 261 commits and 101 retirements. Each depth used one seed and the same 20-epoch budget.

## Residual-bank bypass

On the 5,000-example validation split, we bypassed each residual bank
individually and then all residual banks together. Each intervention
removed the selected bank's votes from the raw residual stream and
recomputed downstream ZoomNorm, readers, and scores with the trained
parameters frozen. The intact evaluations matched the saved epoch-20 metrics.

| Depth | Intact accuracy | Accuracy with each bank bypassed in order | All bypassed accuracy | All bypassed count CE | Predictions changed with all bypassed |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 94.02% | 89.42% | 89.42% | 0.8497 | 10.56% |
| 4 | 94.34% | 92.58% / 92.72% / 92.62% | 65.82% | 1.3096 | 33.44% |
| 8 | 93.56% | 93.50% / 93.82% / 93.54% / 92.98% / 93.98% / 93.42% / 93.02% | 74.80% | 1.1796 | 24.74% |

At depth 4, bypassing any single bank reduced accuracy by 1.62 to 1.76
percentage points, while bypassing all three reduced it by 28.52 points.
At depth 8, the largest single-bank drops were 0.58 and 0.54 points for
banks 4 and 7. Bypassing all seven reduced accuracy by 18.76 points.
The joint drops establish that the trained classifiers depend on residual
votes. Single-bank effects depend on the retained banks and downstream
readers, so the effects cannot be added to estimate the joint bypass.

The existing inference probe (`experiments/probe_unified_lcl.py` in the [historical checkout](README.md#historical-checkout))
reproduces the single-bank bypasses. The all-bank intervention uses the
same empty-bank substitution on every residual bank in one executable.

## Reproduction

From the repository root, run each depth with the original 1/100 radius.

```sh
destination=$(mktemp -d artifacts/udlcl-depth-sweep-20ep-XXXXXXXX)
for depth in 1 2 4 8; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
    --depth "$depth" --epochs 20 --surrogate-radius 0.01 --destination "$destination/run-$depth"
done
```

The [original local run directory](../../artifacts/udlcl-depth-sweep-20ep-5qxx7aBS/) contains the logs, per-epoch metrics, and final executables.

## CQLUT surrogate radius

The follow-up held depth at 4 and varied the central-difference radius as a
fraction of the attainable count mass. All five runs used 20 epochs and the
same seed. Widths list the three residual banks and the output bank.

| Radius | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Final widths |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1/1000 | 82.77% | 82.42% | 0.7373 | 0.7500 | 10 / 14 / 24 / 153 |
| 1/100 | 95.59% | 94.34% | 0.5683 | 0.5931 | 29 / 38 / 68 / 158 |
| 1/64 | 96.03% | 94.50% | 0.5379 | 0.5714 | 30 / 39 / 74 / 154 |
| 1/32 | 95.57% | 94.28% | 0.5493 | 0.5794 | 43 / 51 / 94 / 153 |
| 1/16 | 93.90% | 92.68% | 0.6248 | 0.6561 | 59 / 90 / 148 / 139 |

The 1/64 radius had the highest final validation accuracy and lowest count
CE in the sweep and became the UD-LCL default. To reproduce the sweep,
use the command above with depth 4 and set `--surrogate-radius` to
`0.001`, `0.01`, `0.015625`, `0.03125`, or `0.0625`, using a fresh
destination for each run.
