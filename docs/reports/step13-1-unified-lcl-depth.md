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

## Reproduction

From the repository root, run each depth with the canonical defaults.

```sh
destination=$(mktemp -d artifacts/udlcl-depth-sweep-20ep-XXXXXXXX)
for depth in 1 2 4 8; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
    --depth "$depth" --epochs 20 --destination "$destination/run-$depth"
done
```

The [original local run directory](../../artifacts/udlcl-depth-sweep-20ep-5qxx7aBS/) contains the logs, per-epoch metrics, and final executables.
