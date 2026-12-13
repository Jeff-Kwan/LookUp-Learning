# TIRN implementation and first MNIST comparison

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

TIRN uses one sparse ternary input projection, a stack of constructive
residual blocks, and a sparse ternary affine classifier. Depth counts residual
blocks. Every affine bias begins at zero. The embedding, head, and initial
prospective modules draw 90% zero, 5% positive, and 5% negative weights. Both
runs use 256 residual coordinates, seed 42, and the same binarized MNIST
55,000/5,000 train/validation split and minibatch order.

The mean absolute residual cap is 16, applied after the embedding and each
residual update. Integer normalization rounds each coordinate to nearest with
halves away from zero. Coordinate rounding can put the summed absolute
magnitude above the unrounded cap. Binary activations emit -1 at zero.
Softsign supplies the activation derivative during credit propagation.
The terminal loss is ordinary softmax CE on signed integer logits.

The embedding, classifier and prospective modules use signed additive
evidence and unit increments or decrements at thresholds ±0.5, with
no parameter decay. Biases use the same rule within a signed int32 range.
Published module weights change through reference–candidate replacement.
Each block starts empty and keeps 64 prospective modules. Acquisition,
retirement and refinement use threshold 1.0 and decay factor 0.99. Retirement
can recycle a module into an unlinked slot. Renewal rotates through the
prospective slots. Seeded randomness initializes weights, while parameter
and structural acceptance use deterministic thresholds. The classifier has
fixed capacity, so all structural actions use internal residual utility.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.train_tirn --depths 2 4 --epochs 5
```

| Blocks | Epoch | Train accuracy | Val accuracy | Train CE | Val CE | Published widths |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1 | 55.18% | 55.46% | 17.0486 | 17.1172 | 56, 37 |
| 2 | 2 | 68.08% | 68.16% | 8.2332 | 8.1866 | 53, 28 |
| 2 | 3 | 77.84% | 76.84% | 2.0073 | 2.0272 | 37, 16 |
| 2 | 4 | 53.27% | 52.72% | 18.1077 | 18.1535 | 32, 12 |
| 2 | 5 | 78.23% | 77.52% | 1.9825 | 2.0475 | 31, 11 |
| 4 | 1 | 10.61% | 10.48% | 65.9804 | 65.6461 | 63, 82, 88, 74 |
| 4 | 2 | 25.86% | 25.56% | 55.8490 | 56.2306 | 68, 62, 85, 94 |
| 4 | 3 | 59.62% | 58.36% | 17.1435 | 17.2207 | 71, 54, 56, 55 |
| 4 | 4 | 57.94% | 58.14% | 16.3195 | 16.3111 | 67, 41, 32, 42 |
| 4 | 5 | 46.52% | 45.96% | 20.6769 | 20.8577 | 43, 36, 27, 31 |

Training and split evaluation took 23.7 and 36.8 CPU seconds. The two-block
run recovered after a sharp epoch-four drop. The four-block run peaked at
epoch three and then lost accuracy on both splits. At epoch five the median
validation max-minus-min logit span was 60 for two blocks and 155 for four.
The large integer logits amplify the CE cost of wrong predictions. Both
models had training and validation accuracy within one percentage point at
epoch five. These single-seed runs show unstable optimization under this
setup. They do not isolate the cause.

The final two- and four-block models have 224,768 and 273,408 ternary weight
slots, of which 73,569 and 122,464 are active. They also store 820 and 1,427
integer biases. The trainable statistics are separate from the executable.
Each export matched vectorized logits on 64 examples per epoch. Final packed
execution reproduced accuracy and CE on the full validation split for both
depths. All 218 repository tests passed.

Two-block metrics (former local output `artifacts/tirn-mnist/depth-2/metrics.json`) ·
Four-block metrics (former local output `artifacts/tirn-mnist/depth-4/metrics.json`)

## Parameter inertia at 1.0

Both runs restarted from seed 42, with the parameter threshold increased
from 0.5 to 1.0 for weights and biases. Module threshold and decay remained
1.0 and 0.99, respectively.

| Epoch | 2 blocks train acc. / CE | 2 blocks val acc. / CE | 4 blocks train acc. / CE | 4 blocks val acc. / CE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 78.87% / 1.5088 | 78.82% / 1.4476 | 83.25% / 0.8571 | 82.30% / 0.8919 |
| 2 | 82.91% / 0.8092 | 83.10% / 0.7889 | 84.25% / 1.6386 | 84.22% / 1.5171 |
| 3 | 81.17% / 0.7768 | 80.56% / 0.7816 | 83.32% / 0.6735 | 82.70% / 0.6772 |
| 4 | 81.75% / 0.7586 | 81.32% / 0.7984 | 80.03% / 1.0553 | 80.58% / 1.0505 |
| 5 | 23.75% / 7.0287 | 23.64% / 7.1154 | 76.05% / 1.0936 | 75.80% / 1.1017 |

The four-block run improved at every matched epoch, but accuracy fell after
epoch two. The two-block run improved through epoch four before both splits
collapsed at epoch five.

Two-block metrics (former local output `artifacts/tirn-mnist-inertia-1/depth-2/metrics.json`) ·
Four-block metrics (former local output `artifacts/tirn-mnist-inertia-1/depth-4/metrics.json`)

## Constructive output head at parameter inertia 0.5

The fixed classifier was replaced by a constructive bank of ternary
detectors and class-logit contributions. The head uses exact isolated softmax
CE gains for admission, retirement, and reference replacement. Its prospective
parameters develop from the published logit sensitivities. Both architectures
started from empty banks, with the same 256-coordinate stream and module
readiness settings. Depth below counts only residual banks.

| Epoch | 1 block train acc. / CE | 1 block val acc. / CE | 3 blocks train acc. / CE | 3 blocks val acc. / CE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 79.75% / 0.7159 | 78.84% / 0.7288 | 78.57% / 0.6974 | 78.18% / 0.7221 |
| 2 | 76.32% / 0.7936 | 74.94% / 0.8284 | 69.55% / 0.9603 | 70.24% / 0.9562 |
| 3 | 78.84% / 0.7662 | 78.08% / 0.7932 | 78.31% / 0.7145 | 78.44% / 0.7305 |
| 4 | 72.33% / 0.8863 | 71.60% / 0.9155 | 73.76% / 0.9261 | 72.86% / 0.9528 |
| 5 | 75.05% / 0.8625 | 74.16% / 0.9175 | 76.65% / 0.8077 | 75.52% / 0.8342 |

The final head width was 10 in both runs. The residual widths were 2 and
[0, 1, 1]. At matched total bank counts, both runs lowered final CE compared
with the fixed-head experiments at threshold 0.5. The two-bank model lost
3.36 percentage points of validation accuracy, while the four-bank model
gained 29.56 points. Moving a bank from the residual stream to the output
also changes the model topology. These runs do not isolate a depth effect.

One-block metrics (former local output `artifacts/tirn-mnist-constructive-head/depth-1/metrics.json`) ·
Three-block metrics (former local output `artifacts/tirn-mnist-constructive-head/depth-3/metrics.json`)
