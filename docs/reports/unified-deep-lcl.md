# Unified Deep LCL

This archive records the initial benchmark. See the [Step 12.f report](step12-f-unified-deep-lcl.md) for the current architecture and corrected reruns.

## Architecture and learning

Every current model embeds the input into 256 Unary–Count outputs. It stores one
integer count per residual coordinate and one shared scalar mass. Each
residual bank emits a count vector using Unary–Count, a 16-entry midpoint
CQLUT, and Unary–Count. The branch adds its counts to the stream and adds
its published width to the mass. Trainable 16-entry readers use this mass
to address their LUTs. Forward execution requires no vote pair, majority
operation, or rescaling of the residual stream.

Depth counts the constructive output head. Depth 1 uses the trainable
embedding, a trainable CQLUT reader, and the constructive head, with zero
residual banks. Depth 2 has one residual bank and depth 4 has three. The comparison uses the same published-layer policy
at every depth: 64 prospective modules per bank, additive parameter inertia
at 0.5, additive module readiness at 1.0 with decay factor 0.99,
reference–candidate refinement, and retirement with recycling. Each bank
has a 500,000-bit pressure budget. Embedding and stream readers are counted
in the model size separately from the constructive bank budgets. The trainable embedding starts with unary tables that are constant zero or
one with probability 0.45 each, and identity or negation with probability
0.05 each. Constructive banks use the ordinary deep LCL random unary mixer
initializer for input and output tables. All entries can change.

The CQLUT surrogate probes at raw counts \(s \pm M/100\), where \(M\) is the
reader's vote mass. The probes retain fractional counts through quantization
and extend the boundary LUT values outside the valid count range. The signed
output difference is scaled by \(50/M\). Residual gradients propagate in raw
count coordinates with an identity skip. Commit and retirement credit
include the effect of changing the shared mass by one. Parameter flips
and reference–candidate replacements keep mass fixed. The head uses exact
count CE wishes and changes in count CE for structural proposals.

The vectorized training path uses integer-valued affine results. Its binary32
contractions are exact where the integer partial-sum bound permits and
otherwise use wider arithmetic. The inference path uses bit-packed activity
and negation masks and constant-one offsets. Unary moments use row-total
complements with a direct reduction for small complements susceptible to
cancellation.

## Archived benchmark reproduction

```sh
for depth in 1 2 4; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl --depth "$depth"
done
OPENBLAS_NUM_THREADS=1 python -m unittest discover
```

The recorded depth-1 run predates the embedding correction and read pixels
directly. The current command trains depth 1 with an embedding. All recorded runs predate the switch back to ordinary random initialization
for the constructive bank mixers. They used the sparse initialization for
those mixers as well as the embedding. They also used the earlier surrogate
that probes one normalized LUT bin on either side.

The runs use the repository's binarized 55,000/5,000 MNIST split, 512-example
minibatches, seed 42, and matched data order for five epochs. Timings report
CPU seconds by stage and training examples per wall second. Peak RSS is
the process high-water mark and includes loaded data, evaluation and
artifact verification. The profile separates the published forward and
backward pass, fixed embedding/reader updates, constructive-bank work
including prospective credit, and split evaluation.

## Results

![Five-epoch MNIST validation accuracy and loss by depth](figures/unified-deep-lcl-mnist.png)

| Depth | Epoch | Train accuracy | Val accuracy | Train CE | Val CE | Published widths |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 70.06% | 70.06% | 1.5776 | 1.5807 | 56 |
| 1 | 2 | 70.42% | 70.16% | 1.4818 | 1.4879 | 63 |
| 1 | 3 | 70.66% | 70.06% | 1.4457 | 1.4535 | 65 |
| 1 | 4 | 72.43% | 72.00% | 1.4179 | 1.4274 | 71 |
| 1 | 5 | 74.00% | 73.64% | 1.4056 | 1.4139 | 71 |
| 2 | 1 | 63.56% | 63.58% | 1.3252 | 1.3305 | 44, 57 |
| 2 | 2 | 73.67% | 73.60% | 1.1819 | 1.1958 | 53, 71 |
| 2 | 3 | 79.97% | 79.88% | 1.0658 | 1.0712 | 78, 85 |
| 2 | 4 | 82.96% | 82.78% | 0.9979 | 1.0019 | 94, 91 |
| 2 | 5 | 83.17% | 83.72% | 0.9222 | 0.9244 | 112, 103 |
| 4 | 1 | 62.55% | 62.88% | 1.3361 | 1.3372 | 21, 20, 25, 59 |
| 4 | 2 | 77.11% | 76.66% | 1.1229 | 1.1344 | 30, 35, 42, 70 |
| 4 | 3 | 77.63% | 76.94% | 1.0457 | 1.0491 | 41, 47, 53, 81 |
| 4 | 4 | 85.25% | 85.46% | 1.0069 | 1.0157 | 41, 58, 67, 87 |
| 4 | 5 | 87.51% | 87.52% | 0.9246 | 0.9318 | 39, 60, 86, 100 |

| Depth | Final bits | Commits | Retirements | Refinements | Recycled | CPU s | Fit examples/s | Peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 113,884 | 81 | 10 | 94 | 10 | 26.8 | 10,538 | 300.5 |
| 2 | 582,524 | 231 | 16 | 315 | 16 | 61.4 | 4,758 | 330.7 |
| 4 | 664,992 | 355 | 70 | 395 | 70 | 106.8 | 2,713 | 358.5 |

Five-epoch CPU time by phase in seconds.

| Depth | Published forward | Published backward | Fixed updates | Prospective and structural work | Evaluation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.81 | 0.00 | 0.00 | 24.86 | 0.86 |
| 2 | 4.08 | 2.36 | 9.53 | 40.03 | 4.64 |
| 4 | 6.09 | 4.04 | 11.99 | 76.57 | 6.82 |

Epoch-five training batches, in forward reader order. Surrogate coverage is the fraction of positions whose derived difference is nonzero. Count and mass credit are the mean absolute accumulated sensitivities at each reader input. The JSON contains all 16 normalized count bins and the separate exact upper endpoint.

| Depth | Reader | Final mass | Mean normalized count | Coverage | Mean absolute count credit | Mean absolute mass credit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 784 | 0.5258 | 57.76% | 9.08e-05 | 0.00156 |
| 2 | 2 | 896 | 0.5246 | 70.12% | 7.26e-05 | 0.00138 |
| 4 | 1 | 784 | 0.5063 | 49.90% | 6.55e-05 | 0.000926 |
| 4 | 2 | 823 | 0.5064 | 50.90% | 6.17e-05 | 0.000889 |
| 4 | 3 | 883 | 0.5067 | 50.70% | 5.56e-05 | 0.00087 |
| 4 | 4 | 969 | 0.5070 | 67.37% | 4.78e-05 | 0.000856 |

Depth 4 finished 3.80 percentage points above depth 2, while depth 2 finished with slightly lower CE. Both train and validation accuracy improved with depth in this seed. Prospective and structural work dominated training CPU time. The depth-4 model allocated four banks and grew 185 residual modules, so this measures the combined effect of depth and increased constructive capacity.

All 225 repository tests passed. Scalar checks covered affine and packed outputs, grouped RMS statistics, CQLUT endpoints and derivatives, mass and count backpropagation, and lifecycle transitions driven by mass credit. Saved programs gave identical packed and affine logits on every validation example at all three depths.

- Depth 1: [metrics](../../experiments/results/step12f/initial-depth-1-metrics.json) and [executable](../../experiments/results/step12f/initial-depth-1-model.json.gz).
- Depth 2: [metrics](../../experiments/results/step12f/initial-depth-2-metrics.json) and [executable](../../experiments/results/step12f/initial-depth-2-model.json.gz).
- Depth 4: [metrics](../../experiments/results/step12f/initial-depth-4-metrics.json) and [executable](../../experiments/results/step12f/initial-depth-4-model.json.gz).
