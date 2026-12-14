# Step 14.1 — Direct bit learning in ICL

These experiments isolate what happens when published Boolean
parameters learn in place. They build on the [ICL architecture and
refinement results](step14-integer-count-lookup.md) from Step 14.
The hybrid comparisons update a subset of projections or receiver
LUTs directly while keeping refinement elsewhere. Reproduce those hybrid
experiments from revision `e72355a` using the
[historical checkout guide](README.md#historical-checkout). The direct
experiments below use the active [ICL runner](../../experiments/train_icl.py).

## Standalone direct bit learning

The direct learner trains a frozen ICL executable by computing all
projection evidence before applying bit flips. It shares the addressed
moment and readiness kernels with refinement. The direct optimizer
stores signed readiness per bit. The decay factor is 0.99 and is
independent of the minibatch threshold. No prospective projection or
replacement-score context is constructed for the direct path.

The tests cover scalar addressed evidence and threshold crossings,
scheduled endpoints, frozen update order, and packed inference. A
40-minibatch comparison against the earlier fully in-place code matched
published parameters, scores, flips and readiness bit for bit, including
soft targets. The mixed refinement replay also matched bit for bit
before and after the refactor.

### Shallow direct ICL on the synthetic domains

A sparse in-place embedding feeds one CQLUT–UC classifier, with zero
residual blocks. Each seed sees all 64 examples for 300 full-batch
updates at threshold 1.0. The paired comparator is the saved default
ICL run from [Step 14](step14-integer-count-lookup.md#synthetic-finite-domain-comparison). Per-seed outcomes are correct counts out of 64 or
probability RMSE, in seed order 42, 43, 44. Throughput measures only
fitting for direct ICL. Both use 8,192 bits for Boolean tasks and
12,800 bits for probability tasks.

| Task | Direct outcome | Paired outcome | Direct mean count CE | Paired mean count CE | Direct first-exact update | Direct fit examples/s |
| --- | --- | --- | ---: | ---: | --- | ---: |
| majority | 64 / 64 / 64 | 64 / 64 / 64 | 0.3197 | 0.2827 | 12 / 15 / 11 | 8,465 |
| interval | 62 / 58 / 59 | 61 / 53 / 61 | 0.3229 | 0.3342 | 114 / 85 / — | 8,031 |
| parity | 38 / 29 / 44 | 40 / 34 / 36 | 0.6872 | 0.6873 | — / — / — | 8,578 |
| nonmonotonic | 44 / 46 / 43 | 42 / 43 / 49 | 0.5326 | 0.5290 | — / — / — | 9,313 |
| teacher | 57 / 52 / 61 | 48 / 54 / 55 | 0.3642 | 0.3596 | — / — / — | 9,676 |
| triangle | 0.0378 / 0.0398 / 0.0394 | 0.0410 / 0.0393 / 0.0437 | 0.4995 | 0.5004 | — / — / — | 3,855 |
| sinusoid | 0.0420 / 0.0453 / 0.0455 | 0.0484 / 0.0559 / 0.0453 | 0.4014 | 0.4055 | — / — / — | 4,327 |

The synthetic metrics record per-update accuracy or RMSE and count CE,
throughput, flip frequency, and final readiness distributions.

### One-block direct ICL with linear threshold

The one-block model trains all projections directly, with a threshold
that rises linearly from 0.5 to 2.0 across 300 full-domain updates.
The saved shallow direct run uses constant threshold 1.0. This
comparison changes both depth and schedule. Results are in seed order
42, 43, and 44. Boolean tasks report final correct counts out of 64.
Triangle and shifted sinusoid report probability RMSE.

| Task | Shallow constant | One block, linear | Mean count CE, shallow → one block | One-block first exact update | One-block published bits |
| --- | --- | --- | ---: | --- | ---: |
| majority | 64 / 64 / 64 | 64 / 64 / 64 | 0.3197 → 0.0042 | 10 / 10 / 12 | 145,408 |
| interval | 62 / 58 / 59 | 64 / 64 / 64 | 0.3229 → 0.0041 | 38 / 37 / 46 | 145,408 |
| parity | 38 / 29 / 44 | 64 / 64 / 64 | 0.6872 → 0.0081 | 127 / 100 / 125 | 145,408 |
| nonmonotonic | 44 / 46 / 43 | 64 / 63 / 64 | 0.5326 → 0.0144 | 81 / 93 / 87 | 145,408 |
| teacher | 57 / 52 / 61 | 64 / 63 / 64 | 0.3642 → 0.0218 | 49 / 34 / 47 | 145,408 |
| triangle | 0.0378 / 0.0398 / 0.0394 | 0.0357 / 0.0358 / 0.0361 | 0.4995 → 0.4982 | — / — / — | 150,016 |
| sinusoid | 0.0420 / 0.0453 / 0.0455 | 0.0399 / 0.0398 / 0.0399 | 0.4014 → 0.3972 | — / — / — | 150,016 |

The [run directory](../../artifacts/step14-1-synthetic-one-block-linear-HpO7XMkQ/) contains all per-update metrics and
final readiness distributions. Run `python -m experiments.step14_synthetic
--blocks 1 --bit-threshold 0.5 --threshold-schedule linear --threshold-end 2.0`
with `--seed` and a fresh `--destination`.

### Matched 20-epoch MNIST runs

Both use the same zero-block model, seed 42, 55,000/5,000 split,
minibatches of 512, and 410,624 published bits. The 2,160 updates use
either threshold 1.0 throughout or a linear schedule from 0.5 on
update 1 to 2.0 on the final update. Wall throughput includes fitting
and minibatch telemetry. It excludes evaluation and checkpointing.
The two runs overlapped on the host.

| Schedule | Final train accuracy | Final val accuracy | Final train CE | Final val CE | Best val accuracy | Lowest val CE | Fit examples/s | Fit wall s | Fit CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant 1.0 | 91.10% | 89.98% | 0.72723 | 0.74879 | 90.54% (E15) | 0.74879 (E20) | 8,764 | 125.5 | 107.7 |
| Linear 0.5 → 2.0 | 91.89% | 90.78% | 0.68198 | 0.70744 | 91.06% (E15) | 0.70707 (E16) | 8,713 | 126.2 | 108.8 |

In this seed, the linear schedule improved final validation accuracy
by 0.80 percentage points and lowered final count CE by 0.04135.
It made 552,490 flips in the first five epochs and 30,922 in the last
five, versus 293,524 and 109,038 at constant threshold. The saved
checkpoints' affine and packed scores agreed on all 5,000 validation
examples.

Selected validation checkpoints track the effect over training. Best
accuracy and lowest CE can occur at different epochs.

| Schedule | Epoch | Validation accuracy | Validation count CE |
| --- | ---: | ---: | ---: |
| Constant 1.0 | 1 | 86.56% | 0.97681 |
| Constant 1.0 | 5 | 89.18% | 0.78787 |
| Constant 1.0 | 10 | 89.22% | 0.76865 |
| Constant 1.0 | 15 | 90.54% | 0.75228 |
| Constant 1.0 | 20 | 89.98% | 0.74879 |
| Linear 0.5 → 2.0 | 1 | 88.06% | 0.87522 |
| Linear 0.5 → 2.0 | 5 | 89.94% | 0.76292 |
| Linear 0.5 → 2.0 | 10 | 90.92% | 0.72218 |
| Linear 0.5 → 2.0 | 15 | 91.06% | 0.70715 |
| Linear 0.5 → 2.0 | 20 | 90.78% | 0.70744 |

Flip frequency divides the number of flips by the number of bits in
that family times the number of minibatches.

| Schedule | Bit family | Total flips | Flips per bit per minibatch |
| --- | --- | ---: | ---: |
| Constant 1.0 | embedding outgoing | 625,687 | 0.0722% |
| Constant 1.0 | head outgoing | 2,692 | 0.0243% |
| Constant 1.0 | head receiving | 1,505 | 0.0170% |
| Linear 0.5 → 2.0 | embedding outgoing | 738,508 | 0.0852% |
| Linear 0.5 → 2.0 | head outgoing | 2,917 | 0.0264% |
| Linear 0.5 → 2.0 | head receiving | 1,516 | 0.0171% |

Readiness below is measured after the last minibatch's accepted flips
have reset to zero. The run files also record distributions at each
epoch boundary.

| Schedule | Bit family | 5th percentile | Median | 95th percentile | Negative | Zero |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Constant 1.0 | embedding outgoing | -4.224 | -0.000 | 0.483 | 62.52% | 11.14% |
| Constant 1.0 | head outgoing | -96.763 | -53.306 | -0.000 | 98.16% | 0.37% |
| Constant 1.0 | head receiving | -86.974 | -0.000 | 0.000 | 67.97% | 29.15% |
| Linear 0.5 → 2.0 | embedding outgoing | -4.958 | -0.000 | 0.713 | 57.18% | 11.76% |
| Linear 0.5 → 2.0 | head outgoing | -97.720 | -56.793 | -0.000 | 96.02% | 0.92% |
| Linear 0.5 → 2.0 | head receiving | -84.349 | -0.000 | 0.000 | 62.79% | 31.54% |

The [run directory](../../artifacts/step14-direct-bit-7IFrcxNv/) contains both MNIST runs and all 21
synthetic runs. Reproduce from the repository root with one BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.train_icl --blocks 0 --epochs 20 \
  --bit-threshold 1.0 --destination artifacts/direct-constant
python -m experiments.train_icl --blocks 0 --epochs 20 \
  --bit-threshold 0.5 --threshold-schedule linear --threshold-end 2.0 \
  --destination artifacts/direct-linear
for seed in 42 43 44; do
  python -m experiments.step14_synthetic --seed "$seed" \
    --destination artifacts/direct-synthetic
done
```

## Threshold comparison across residual depths

The one- and three-block runs extend the shallow comparison above.
All used a sparse embedding, fully in-place updates, seed 42, and
20 MNIST epochs. Within each depth, both schedules used the same
initialization and minibatch order. Throughput uses fitting time and
excludes evaluation and checkpoint writes. Each pair of depths ran
concurrently.

| Residual blocks | Threshold | Final train accuracy | Final val accuracy | Final train CE | Final val CE | Best val accuracy | Lowest val CE | Published bits | Total bit flips | Fit wall s | Fit examples/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Constant 1.0 | 91.10% | 89.98% | 0.72723 | 0.74879 | 90.54% (E15) | 0.74879 (E20) | 410,624 | 629,884 | 125.5 | 8,764 |
| 1 | Constant 1.0 | 97.64% | 95.38% | 0.54371 | 0.59345 | 95.88% (E19) | 0.58260 (E19) | 547,840 | 1,674,516 | 174.6 | 6,301 |
| 1 | Linear 0.5 → 2.0 | 98.10% | 95.72% | 0.49523 | 0.55251 | 95.88% (E12) | 0.54795 (E15) | 547,840 | 1,605,166 | 170.5 | 6,453 |
| 3 | Constant 1.0 | 97.33% | 95.50% | 0.48471 | 0.53264 | 95.76% (E18) | 0.52569 (E18) | 822,272 | 2,965,983 | 253.7 | 4,336 |
| 3 | Linear 0.5 → 2.0 | 98.41% | 96.20% | 0.45458 | 0.51028 | 96.44% (E17) | 0.50695 (E17) | 822,272 | 2,394,087 | 250.3 | 4,395 |

Linear annealing improved final validation accuracy by 0.34 points at
one block and 0.70 points at three blocks. It also lowered final
validation count CE at both depths. At one block, the linear schedule
reached the same best validation accuracy as constant threshold at
epoch 12 instead of epoch 19. At three blocks, the linear run reached
its best accuracy (96.44%) and lowest count CE (0.50695) at epoch 17.

Use `--fully-inplace --blocks N --epochs 20 --bit-threshold 1.0` for
the constant runs. For the linear runs, use `--bit-threshold 0.5
--threshold-schedule linear --threshold-end 2.0` with the same depth
and epoch options. Per-epoch metrics and checkpoints are in the
[constant runs](../../artifacts/step14-1-direct-depth-20ep-11Lfy6z9/) and [linear runs](../../artifacts/step14-1-direct-depth-linear-20ep-HbiAwogu/).

## Learned CQLUTs after 20 epochs

The six fully in-place MNIST checkpoints start from the same 16-entry
midpoint table, `0000000011111111`, for every CQLUT. We counted changed
tables and entries, and transitions between adjacent entries. A single
transition is threshold-shaped in either direction. Constant tables
have no transition, and multiple transitions indicate a nonmonotonic
response.

To measure the behavior the models encounter, we ran each saved
checkpoint on all 5,000 validation examples and repeated the transition
count in increasing order over the bins visited by each LUT. We also
repeated the test using only bins hit by at least 50 examples (1% of
validation). The visit-weighted change rate is the fraction of reads
where the learned table differs from the midpoint initializer at the
same address. This uses the learned network's addresses throughout.

| Residual blocks | Schedule | Changed tables | Changed entries | One transition, all bins | Multiple transitions, all bins | Multiple transitions, visited bins | Multiple transitions, bins visited by ≥1% | Reads changed from init |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Constant 1.0 | 198 / 256 | 805 / 4,096 | 115 | 140 | 0 | 0 | 35.88% |
| 0 | Linear 0.5 → 2.0 | 235 / 256 | 838 / 4,096 | 42 | 214 | 0 | 0 | 34.43% |
| 1 | Constant 1.0 | 558 / 640 | 1,908 / 10,240 | 168 | 471 | 202 | 150 | 33.17% |
| 1 | Linear 0.5 → 2.0 | 595 / 640 | 2,408 / 10,240 | 74 | 566 | 170 | 127 | 34.18% |
| 3 | Constant 1.0 | 1,325 / 1,408 | 6,088 / 22,528 | 156 | 1,250 | 541 | 320 | 39.36% |
| 3 | Linear 0.5 → 2.0 | 1,383 / 1,408 | 5,710 / 22,528 | 61 | 1,347 | 462 | 304 | 41.47% |

Between 77% and 98% of tables changed. On visited bins, the shallow
classifiers had either one transition or a constant response. They
showed one transition in 156 constant-schedule LUTs and 162
linear-schedule LUTs. The remaining shallow LUTs were constant on
their observed bins. Many shallow LUTs had multiple transitions when
all 16 entries were considered.

The deeper networks retained many nonmonotonic responses even on bins
visited by at least 1% of examples. These responses were concentrated
in the residual projections. Only two classifier LUTs in each
three-block checkpoint had multiple transitions on these commonly
visited bins. One residual table was `0000000001000000`. Its outputs
on bins 8, 9, and 10 were `0, 1, 0`, with 635, 4,283, and 61 validation
visits, respectively. This is a learned count interval on the observed
bins.

## Shallow five-epoch direct-bit control

The initial shallow control used the same initialization, one
CQLUT–UC classifier after the embedding, and bit threshold 0.5
as the initial Step 14 refinement run. It updated the published
embedding and classifier bits directly. Both programs used 410,624
logical bits.

| Learning | Train accuracy | Val accuracy | Train count CE | Val count CE |
| --- | ---: | ---: | ---: | ---: |
| Paired refinement | 85.47% | 85.52% | 0.83919 | 0.84499 |
| Fully in place | 88.60% | 88.06% | 0.78822 | 0.80014 |

Each cell below gives validation accuracy and count CE.

| Learning | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired refinement | 52.18% / 1.88812 | 70.08% / 1.25459 | 84.56% / 0.90870 | 86.30% / 0.83643 | 85.52% / 0.84499 |
| Fully in place | 88.08% / 0.87694 | 87.00% / 0.89819 | 88.18% / 0.88853 | 88.40% / 0.80516 | 88.06% / 0.80014 |

The direct control finished 2.54 points ahead in validation accuracy.
Its classifier surrogate coverage was 9.2% at epoch five, compared
with 6.3% for shallow refinement. Fitting took 28.9 s, or 9,516
examples/s, with 27.3 s timed step CPU and 167.2 MiB peak RSS. The
separate serial inference benchmark measured 7.4 ms affine and 17.9 ms
packed per 1,024 examples.

Run `python -m experiments.train_icl --blocks 0 --epochs 5 --bit-threshold 0.5` with a
fresh destination. The [saved direct control](../../artifacts/step14-icl-mnist-TQKT153Q/control-final/direct-control/) holds
its metrics and checkpoint. See [Step 14](step14-integer-count-lookup.md#runtime-and-verification)
for the initial refinement runtime measurements and benchmark protocol.

## Fully in-place three-block ICL

The embedding, residual CQLUTs and unary LUTs, and classifier all
learned directly for five epochs at bit threshold 1.0. All three
configurations used the same initialization, seed 42, and 822,272
published bits.

| Learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Fit wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default paired refinement | 94.41% | 93.30% | 0.64597 | 0.66898 | 111.0 |
| Grouped residual refinement | 93.59% | 92.50% | 0.53956 | 0.56657 | 74.9 |
| Fully in place | 93.28% | 92.08% | 0.52833 | 0.55690 | 56.7 |

| Fully in-place epoch | Train accuracy | Val accuracy | Train count CE | Val count CE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 83.09% | 82.12% | 0.88258 | 0.89182 |
| 2 | 91.35% | 90.42% | 0.60966 | 0.63437 |
| 3 | 92.39% | 91.30% | 0.55599 | 0.58594 |
| 4 | 91.74% | 90.32% | 0.56674 | 0.59942 |
| 5 | 93.28% | 92.08% | 0.52833 | 0.55690 |

Fully in-place learning took roughly half the fitting time of the
default and lowered validation count CE by 0.11208. Validation
accuracy was 1.22 points lower. Fitting times describe the individual
runs and can reflect host load.

Run `python -m experiments.train_icl --blocks 3 --epochs 5`
with a fresh destination. The [saved three-block run](../../artifacts/step14-icl-fully-inplace-kgIdpVoV/blocks-3/)
contains the per-epoch metrics and checkpoint.

## In-place CQLUT learning

With `--inplace-receivers`, unary columns use the same frozen published
reader activations for both reference and candidate. The receiver LUTs
learn directly from the frozen published unary columns and addressed
receiver evidence. Direct receiver inertia remains with the published
reader through unary transitions and candidate renewal. All runs used
ordinary initialization, functional retirement, thresholds of 1.0 for
bit inertia and module readiness, five MNIST epochs, and seed 42.

| Blocks | Receiver learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Receiver flips | Candidate unary flips | Refinements | Retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Paired | 88.15% | 88.10% | 0.77527 | 0.78483 | 2,283 | 1,342,159 | 4,072 | 887 |
| 0 | In place | 87.18% | 87.26% | 0.83003 | 0.83871 | 1,769 | 1,199,423 | 3,656 | 821 |
| 1 | Paired | 88.83% | 88.60% | 0.70037 | 0.71302 | 13,424 | 1,303,327 | 4,828 | 661 |
| 1 | In place | 89.03% | 88.74% | 0.75283 | 0.76625 | 15,525 | 1,111,688 | 3,773 | 439 |
| 3 | Paired | 86.07% | 85.08% | 0.66738 | 0.68258 | 35,546 | 1,470,421 | 5,321 | 510 |
| 3 | In place | 86.27% | 86.00% | 0.73904 | 0.74820 | 48,332 | 1,266,385 | 3,843 | 297 |

In the paired runs, receiver flips develop prospective LUTs. In the in-place
runs, receiver flips change published LUTs. See the [new run outputs](../../artifacts/step14-icl-inplace-QdJm4GSz/)
for per-epoch telemetry and packed checkpoints.

## Direct embedding and receiver learning

With `--inplace-embedding --inplace-receivers`, the embedding and receivers
update their published LUT bits from frozen minibatch credit. The embedding
has no candidates or retirement transitions. Unary columns in the residual
projections and head still refine and retire. Both conditions used in-place
receivers, ordinary initialization, functional retirement, thresholds of
1.0 for bit inertia and module readiness, seed 42 and five MNIST epochs.

| Blocks | Embedding learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Embedding flips | Receiver flips | All refinements | All retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Refined | 87.18% | 87.26% | 0.83003 | 0.83871 | 1,194,810 | 1,769 | 3,656 | 821 |
| 0 | In place | 90.39% | 89.20% | 0.80196 | 0.82279 | 293,708 | 1,498 | 909 | 2 |
| 1 | Refined | 89.03% | 88.74% | 0.75283 | 0.76625 | 884,220 | 15,525 | 3,773 | 439 |
| 1 | In place | 94.13% | 93.00% | 0.68660 | 0.70849 | 474,268 | 9,146 | 2,175 | 228 |
| 3 | Refined | 86.27% | 86.00% | 0.73904 | 0.74820 | 748,472 | 48,332 | 3,843 | 297 |
| 3 | In place | 92.97% | 91.38% | 0.59694 | 0.63467 | 662,869 | 54,673 | 2,403 | 163 |

Embedding flips are prospective in the refined rows and published in
the in-place rows. The [new runs](../../artifacts/step14-icl-direct-embedding-9Jh5jqbt/) include per-projection
counts and packed checkpoints.

## Paired CQLUT refinement with a direct embedding

The new runs pair each CQLUT with its outgoing unary column for
refinement. The comparison runs develop CQLUTs in place and refine
the unary columns separately. The embedding learns in place in both
conditions. Both use ordinary initialization, functional retirement,
thresholds of 1.0 for bit inertia and module readiness, seed 42, and
five MNIST epochs.

| Blocks | Receiver learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Embedding flips | Receiver flips | All refinements | All retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | In place | 90.39% | 89.20% | 0.80196 | 0.82279 | 293,708 | 1,498 | 909 | 2 |
| 0 | Paired | 89.46% | 88.70% | 0.81271 | 0.83227 | 277,701 | 1,647 | 1,071 | 1 |
| 1 | In place | 94.13% | 93.00% | 0.68660 | 0.70849 | 474,268 | 9,146 | 2,175 | 228 |
| 1 | Paired | 94.77% | 93.76% | 0.67590 | 0.69877 | 450,798 | 8,426 | 2,715 | 304 |
| 3 | In place | 92.97% | 91.38% | 0.59694 | 0.63467 | 662,869 | 54,673 | 2,403 | 163 |
| 3 | Paired | 94.41% | 93.30% | 0.64597 | 0.66898 | 560,390 | 25,617 | 4,035 | 443 |

Embedding flips are direct published updates in both conditions.
Receiver flips are prospective in the paired condition. The [new runs](../../artifacts/step14-icl-paired-direct-embedding-xRnZYA23/) include per-projection
counts and packed checkpoints.

## Direct output projection

A three-block ICL model trained for five epochs with the default settings
and `--inplace-output`. Both output LUT families used direct updates from
frozen count-CE credit. The residual projections retained paired
refinement and retirement.

| Output learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Head refinements | Head retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Refinement | 94.41% | 93.30% | 0.64597 | 0.66898 | 1,254 | 4 |
| In place | 94.03% | 93.04% | 0.61763 | 0.64864 | 0 | 0 |

The [run directory](../../artifacts/step14-icl-inplace-output-wbNaDGDc/blocks-3/) holds the checkpoint and epoch metrics.

## Direct output CQLUTs with unary refinement

The one-block grouped ICL run used `--grouped-residuals --inplace-output-receiver`.
Classifier CQLUTs learned in place. The classifier's unary columns
retained refinement and retirement. Both conditions used seed 42 and
five MNIST epochs with the same embedding and residual settings.

| Classifier learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Head refinements | Head retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired output refinement | 95.15% | 94.24% | 0.67296 | 0.69546 | 1,155 | 0 |
| In-place output CQLUTs | 95.57% | 94.38% | 0.62948 | 0.65742 | 950 | 0 |

The [run directory](../../artifacts/step14-icl-grouped-direct-head-reader-k9MvBKms/blocks-1/) contains per-epoch metrics and the checkpoint.


### Three-block follow-up

The three-block grouped run used the same direct output CQLUT policy,
with output unary columns still eligible for refinement and retirement.
Both conditions ran for five MNIST epochs using seed 42.

| Classifier learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Head refinements | Head retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired output refinement | 93.59% | 92.50% | 0.53956 | 0.56657 | 1,447 | 0 |
| In-place output CQLUTs | 91.78% | 91.24% | 0.69143 | 0.70151 | 1,206 | 0 |

In-place output CQLUTs peaked at 91.46% validation accuracy and
0.63940 count CE in epoch four. Both metrics declined in epoch five.
The [run directory](../../artifacts/step14-icl-grouped-direct-head-reader-k9MvBKms/blocks-3/) contains per-epoch metrics and the checkpoint.
