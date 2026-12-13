# Step 12.e — Compositional LCL with integer residual votes

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

The tanh experiments below record historical configurations. The current training code uses additive accumulators.

All residual blocks grew from empty and changed the representation seen by the classifier. After five epochs, validation accuracy was 86.58% for the shallow control, 64.78% with one residual block and 35.26% with three. Both deeper runs also fit the training split worse. At depth four, the frozen classifier relied strongly on the first block, while bypassing either later block slightly improved validation accuracy.

## Architecture and learning rule

Every residual coordinate carries a pair of nonnegative integer vote counts. A binarized input pixel initializes its pair to `(x, 1 − x)`. Binary voting reads `A > B` and emits zero on a tie. A residual block reads those bits through a shallow LCL bank and adds two independent unary vote counts per coordinate. VoteNorm caps each coordinate's combined mass at 63 by scaling the counts and rounding the one-vote count to the nearest integer with half ties downward. That odd cap preserves the binary majority, including input ties. An empty block passes its stream through exactly. CountQuant still addresses each receiving LUT from its raw mixer count. Both operations use integer arithmetic in the forward path.

The terminal classifier has exact count cross-entropy, exact presence gains and exact finite-intervention bit credit. It sends its published behavioral wishes back through the receiver mixer using the existing narrow receiver surrogate with radius four. Residual receivers use that same surrogate for incoming mixer entries, including the existing slope of magnitude 0.25 per boundary. Binary Vote uses magnitude 0.125 on integer margins −3 through 4. VoteNorm uses the identity at or below the cap and the unrounded normalization Jacobian above it. At each block the direct residual credit and the branch credit are added before continuing upstream.

Residual blocks develop prospective modules against their frozen local output sensitivities. Presence gains are the inner product of those sensitivities with added votes, negated retired votes or the vote difference of a linked refinement. Linked readiness applies the inner product to the vote difference itself, giving unchanged votes exactly zero evidence before RMS normalization. The receiving LUT and output mixer use addressed evidence. Every learner sees the same published forward and backward pass for that minibatch. All layers learn together from empty with ordinary recycling and reference–candidate refinements, using independent local populations.

## Matched run setup

- Cold published programs with 0, 1, and 3 residual blocks followed by one classifier. Residual width is 784. Blocks have trainable 16-entry midpoint-initialized CountQuant receivers, as does the head.
- The existing threshold-128 MNIST binarization, 55,000 training and 5,000 validation examples, the same epoch shuffle, and batches of 512. Each run uses seed 42 for the head and uses deterministic child seeds for the blocks in stream order. Five epochs give 540 minibatch updates.
- The shared prospective capacity and retirement sample are 64 per layer. The experiment uses native tanh readiness with evidence scale 0.1, deterministic bit flips at 0.05, and the earlier stochastic presence probability given by the positive part of readiness clipped to one. The 500,000-logical-bit budget applies per layer. With occupancy ratio `b`, admission and retirement use offsets `−0.1b` and `+0.1b` respectively. Linked refinements keep their zero admission offset.
- Each residual module uses 4,720 logical LUT bits and each classifier module uses 1,604. Sizes count the published computation. The experiment holds the data and training settings fixed across depths. Additional banks increase the parameter and compute budgets.

## MNIST trajectories

Metrics use the published executable at the end of each epoch, evaluated on the full training and validation splits. Cross-entropy is in nats. Widths follow execution order, with the head last.

| Depth | Epoch | Train accuracy | Val. accuracy | Train CE | Val. CE | Module widths | Logical bits |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 1 | 80.13% | 79.94% | 1.39733 | 1.40238 | 44 | 70,576 |
| 1 | 2 | 84.90% | 84.68% | 1.20845 | 1.21509 | 57 | 91,428 |
| 1 | 3 | 86.24% | 85.46% | 1.18444 | 1.19338 | 58 | 93,032 |
| 1 | 4 | 86.85% | 86.02% | 1.15683 | 1.16756 | 59 | 94,636 |
| 1 | 5 | 87.13% | 86.58% | 1.12022 | 1.13067 | 60 | 96,240 |
| 2 | 1 | 47.00% | 46.62% | 1.53421 | 1.53495 | 34 / 51 | 242,284 |
| 2 | 2 | 52.83% | 51.52% | 1.32383 | 1.34521 | 34 / 61 | 258,324 |
| 2 | 3 | 53.03% | 51.92% | 1.37587 | 1.39173 | 34 / 69 | 271,156 |
| 2 | 4 | 49.80% | 49.00% | 1.46956 | 1.49286 | 34 / 78 | 285,592 |
| 2 | 5 | 64.97% | 64.78% | 1.19647 | 1.21287 | 30 / 94 | 292,376 |
| 4 | 1 | 25.77% | 25.74% | 1.84552 | 1.84245 | 24 / 30 / 17 / 35 | 391,260 |
| 4 | 2 | 29.01% | 29.14% | 1.56891 | 1.56987 | 21 / 24 / 21 / 48 | 388,512 |
| 4 | 3 | 40.10% | 40.26% | 1.44467 | 1.44666 | 22 / 27 / 25 / 53 | 434,292 |
| 4 | 4 | 39.68% | 38.90% | 1.45717 | 1.46404 | 28 / 23 / 21 / 61 | 437,684 |
| 4 | 5 | 34.85% | 35.26% | 1.59673 | 1.59292 | 24 / 27 / 21 / 59 | 434,476 |

Depth two improved to its best validation accuracy at epoch five. Depth four peaked at 40.26% in epoch three before both splits deteriorated. In both deeper runs, the train–validation accuracy gap stayed under 1.32 percentage points throughout. The shortfall relative to the shallow control appeared on the training split as well as validation. The experiment uses one seed, and the runs differ in published size and per-update compute.

## Residual activity and reliance

The one-block run acquired 524 residual modules and retired 494 over five epochs, leaving 30 published modules. It also published 338 same-width refinements. Of the 494 retirement episodes, 251 had led to readmission by epoch five, 227 to discard and 16 were pending. The final block changed 40.94% of validation input bits, with mean vote mass 30.94 and zero coordinates subject to VoteNorm. Its final margin fell in the Binary Vote surrogate's support at 30.84% of validation coordinates. Bypassing that block at epoch five with the head held fixed reduced validation accuracy from 64.78% to 10.60% and increased cross-entropy from 1.21287 to 2.30630.

At depth four, all three residual blocks published modules during the first epoch. The first block changed 40.44% of incoming validation bits at epoch five, compared with 18.67% and 8.56% for the next two. VoteNorm capped 99.62% of coordinates after the third block. At the head's input, 14.81% of validation coordinates were within the Binary Vote surrogate's margin support. That fraction measures where a gradient could pass through the final vote. The effects of vote mass, turnover and surrogate support remain confounded in this run.

| Depth-4 block | Acquisitions | Refinements | Retirements | Readmitted | Discarded | Pending |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 255 | 142 | 231 | 93 | 123 | 15 |
| 2 | 351 | 263 | 324 | 130 | 179 | 15 |
| 3 | 408 | 300 | 387 | 155 | 217 | 15 |

These counts cover all five epochs. Retirements count episodes, so the same module can retire more than once. A bypass removes a block's branch votes and re-executes all remaining frozen layers on the resulting stream.

| Depth-4 epoch 5 configuration | Val. accuracy | Val. CE |
| --- | ---: | ---: |
| Published network | 35.26% | 1.59292 |
| Bypass block 1 | 12.44% | 2.51485 |
| Bypass block 2 | 36.24% | 1.56290 |
| Bypass block 3 | 36.14% | 1.50459 |
| Bypass all three | 16.24% | 2.24171 |

## Verification

The tests cover majority ties and surrogate endpoints, the identity and capped VoteNorm branches, integer packed counts, both residual credit paths, unchanged candidate votes, and exact stochastic checkpoint continuation. The full suite passed 200 tests. The checkpoint audit restores the epoch 1 and epoch 5 executables and independently checks all residual streams and terminal counts on 64 validation examples using the packed shallow executor and scalar integer normalization. It also checks widths against cumulative admissions and retirements and reproduces each saved final validation score.

The first deep pilot subtracted separately rounded totals for linked readiness. A numerical check found that an unchanged vote could receive a small nonzero gain before RMS normalization. Both reported deep runs were repeated from empty with direct vote-difference credit. The shallow control uses its existing exact count-loss comparison.

## Reproduction

Run from the repository root with the MNIST archives in `data/mnist`.

```sh
for depth in 1 2 4; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m experiments.step12e_residual --depth "$depth" --epochs 5 \
      --binary-vote-credit narrow --destination artifacts/step12e-residual-mnist-five-verified
done
```

A fresh output directory gives a cold start. Pass `--destination` to select it. The driver writes a resumable checkpoint after each epoch and retains the first and last checkpoints.

Local final checkpoints include the complete epoch histories, per-layer widths and turnover, and optimizer state. Depth 1 (former local output `artifacts/step12e-residual-mnist-five-verified/depth-1/epoch-005.json.gz`) · Depth 2 (former local output `artifacts/step12e-residual-mnist-five-verified/depth-2/epoch-005.json.gz`) · Depth 4 (former local output `artifacts/step12e-residual-mnist-five-verified/depth-4/epoch-005.json.gz`)

## Follow-up with 64 input votes and deterministic additive readiness

The two-layer model started empty. Each pixel initialized its `int64` count pair to `(64, 0)` or `(0, 64)`. The VoteNorm mass cap was 255. The model used the previous data split, seed, batch size, CountQuant resolution, radius-four surrogates, and budget. The additive bit accumulator retained its full history and flipped at 0.5. The module accumulator retained 0.99 of its history, with a deterministic threshold of 1 and the additive budget offset.

An empty residual block gives the head a stream margin of −64 or +64 on every coordinate. Binary Vote's backward slope is zero at both margins because its support is −3 through +4. A residual module therefore receives zero bit and presence evidence while the residual block remains empty. Its admission readiness starts at zero, and the deterministic threshold prevents admission on zero evidence. The classifier's own exact count-loss learning can proceed on the original bits.

| Epoch | Train accuracy | Val. accuracy | Train CE | Val. CE | Residual / head width |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 79.48% | 79.14% | 1.37557 | 1.38037 | 0 / 50 |
| 2 | 82.76% | 82.76% | 1.27543 | 1.28010 | 0 / 52 |
| 3 | 85.41% | 85.40% | 1.24239 | 1.24578 | 0 / 52 |
| 4 | 85.30% | 85.12% | 1.19220 | 1.19525 | 0 / 58 |
| 5 | 86.34% | 86.26% | 1.15520 | 1.15968 | 0 / 60 |

Across 540 minibatches, the residual block made zero bit flips and zero admissions. Validation vote mass stayed at 64, so VoteNorm never applied its cap. The final program occupied 96,240 bits, all in the head. Its complete head state matched the shallow additive count-CE checkpoint, and training and validation metrics matched at every epoch. All 202 tests passed. Final checkpoint (former local output `artifacts/step12e-residual-strong-input-additive/depth-2/epoch-005.json.gz`) · [Shallow comparison](shallow-additive-objectives.md)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12e_residual \
  --depth 2 --epochs 5 --input-vote-mass 64 --mass-cap 255 --additive --binary-vote-credit narrow \
  --destination artifacts/step12e-residual-strong-input-additive
```

## Follow-up with two or three input votes

Two matched five-epoch runs kept the deterministic additive gates and moved the VoteNorm cap back to 63. Initializing each pixel with two or three votes for its original bit put every starting margin inside the backward surrogate's support. Both residual blocks published modules in epoch one.

| Initial votes | Train accuracy | Val. accuracy | Train CE | Val. CE | Residual / head width | Logical LUT bits | Val. accuracy with residual bypassed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 75.20% | 74.06% | 0.99281 | 1.00764 | 39 / 90 | 328,440 | 26.90% |
| 3 | 65.23% | 65.08% | 1.13963 | 1.14706 | 32 / 77 | 274,548 | 12.82% |

The two-vote run led validation accuracy at each epoch and peaked at 74.08% in epoch four. Its residual block admitted and retired 214 and 175 modules, respectively. The three-vote run admitted 172 and retired 140. VoteNorm capped zero validation coordinates at each saved epoch evaluation in both runs. Bypassing the residual branch held the trained head fixed. Both saved models reproduced their full validation metrics after restoration. Two-vote checkpoint (former local output `artifacts/step12e-residual-additive-mass-2/depth-2/epoch-005.json.gz`) · Three-vote checkpoint (former local output `artifacts/step12e-residual-additive-mass-3/depth-2/epoch-005.json.gz`)

Reproduce with the strong-input command above, setting `--mass-cap 63`, `--input-vote-mass 2` or `3`, and a fresh destination for each run.

## Smoothed voting proportion with 16 input votes

Binary Vote still emits the Boolean result of `A > B` in the forward pass. Its default backward rule now differentiates the add-one voting proportion, with utility sensitivities `q(B+1)/(A+B+2)^2` and `−q(A+1)/(A+B+2)^2`. Hidden vote changes still use the inner product of these sensitivities and their signed vote displacements. The CountQuant receiver surrogate and terminal count cross-entropy use their previous rules.

At the two starting vote pairs, `(16,0)` and `(0,16)`, the new rule can pass credit in both channels whenever the downstream wish is nonzero. The respective coefficients on the wish are `(1,−17)/324` and `(17,−1)/324`. The earlier narrow surrogate gave both pairs zero slope.

| Epoch | Train accuracy | Val. accuracy | Train CE | Val. CE | Residual / head width | Logical LUT bits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 76.47% | 75.60% | 1.30794 | 1.30926 | 37 / 50 | 254,840 |
| 2 | 84.57% | 84.22% | 1.19170 | 1.19413 | 39 / 61 | 281,924 |
| 3 | 87.59% | 87.30% | 1.11516 | 1.11713 | 39 / 65 | 288,340 |
| 4 | 86.92% | 86.82% | 1.09001 | 1.09345 | 36 / 68 | 278,992 |
| 5 | 89.17% | 88.16% | 1.03842 | 1.04483 | 41 / 72 | 309,008 |

The depth-two model finished 1.90 percentage points above the shallow additive run and used 3.21 times as many logical LUT bits. Relative to the best earlier depth-two additive result with narrow Binary Vote credit, it finished 14.10 points higher. That comparison also changes initial vote mass from 2 to 16. Both comparisons use one matched seed.

The residual block admitted 165 modules, retired 124 and published 244 same-width refinements. At epoch five it flipped 6.38% of the head's input bits relative to the original pixels. VoteNorm capped 0.039% of validation coordinates. With the classifier frozen, bypassing the block reduced validation accuracy from 88.16% to 60.94% and raised CE from 1.04483 to 1.49014.

All 203 tests passed, including a finite-difference check of the signed vote-displacement credit. The restored checkpoint reproduced its full validation metrics. Its streams and terminal class counts matched the packed executor and scalar VoteNorm on 64 validation examples. Final checkpoint (former local output `artifacts/step12e-residual-proportion-16/depth-2/epoch-005.json.gz`) · Audit (former local output `artifacts/step12e-residual-proportion-16/depth-2/audit.json`)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12e_residual \
  --depth 2 --epochs 5 --input-vote-mass 16 --mass-cap 63 --additive \
  --destination artifacts/step12e-residual-proportion-16
```

## Frozen random input mixer without a fitting budget

The two-layer additive model uses smoothed Binary Vote credit. A seed-42 frozen unary LUT connects each of the 784 input bits to each of the 784 residual coordinates. A LUT output of one contributes a one-vote, while zero contributes a zero-vote. Each initial pair is therefore `(s, 784−s)`, where `s` is the integer mixer count. The initial mass comes from the fan-in. The mixer represents 1,229,312 logical LUT bits and is regenerated from its seed in saved models.

This run disabled the fitting budget and its admission and retirement offsets. VoteNorm still caps mass at 63 after residual addition. The empty branch passes its initial stream through, so its mass is 784 until a residual module is published. After publication, total mass before the cap is at least 784 on each coordinate.

| Epoch | Train accuracy | Val. accuracy | Train CE | Val. CE | Residual / head width | Learned LUT bits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 73.83% | 74.28% | 1.38253 | 1.38776 | 43 / 43 | 271,932 |
| 2 | 81.34% | 81.14% | 1.19381 | 1.20243 | 52 / 56 | 335,264 |
| 3 | 83.68% | 83.26% | 1.12108 | 1.13426 | 63 / 62 | 396,808 |
| 4 | 84.00% | 83.56% | 1.10150 | 1.11476 | 79 / 64 | 475,536 |
| 5 | 84.65% | 83.50% | 1.07959 | 1.10269 | 103 / 66 | 592,024 |

The final model used 1,821,336 logical bits including the frozen mixer. Epoch-five validation accuracy was 4.66 percentage points below the fixed-16-vote run, which used the fitting budget. The input representation and budget both changed between those runs.

The residual block admitted 156 modules, retired 53 and published 218 refinements. VoteNorm capped every coordinate at all five validation evaluations. By epoch five the residual block changed 12.79% of the mixer's binary decisions. With the mixer and head frozen, bypassing the residual block dropped validation accuracy to 56.44% and raised CE to 1.63485.

All 204 tests passed. The final checkpoint reproduced its full validation metrics. Independent projection, packed execution and scalar VoteNorm matched on 64 validation examples. Final checkpoint (former local output `artifacts/step12e-frozen-input-mixer/depth-2/epoch-005.json.gz`) · Audit (former local output `artifacts/step12e-frozen-input-mixer/depth-2/audit.json`)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12e_residual \
  --depth 2 --epochs 5 --input-mixer-seed 42 --mass-cap 63 --additive --no-budget \
  --destination artifacts/step12e-frozen-input-mixer
```

## Trainable input mixer with sparse initialization

The experiment keeps the two-layer additive setup, smoothed Binary Vote credit, a cap of 63, and no fitting budget. Seed 42 initializes each input-to-residual edge independently as identity with probability 0.05, negation with probability 0.05, or off with probability 0.90. An off edge casts zero votes in both channels. Each input address has two independently trainable vote bits, so the sparsity constraint applies only at initialization.

The input mixer uses the utility that reaches the initial vote stream through both the residual and branch paths. Flipping an addressed input-mixer entry adds or subtracts one vote in its channel, so its credit is the corresponding signed utility. Like the other bit updates, the mixer uses visit-normalized evidence and a deterministic additive threshold of 0.5. Mixer and LCL updates use the same frozen minibatch pass. The mixer has 2,458,624 logical LUT entries and its learned entries and accumulators are saved in each checkpoint.

An entry retains its accumulated evidence until it flips and resets to zero. Visit-normalized evidence can reach one on a single minibatch, so inertia can admit a strong single-batch change. The epoch-one flip count of 2,038,490 includes repeat flips across 108 minibatches. It averages 0.77% of all mixer entry slots per minibatch. The mixer started with 122,754 set bits and ended epoch one with 559,336. The number of set bits and the number of flip events measure different things.

| Epoch | Train accuracy | Val. accuracy | Train CE | Val. CE | Residual / head width | Mixer flips in epoch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 82.88% | 83.00% | 1.28760 | 1.28849 | 31 / 48 | 2,038,490 |
| 2 | 89.51% | 89.26% | 1.04208 | 1.05218 | 43 / 66 | 915,077 |
| 3 | 91.06% | 90.56% | 0.95890 | 0.96980 | 45 / 78 | 593,853 |
| 4 | 92.37% | 91.46% | 0.90562 | 0.92195 | 43 / 85 | 439,700 |
| 5 | 92.28% | 91.14% | 0.84820 | 0.86612 | 45 / 92 | 356,466 |

The final mixer had 524,154 set bits and 563,026 entries differed from initialization. Bypassing the residual block with the learned input mixer and classifier held fixed reduced validation accuracy to 83.84%. Restoring the input mixer to its initial values with both trained LCL banks held fixed reduced validation accuracy to 11.66%. These are frozen-component interventions. The final program occupied 2,818,592 logical LUT bits including the trainable input mixer.

All 206 tests passed. The final checkpoint reproduced full validation metrics, and its initial residual stream matched an independent integer evaluation of the trained mixer on 32 validation examples. Final checkpoint (former local output `artifacts/step12e-trainable-sparse-input/depth-2/epoch-005.json.gz`) · Audit (former local output `artifacts/step12e-trainable-sparse-input/depth-2/audit.json`)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12e_residual \
  --depth 2 --epochs 5 --input-mixer-seed 42 --sparse-input-mixer --train-input-mixer \
  --mass-cap 63 --additive --no-budget --destination artifacts/step12e-trainable-sparse-input
```
