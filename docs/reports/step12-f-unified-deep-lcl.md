# Step 12.f — Unified Deep LCL

Unified Deep LCL (UD-LCL) carries one integer count per residual coordinate and applies [ZoomNorm before every stream reader](#zoomnorm-placement), including the classifier reader. Unary–Count projections and 16-entry count-addressed LUTs implement the trainable embedding, residual branches, and constructive classifier. In the corrected five-epoch MNIST runs before ZoomNorm, depth 4 achieved the highest validation accuracy and lowest validation loss. Depth 1 came within 0.84 percentage points of its validation accuracy with 41% of its training wall time.

## How the design evolved

[Step 12.e](step12-e-residual-lcl.md) carried separate one- and zero-vote counts. Binary Vote converted each pair to a bit, and VoteNorm capped its mass. Its first runs showed that a constructive block could learn and that bypassing it could destroy useful computation. Stacking more blocks still degraded both training and validation accuracy. The follow-ups varied the fixed votes assigned to each input, the mass cap, and the Binary Vote surrogate. The smoothed voting proportion supplied credit beyond the immediate majority boundary, but the architecture still required separate choices for the initial mass, the cap, and the Binary Vote derivative.

Replacing fixed input votes with a random mixer separated the embedding from pixel identity. The frozen mixer left the representation fixed and, in the recorded run, every coordinate hit the VoteNorm cap. A trainable sparse embedding improved the earlier residual model substantially. Restoring that learned embedding to its initial values with the trained banks held fixed reduced validation accuracy to near chance. The important result was that the input mapping itself had to learn. The fixed unary classifier and the constructive LCL head were both explored. UD-LCL retains the constructive head so that its class-vote functions can be acquired, refined, and retired under the terminal objective. The [Unary–Count implementation](unary-count-projection.md) supplied the common affine execution and batch evidence reductions for these projections.

[TIRN](tirn-mnist.md) was a separate discrete alternative. It translated unary projections into ternary affine layers, used binary activations and an integer L1 cap, and trained on softmax of integer logits. Its constructive variants demonstrated that the additive learning policy also works with ternary parameters. Their results prompted probes of parameter activity, module turnover, and initialization. UD-LCL carries forward the constructive policy and batched affine computation while using unary LUTs, programmable count readers, and count cross-entropy.

The [first unified benchmark](unified-deep-lcl.md) introduced the single-count stream. It also omitted the trainable embedding at depth 1, extended sparse initialization to bank mixers, and used a surrogate that probed a whole normalized LUT bin on either side. The final configuration trains the embedding at every depth, restricts sparse initialization to the embedding, restores ordinary random bank mixers, and uses the 1%-of-mass surrogate. The results below come from the corrected runs. The corrections were evaluated together on one seed, so their individual effects remain unmeasured.

## Forward execution before ZoomNorm

A Unary–Count projection assigns a two-entry Boolean table \(U_{ji}\) to each input-output connection. On binary input \(x\), its integer output is

\[
S_j=\sum_i U_{ji}(x_i), \qquad
W_{ji}=U_{ji}(1)-U_{ji}(0),\qquad b_j=\sum_i U_{ji}(0).
\]

This gives the exact affine form \(S=Wx+b\). The vectorized trainer uses this form and inference supports packed integer execution. The MNIST embedding projects 784 input bits onto 256 counts and initializes the mass to \(M=784\). Each embedding connection begins as constant zero or constant one with probability 0.45 each, or as identity or negation with probability 0.05 each. Every entry is trainable.

A count-addressed LUT (CQLUT) reads \(H(s;M)=T[\min(15,\lfloor16s/M\rfloor)]\). All receiving LUTs have 16 trainable entries initialized to a midpoint threshold. A residual block proceeds as follows.

1. A CQLUT reader turns each stream count into a bit using the current mass.
2. A constructive bank maps those bits through Unary–Count mixers and its own CQLUTs. These CQLUTs use the mixer fan-in as their mass.
3. A unary readout emits a 256-coordinate count vector \(V\). With \(w\) published modules in the bank, the skip update is \((S,M)\leftarrow(S+V,M+w)\).

The final stream reader feeds the same kind of bank, whose readout emits ten class counts \(o\). Depth includes this head. The depth-1 model has zero residual banks and still learns its embedding, stream reader, and head. Depths 2 and 4 have one and three residual banks respectively.

## Backward credit and construction before ZoomNorm

For target \(y\) and \(C\) classes, the terminal loss is \(-\log((o_y+1)/(\sum_c o_c+C))\). The head evaluates exact loss changes for isolated structural proposals. Its downstream wish for a receiver feature is the loss gain from forcing that feature to one versus zero.

Within the network, the count surrogate turns a wish \(q\) into the count sensitivity

\[
G_s=\frac{50q}{M}\big[H(s+0.01M;M)-H(s-0.01M;M)\big].
\]

The probes retain fractional counts through addressing and use endpoint values outside the valid range. A stream reader also contributes \(G_M=-\sum_j G_{s,j}s_j/M\), from differentiating the normalized coordinate. The skip adds the direct downstream sensitivities to the branch sensitivities. Adding a module to a residual block changes the emitted count vector and raises mass by one, so its first-order gain is \(G_S^\top V_{\rm module}+G_M\). Retirement subtracts both contributions. A same-width refinement uses the difference between candidate and reference vote vectors at fixed mass.

Mixer evidence uses the signed count displacement of an addressed LUT-bit flip. Receiving entries collect the ordinary finite-intervention evidence for their addressed bit. The embedding, readers, and prospective bank entries use RMS-normalized signed evidence and additive inertia with retention factor \(1\). Crossing the bit threshold \(0.5\) flips the bit and resets its accumulator. Evidence moments are reduced in batches.

Each bank starts with an empty published program and 64 prospective modules. A candidate is judged against zero for admission or against its own published reference for refinement. RMS-normalized module gain enters an additive readiness accumulator with retention factor \(0.99\) and threshold \(1.0\). At occupancy \(b=\text{published logical bank bits}/500{,}000\), admission uses \(r_{\rm on}-b\), retirement uses \(r_{\rm off}+b\), and same-width refinement uses its unshifted readiness. The occupancy ratio is unclamped. Retired modules can recycle into the prospective pool. Weak prospects can be refreshed by reflected stochastic replacement. Parameter flips and structural threshold decisions are deterministic given their evidence.

## Corrected MNIST results

The runs used the binarized 55,000/5,000 train/validation split, seed 42, batch size 512, and the same data order for five epochs. The 500,000-bit budget applies independently to each bank. Logical model bits below include the embedding and trainable stream readers. The final entry in each width list is the output head.

| Depth | Train accuracy | Validation accuracy | Train CE | Validation CE | Bank widths | Logical bits | Training wall time | CPU time |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 1 | 91.43% | 90.78% | 0.82749 | 0.84207 | [104] | 462,496 | 52.2 s | 43.0 s |
| 2 | 90.68% | 89.58% | 0.83357 | 0.85339 | [44, 106] | 513,448 | 80.9 s | 71.3 s |
| 4 | 92.94% | 91.62% | 0.79213 | 0.81319 | [21, 28, 38, 114] | 570,744 | 126.2 s | 117.5 s |

Training wall time excludes evaluation. CPU time includes evaluation and the per-epoch packed execution check. The three runs executed concurrently.

| Depth | Commits | Retirements | Refinements | Prospective bank bit flips | Embedding bit flips | Reader bit flips |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117 | 13 | 117 | 134,291 | 454,400 | 5,978 |
| 2 | 162 | 12 | 115 | 286,617 | 554,585 | 10,724 |
| 4 | 213 | 12 | 125 | 634,708 | 629,516 | 18,109 |

All retirements occurred in the heads. The three depth-4 residual banks made 21, 28, and 38 commits, with 2, 3, and 8 same-width refinements. The runs recorded actions and reader-credit diagnostics. Inertia and readiness distributions were unavailable.

Depth 1 led validation through epoch 3 and depth 4 led in epochs 4 and 5. Depth 2 trailed depth 1 in both training and validation accuracy at epoch 5, so its deficit in this run was already present on the training split. Depth 4's best fit came with three additional banks and more total parameters. The depth comparison therefore measures the deployed configurations together with their learned capacity. It leaves depth effects at matched capacity, seed variance, and the contribution of each residual branch open.

## 100-epoch MNIST follow-up

The same three architectures were trained from empty for 100 epochs each, sequentially, with a **1,000,000-bit budget per bank**. The seed, split, batch size, and learning rules were carried over from the corrected five-epoch comparison.

![Train and validation accuracy and count cross-entropy over 100 epochs for depths 1, 2, and 4](figures/step12f-mnist-100-performance.png)

| Depth | Final train accuracy | Final validation accuracy | Final train CE | Final validation CE | Peak validation accuracy (epoch) | Final bank widths | Logical bits | Training wall time |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 1 | 97.14% | 94.68% | 0.30892 | 0.36758 | 95.20% (97) | [390] | 619,224 | 14.5 min |
| 2 | 97.85% | 95.56% | 0.25088 | 0.31426 | 95.96% (98) | [61, 437] | 712,516 | 24.5 min |
| 4 | 97.88% | 95.84% | 0.23738 | 0.29788 | 96.28% (48) | [11, 21, 54, 468] | 763,696 | 42.4 min |

Training wall time excludes evaluation. At epoch 100, depth 4 led depth 2 by 0.28 percentage points on validation and had lower CE on both splits despite nearly identical train accuracy. Its validation accuracy peaked at epoch 48 and ended 0.44 points below that peak. Depths 1 and 2 reached their peaks in the final four epochs.

### Bank growth and parameter activity

![Per-bank published width, commit rate, retirement rate, and prospective bit-flip rate for each depth](figures/step12f-mnist-100-bank-activity.png)

Published width is measured at each epoch end. Action and bit-flip rates average the preceding five epochs, plotted at the end of each window. Bank bit flips count changes in prospective LUT entries, including repeated flips, so their rate measures ongoing search activity.

| Depth | Widths at epoch 5 | Epoch 25 | Epoch 50 | Epoch 75 | Epoch 100 | Commits by bank | Retirements by bank |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [107] | [202] | [279] | [342] | [390] | [400] | [10] |
| 2 | [48, 100] | [68, 210] | [66, 299] | [64, 377] | [61, 437] | [84, 447] | [23, 10] |
| 4 | [24, 25, 41, 101] | [22, 29, 50, 208] | [15, 25, 52, 326] | [13, 24, 52, 402] | [11, 21, 54, 468] | [43, 36, 65, 479] | [32, 15, 11, 11] |

The output head is last in every list. Commit and retirement counts cover all 100 epochs.

- **Depth 1.** All 10 retirements occurred in the first five epochs. Head growth continued as commits tapered from 95 in epochs 6–25 to 48 in epochs 76–100. Prospective flips stayed near 19,000–20,000 per epoch across the last three 25-epoch windows. Embedding flips fell from about 31,600 per epoch in epochs 6–25 to 13,800 in the final window.
- **Depth 2.** The residual bank reached 68 published modules at epoch 25 and ended at 61. After epoch 25 it committed nine modules and retired 16, while the head added 227 modules with zero retirements. In the final 25 epochs the residual pool still averaged about 25,600 prospective flips per epoch, versus 15,000 in the head.
- **Depth 4.** The first two residual banks shrank from 22 and 29 modules at epoch 25 to 11 and 21 at epoch 100. The third stayed between 50 and 54 at those checkpoints. After epoch 25, the residual banks made 25 commits and 40 retirements, while the head added 260 modules with zero retirements. Each residual pool still averaged about 27,500–36,100 prospective flips per epoch in the final window, compared with roughly 13,300 in the head.

Late growth was concentrated in the output head. The deeper residual banks continued to change prospective parameters rapidly even as their published widths leveled off or shrank. That distinction matters for interpreting the telemetry. A flat published width can coexist with sustained search in the pool. These are single-seed trajectories, and the saved telemetry gives action counts rather than distributions of raw inertia or readiness.

## 100-epoch additive comparison at 100k bits per bank

The 100k runs kept additive inertia and readiness, the seed-42 data order, and the same architectures and 100-epoch schedule. They lowered the module readiness threshold from **1.0 to 0.5** alongside the budget change. The comparison therefore measures the two settings together.

### Accuracy and loss

| Depth | Budget per bank | Train accuracy | Validation accuracy | Train CE | Validation CE | Peak validation accuracy (epoch) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100k | 95.91% | 94.10% | 0.59091 | 0.62583 | 94.72% (89) |
| 1 | 1M | 97.14% | 94.68% | 0.30892 | 0.36758 | 95.20% (97) |
| 2 | 100k | 97.90% | 95.68% | 0.51024 | 0.55844 | 95.90% (93) |
| 2 | 1M | 97.85% | 95.56% | 0.25088 | 0.31426 | 95.96% (98) |
| 4 | 100k | 98.02% | 96.06% | 0.50998 | 0.55633 | 96.06% (100) |
| 4 | 1M | 97.88% | 95.84% | 0.23738 | 0.29788 | 96.28% (48) |

At epoch 100, the 100k setting changed validation accuracy by **−0.58, +0.12, and +0.22 percentage points** at depths 1, 2, and 4 respectively. The 1M runs reached higher peak validation accuracy at all three depths. The 100k runs also finished with higher count CE on both splits at every depth. For example, depth 4 classified slightly more validation examples correctly at epoch 100, but its validation CE rose from 0.29788 to 0.55633. Accuracy tracks which class wins. Count CE also reflects the probability assigned to the correct class.

### Published size by bank

| Depth | Budget per bank | Final bank widths, head last | Residual bank bits, in order | Head bits | Embedding and reader bits | Total logical bits |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | 100k | [171] | — | 93,708 | 405,504 | 499,212 |
| 1 | 1M | [390] | — | 213,720 | 405,504 | 619,224 |
| 2 | 100k | [40, 177] | 41,600 | 96,996 | 409,600 | 548,196 |
| 2 | 1M | [61, 437] | 63,440 | 239,476 | 409,600 | 712,516 |
| 4 | 100k | [5, 13, 30, 185] | 5,200 · 13,520 · 31,200 | 101,380 | 417,792 | 569,092 |
| 4 | 1M | [11, 21, 54, 468] | 11,440 · 21,840 · 56,160 | 256,464 | 417,792 | 763,696 |

The 100k setting reduced total model size by **19.4%, 23.1%, and 25.5%** at depths 1, 2, and 4. Most of the savings came from the output head, which shrank by 56.2–60.5%. Every residual bank also ended smaller. The embedding and readers used the same number of bits within each depth. The budget controls readiness pressure, so the depth-4 head could finish at 101,380 bits with a 100,000-bit budget.

### Readiness decay at 100k bits per bank

This follow-up retained the 100k budget, additive accumulators, readiness threshold of 0.5, and seed-42 batch order. It changed only the module readiness retention factor from 0.99 to 1.0. Bit inertia already used a factor of 1.0.

| Depth | Readiness factor | Final train accuracy | Final validation accuracy | Final train CE | Final validation CE | Peak validation accuracy (epoch) | Bank bits, head last | Total logical bits |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| 1 | 0.99 | 95.91% | 94.10% | 0.59091 | 0.62583 | 94.72% (89) | 93,708 | 499,212 |
| 1 | 1.00 | 96.13% | 94.14% | 0.57613 | 0.61920 | 94.74% (82) | 91,516 | 497,020 |
| 2 | 0.99 | 97.90% | 95.68% | 0.51024 | 0.55844 | 95.90% (93) | 41,600 · 96,996 | 548,196 |
| 2 | 1.00 | 97.49% | 95.74% | 0.53813 | 0.57949 | 95.86% (99) | 39,520 · 97,544 | 546,664 |
| 4 | 0.99 | 98.02% | 96.06% | 0.50998 | 0.55633 | 96.06% (100) | 5,200 · 13,520 · 31,200 · 101,380 | 569,092 |
| 4 | 1.00 | 97.62% | 95.48% | 0.52394 | 0.57013 | 95.88% (70) | 10,400 · 10,400 · 35,360 · 95,900 | 569,852 |

Depths 1 and 2 gained 0.04 and 0.06 percentage points of validation accuracy at epoch 100. Validation CE improved by 0.00663 at depth 1 and worsened by 0.02105 at depth 2. Depth 4 was 0.94 points ahead of its baseline at epoch 68, but finished 0.58 points behind with higher train and validation CE. Its no-decay peak was 95.88% at epoch 70, while the baseline reached 96.06% at epoch 100.

Total size changed by less than 0.5% at each depth. At depth 4, removing decay reduced the head by 5,480 bits and increased the combined residual banks by 6,240 bits. On this seed, removing readiness decay offered no consistent advantage across depths.

## Residual bank inference probe

The [inference probe](../../experiments/README.md#ud-lcl-inference-probe) evaluated
the saved depth-4, 100k-bit-per-bank model with 0.99 readiness retention at epoch
100. It used all 5,000 validation images. Each bypass removed one residual
bank's votes and count mass, then reran the downstream readers and classifier.
The intact model reached 96.06% validation accuracy and 0.55633 count CE.

| Bypassed residual bank | Mean share of post-bank one-votes | Predictions changed | Bypass accuracy | Bypass count CE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.65% | 2.82% | 95.76% | 0.56444 |
| 2 | 1.67% | 4.16% | 93.90% | 0.61748 |
| 3 | 3.74% | 8.06% | 90.24% | 0.77997 |

The third bank had the largest effect on this checkpoint. Bypassing it changed
an average of 25.04 classifier reader bits per example. Its bypass produced
the largest net losses of correct predictions for digits 7 (85), 4 (51),
and 5 (49). These single-bank interventions can affect the same example and
share downstream pathways, so their effects cannot be added as independent
contributions.

## MNIST training-step runtime profile

This baseline profile preceded the [array-backed runtime optimization](udlcl-runtime-optimization.md).

The [training-step profiler](../../experiments/README.md#ud-lcl-training-step-profile)
timed 12 full 512-example minibatches after 120 normal training steps.
This run used depth 4, the default 500,000-bit bank budget, and one BLAS
thread. Published widths grew from [12, 5, 12, 59] to [12, 7, 15, 60], with
the head last. Mean wall time was 142.87 ms per step, with a median of
144.64 ms and a 95th percentile of 175.81 ms.

| Phase | Mean CPU time per step | Share of step CPU time |
| --- | ---: | ---: |
| Published forward pass | 8.92 ms | 6.3% |
| Published backward pass | 12.02 ms | 8.4% |
| Embedding and reader updates | 19.78 ms | 13.9% |
| Constructive bank updates | 101.90 ms | 71.4% |

A separate instrumented replay of four steps attributed much of the
constructive cost to rebuilding banks after prospective LUT changes.
Packing and unpacking bit words and validating module records ranked high,
alongside reducing evidence moments. The function profile ranks hot paths.
The phase table uses timings collected without the call profiler.

## Prospective population at depth 2

Three five-epoch runs from empty compared 64, 256, and 1,024 prospective
modules per bank. The hidden width stayed at 256. All runs used seed 42, batch size
512, a 500,000-bit budget per bank, a retirement sample of 64, and one BLAS
thread.

| Prospects per bank | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Published widths, head last | Training wall time |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 64 | 90.68% | 89.58% | 0.83357 | 0.85339 | [44, 106] | 33.5 s |
| 256 | 94.10% | 93.28% | 0.49169 | 0.51170 | [102, 257] | 85.3 s |
| 1,024 | 94.59% | 93.40% | 0.30266 | 0.33291 | [120, 753] | 257.2 s |

Increasing the pool from 64 to 256 improved validation accuracy by 3.70
percentage points. Increasing it from 256 to 1,024 added 0.12 points
on the same seed.

## Linear structural complexity regularization

UD-LCL can price a published module at `--module-penalty PRICE`, with the
same price at every bank. For each example the task gain is reduced by the
price on admission, increased by it on retirement, and kept unchanged
for a same-width refinement. Those adjusted gains enter RMS normalization
before updating readiness. Admission and retirement both use the inclusive
readiness threshold in this mode. Bit fitting continues to use task credit.

Epoch evaluation reports ordinary count CE and the regularized objective
separately. The latter adds the price times the total published width to
both train and validation count CE. The default price is zero. The legacy
occupancy offsets were removed from the learner and are documented below
with the historical benchmarks.

## ZoomNorm placement

ZoomNorm shifts each example's minimum one-vote count to 1 and sets the
attainable mass to the count range plus 2. CountQuant uses that per-example
mass to address its LUTs and set its backward probe radius.

The `pre-residual` placement feeds normalized counts to the residual readers
and adds each bank's votes to the incoming stream. The `pre-all` placement
also normalizes the classifier reader input. With `post`, the embedding
projection and each residual addition are followed by ZoomNorm. The result
feeds both the next reader and the next residual addition.

For pre-norm, the ZoomNorm backward map applies only to the reader branch.
For post-norm, it applies after combining reader and skip-path utility.
Each instance uses its forward extrema, splits their credit across ties,
and returns zero task utility for the incoming mass.

All three placements trained from empty for five MNIST epochs with depth 2,
128 prospective candidates per bank, seed 42, and zero module penalty.
The earlier no-ZoomNorm run used the same settings. Widths and cumulative
events are listed in residual-bank and output-bank order.

| Placement | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Final widths | Commits | Retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 93.41% | 92.42% | 0.6283 | 0.6537 | 77 / 169 | 77 / 188 | 0 / 19 |
| Pre-norm, residual only | 94.25% | 93.16% | 0.6290 | 0.6523 | 79 / 161 | 79 / 182 | 0 / 21 |
| Pre-norm, residual and output | 94.50% | 93.56% | 0.5879 | 0.6102 | 48 / 160 | 48 / 170 | 0 / 10 |
| Post-norm | 93.93% | 92.84% | 0.6515 | 0.6732 | 44 / 148 | 46 / 162 | 2 / 14 |

Pre-norm at both readers had the highest accuracy and lowest count CE,
with 208 published modules compared with 246 in the baseline. Post-norm
had the fewest published modules at 192, alongside a smaller accuracy
gain and higher count CE than the baseline. Each setting used one run.

Canonical UD-LCL uses pre-norm before both residual and classifier readers.
The skip carries the raw counts and adds each bank's emitted vote vector.
ZoomNorm removes the incoming mass from the backward dependency, so
residual admission and retirement task credit use the vote displacement
alone. The output bank still evaluates exact count CE changes.

Train the canonical model with `python -m experiments.train_unified_lcl
--depth 2 --population 128 --epochs 5 --module-penalty 0 --destination "$destination"`.
The earlier placements and their v1 checkpoint formats are historical.

## Exhaustive retirement credit

Each published module receives a retirement readiness update on every
minibatch. Retirement proposes replacing the module with a null candidate,
so it adds the module price to the task gain before RMS normalization.
Refinement still takes precedence when both transitions target the same
reference. A retired module's votes enter the joint delta only after its
retirement is selected.

The residual path negates the per-example gains already computed during
backward credit. The terminal path reuses Boolean receiver activations and
the cached per-module vote totals for both receiver states. Hard targets
gather the correct-class vote directly. Soft targets use two matrix
contractions of the class log-ratio terms. Neither path builds an
example-by-module-by-class tensor.

Tests compare hard gains exactly and soft gains within floating-point
rounding against explicit vote deltas. They cover empty banks, classes
without votes, silent modules, cache refresh on publication, and retirement
and recycling across two consecutive updates of an 80-module bank.

## Shared terminal credit

The terminal learner now builds one batch-local context from the frozen
published bank, activations, scores, and targets. For hard targets, the
context holds the smoothed total and correct-class counts. Admission,
refinement, and retirement use the same stable count-ratio expression.
Refinements gather their reference counts from the published context.
Prospective receiver development reuses the resulting candidate counts,
and published receiver credit retains the direct FP32 `log1p` formulation.
Only selected transitions produce aggregate class-vote deltas.

Outgoing hard-target moment accumulation evaluates four utilities per
example and prospect, for the current vote in a target or rival class.
It selects those utilities in blocks of up to four classes, then reduces
the two addresses independently with the original FP32 rounding, scales,
class order, and minibatch order. Soft-target development keeps the exact
dense calculation and uses the optimized contraction for retirement.

### Correctness

The hard-target verification fixtures matched structural gains,
published and prospective receiver wishes, and signed, squared, and
exponent arrays exactly. Repository tests also compare outgoing bit
moments against independently computed dense interventions for 3, 11, and
33 classes. They include mixed linked and unlinked prospects, unchanged
references, and empty published banks.

Deterministic MNIST replays matched at every minibatch for 216 updates at
depth 2 and 108 at depth 4. The comparison covered traces, bit and module
accumulators, reference IDs, structural events, learned parameters, RNG
states, and final validation scores. Packed and affine scores matched. A
120-update synthetic soft-target replay also matched its original learner
state and events, including 56 admissions, 28 retirements, and 46 refinements.
All 42 repository tests passed.

## Reproduction and artifacts

These commands describe the historical runs before ZoomNorm. Use the corresponding historical implementation to reproduce them. The loop runs the three depths sequentially, so wall times can differ from the concurrent run.

```sh
destination=$(mktemp -d artifacts/unified-lcl-step12f-XXXXXXXX)
for depth in 1 2 4; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
    --depth "$depth" --epochs 5 --budget 500000 --destination "$destination"
done
```

The corrected implementation passed 227 repository tests before the rerun. The trainer also compared packed and affine inference logits on 64 validation examples at every saved epoch.

The [output inventory](../../experiments/results/step12f/README.md) lists the local metrics and checkpoints by configuration.

For the sequential long runs, use a fresh destination and change the flags to
`--epochs 100 --budget 1000000`. For the 100k comparison,
use a separate fresh destination and pass `--epochs 100 --budget 100000 --module-threshold 0.5`.
For the no-decay follow-up, add `--module-decay-factor 1.0` to the 100k command.
