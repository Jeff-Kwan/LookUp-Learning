# Step 6 — Dense programmable mixing

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## Question and controls

A sparse three-layer LUT-3 path can reach at most 27 input pixels per output
vote. The union of 128 such votes within a class can reach much farther.
Step 6 tests whether global reach helps when it is available inside a
computational unit. It also tests where that information is lost when a
fixed Boolean encoding carries a count to another learned layer.

The study uses the canonical 55,000-image training partition and 5,000-image
validation partition from Step 5.5. Images have 784 row-major bits at
pixel threshold 128. Split seed 42 and order seed 4201 are fixed. Each run
uses a nominal batch size of 512, a tail of 216, 108 unconditional updates,
and one epoch. Evaluations are at updates 0, 27, 54, 81 and 108. All
trainable parameters see each frozen minibatch; integer pressure persists
with threshold 32. Direct multiclass margin uses `ceil(K/4)`. Ties go to
the lowest class index. The majority baseline is 11.24% validation accuracy.
The official test was reserved. [Step 5.5 data and protocol](step05-5-consolidation-mnist.md)

The Step 5.5 source, tests, and artifacts are recoverable at Git tag
`step05-5-research` (`6966d31`). The recorded run with 512×512 hidden LUT-3s
and seed 42 reached 18.98% validation. It is also a regression condition
in this study.

## Implementation and verification

A LUT can take one through six Boolean inputs, indexed in the established
least-significant-slot order. A cell with arity `k` has `2**k` executable
bits and the same number of integer pressure entries. Backward evaluation
holds the other distinct sources fixed and flips every occurrence of
the selected input together. The Boolean direction is recovered by
comparing the frozen and flipped results. Popcount evidence uses the
visited input pattern masks and the same wants-one minus wants-zero rule.
The optimizer installs every executable change simultaneously.

A dense block partitions a seeded permutation of the previous embedding
for each unit. All coordinates in the embedding appear exactly once per
unit. The final group may be smaller and uses its own table size. Trainable
contributions feed a packed integer sum. Fixed threshold nodes share
that sum in forward and backward propagation. A vote is pivotal exactly
when the other votes total one less than the cutoff. Credit is masked
by that event and merged through consensus after every consumer has
contributed. This is exact for a local single-vote intervention. An
upstream source may affect multiple votes in a block, so packed consensus
at reconvergence remains an approximation.

The engine stays in Python. Count planes, sensitivity, evidence, and
threshold comparisons all use packed arbitrary-precision integers.
The stored model contains the input encoding, table bits, routes, and
fixed cutoffs. Version two adds variable LUTs and threshold nodes, and
version one remains loadable. Optimizer state stays separate.

All 78 active tests passed on CPython 3.12 and 3.14. The correctness
references cover independent scalar LUT execution,
repeated slots, input-pattern evidence, H=1 equivalence, multi-bit count
decoding, every local threshold boundary, and exact pivotal wishes in
a mixed DAG with masking and reconvergence. The Step 5 trajectory fixture
still matches every saved table and pressure. Small mixed models round-trip
through JSON. A regression check confirms that collecting diagnostics
leaves the learned model and per-batch optimizer trace unchanged.
The full seed-42 sparse LUT-3 run also reproduced all five archived
validation checkpoints, both final evaluations, and every shared batch
diagnostic from Step 5.5. The reloaded eight-cut composed executable
reproduced its validation metrics. An independent audit of the budget LUT-5 run
checked the disjoint split, scalar forward execution on the first four
minibatches, sampled direct and hidden credit and evidence, and every
table and pressure update in those four batches.

LUTNet provides a precedent for small programmable Boolean contributions
before aggregation in FPGA inference. Step 6 uses packed CPU execution,
native integer training, and fixed threshold propagation. [Wang et al., LUTNet, 2019](https://arxiv.org/abs/1904.00938)

## Architecture and comparison design

| Family | Structure | What the comparison holds fixed |
| --- | --- | --- |
| Sparse arity, equal hidden cell count | Two 512-cell layers at arity 3, 4, 5 or 6. | Hidden widths, LUT-3 head, 128 votes per class and margin 32. |
| Sparse arity, equal parameter count | Per-layer widths 512, 256, 128 and 64 at arities 3, 4, 5 and 6. | 18,432 total executable bits and the same head size and arity. |
| Direct dense | Each class aggregates one complete partition of the 784 inputs into unary, pairwise or ternary groups. | Input coverage, example exposure and optimizer. Unary and pairwise match at 15,680 executable bits. |
| Single dense hidden block | Sixteen LUT-3 grouping units, one, four or eight threshold bits each, and a LUT-3 classification head. | 43,680 executable bits, paired initial contributions, 128 votes per class and margin 32. |
| Fixed placement control | Four central thresholds versus four full-range thresholds. | Identical first-block tables, head routes and tables, parameter count and Boolean embedding size for the same seed. |
| Matched sparse control | Two 2,090-cell LUT-3 hidden layers and the same head. | 43,680 executable bits, 128 votes per class and margin 32. |
| Composed blocks | Sixteen input-facing units and eight units in a second dense block, followed by the same head. | Full per-unit coverage, fixed encoding, head size, and optimizer. |

Dense hidden units use 261 triples and one unary contribution each.
The one-block models have 4,192 mixing LUTs and 1,280 head LUTs. Threshold
counts of one, four and eight produce 16, 64 and 128 hidden Boolean
coordinates. With 262 votes the midpoint cutoff is 131. Four central
cutoffs are 123, 128, 133 and 139. Four full-range cutoffs are 52, 105,
157 and 210. Eight central cutoffs are 123, 125, 127, 129, 132, 134, 136
and 139. The middle interval is determined from the nominal vote-count
range and square root of group size. It is fixed before training and uses
no calibration samples. Varying the number of encoded bits changes the
head's input dimension and routing while leaving the paired first-block
contributions intact.

Direct unary and pairwise use 7,840 and 3,920 atomic LUTs with 784 and
392 votes per class. Direct ternary uses 2,620 LUTs, including 10 unary
tail groups, for 20,900 bits and 262 votes per class. The corresponding
margins are 196, 98 and 66. The scores therefore have different resolutions
even in the equal-bit unary and pairwise comparison. Sparse hidden arity
varies with the head arity fixed at three. Models of different dimensions
draw different routes and initial programs. Across model seeds, the
training data and order stay fixed.

The result artifacts include exact arity counts, active LUTs and threshold
nodes, embedding widths, counts of fixed aggregates and threshold outputs,
and structural receptive fields for votes and each class union. The routing
size estimate uses a fixed-width absolute index per connection. It counts
each threshold's stored references, including repeated references to a
shared aggregate, and excludes Python object overhead. The grouped
partitions are independent across units; the archived overlap statistic
is the fraction of within-group input pairs shared with another unit.

## Diagnostic protocol

The basic run records layer coverage and pattern visitation per training
batch. A consecutive reversal flips a bit also flipped in the immediately
preceding batch. A repeat flip follows any earlier flip. Flips and pressure
summaries use the exact executable parameter count, including the
smaller final groups.

At initialization, halfway, and completion, the same first four training
batches are replayed against a frozen model. Evidence sign agreement
uses pairs of batches where both entries have nonzero evidence. Missing
evidence is reported over all entry–batch positions. Threshold occupancy,
empirical signal entropy, count variance, and distinct embeddings are
measured on the first of those batches. Pivotal coverage denotes
contribution–example positions where any threshold can change. Pivotal
credit additionally requires an informative downstream request. The
final snapshot toggles eight fixed, equally spaced pixel coordinates
independently for that diagnostic batch and records changes to scores
and decoded predictions.

For update 1 and every ninth update, including the short tail, the loss
is measured on the same training rows before and after the simultaneous
commit. This measures update interference on the rows that supplied
evidence. It is separate from held-out evaluation. Diagnostics and
evaluation times are measured separately from core update stages, with
lightweight per-batch counters included in training time.

## Learning results

Each row reports the final executable at update 108. The learning curves
below use the same validation partition at all five checkpoints.
Training CPU excludes evaluation and the additional read-only probes.

| Seed-42 architecture | LUTs | Parameter bits | Votes/class | Init validation | Final train | Final validation | Training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse LUT-3 · 512 | 2,304 | 18,432 | 128 | 9.00% | 19.01% | 18.98% | 15.34 s |
| Sparse LUT-4 · 256 | 1,792 | 18,432 | 128 | 10.22% | 29.60% | 29.74% | 15.02 s |
| Sparse LUT-5 · 128 | 1,536 | 18,432 | 128 | 10.36% | 85.48% | 84.98% | 13.98 s |
| Sparse LUT-6 · 64 | 1,408 | 18,432 | 128 | 10.08% | 77.66% | 77.28% | 13.55 s |
| Sparse LUT-4 · 512 | 2,304 | 26,624 | 128 | 10.38% | 34.31% | 33.66% | 21.07 s |
| Sparse LUT-5 · 512 | 2,304 | 43,008 | 128 | 11.16% | 90.03% | 89.68% | 30.56 s |
| Sparse LUT-6 · 512 | 2,304 | 75,776 | 128 | 9.20% | 89.99% | 89.24% | 44.46 s |
| Direct unary | 7,840 | 15,680 | 784 | 7.12% | 34.15% | 34.40% | 20.98 s |
| Direct pairwise | 3,920 | 15,680 | 392 | 7.68% | 29.95% | 29.98% | 18.99 s |
| Direct ternary | 2,620 | 20,900 | 262 | 7.10% | 68.07% | 67.62% | 17.43 s |
| Dense hidden · one cutoff | 5,472 | 43,680 | 128 | 8.42% | 19.99% | 19.72% | 27.13 s |
| Dense hidden · four central | 5,472 | 43,680 | 128 | 8.72% | 10.01% | 10.10% | 23.43 s |
| Dense hidden · eight central | 5,472 | 43,680 | 128 | 7.80% | 10.61% | 10.82% | 23.01 s |
| Dense hidden · four full-range | 5,472 | 43,680 | 128 | 9.94% | 9.88% | 9.90% | 20.54 s |
| Sparse LUT-3 · 2,090 | 5,460 | 43,680 | 128 | 14.12% | 34.83% | 34.58% | 32.40 s |
| Two dense blocks · one per unit | 5,520 | 44,016 | 128 | 9.12% | 10.21% | 10.34% | 28.99 s |
| Two dense blocks · eight central | 5,816 | 46,400 | 128 | 9.22% | 9.87% | 9.88% | 25.59 s |

| Validation curve | Init | Update 27 | Update 54 | Update 81 | Update 108 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse LUT-3 · 512 | 9.00% | 14.86% | 11.78% | 12.82% | 18.98% |
| Sparse LUT-4 · 256 | 10.22% | 15.48% | 13.66% | 17.10% | 29.74% |
| Sparse LUT-5 · 128 | 10.36% | 70.38% | 81.74% | 83.78% | 84.98% |
| Sparse LUT-6 · 64 | 10.08% | 57.04% | 69.56% | 74.52% | 77.28% |
| Sparse LUT-4 · 512 | 10.38% | 22.12% | 13.08% | 26.72% | 33.66% |
| Sparse LUT-5 · 512 | 11.16% | 61.98% | 86.02% | 88.58% | 89.68% |
| Sparse LUT-6 · 512 | 9.20% | 79.86% | 86.62% | 88.30% | 89.24% |
| Direct unary | 7.12% | 51.34% | 50.98% | 54.96% | 34.40% |
| Direct pairwise | 7.68% | 58.14% | 62.66% | 54.64% | 29.98% |
| Direct ternary | 7.10% | 46.18% | 59.54% | 46.22% | 67.62% |
| Dense hidden · one cutoff | 8.42% | 35.16% | 35.58% | 24.86% | 19.72% |
| Dense hidden · four central | 8.72% | 9.90% | 10.14% | 10.14% | 10.10% |
| Dense hidden · eight central | 7.80% | 10.50% | 10.90% | 10.82% | 10.82% |
| Dense hidden · four full-range | 9.94% | 9.90% | 10.66% | 9.90% | 9.90% |
| Sparse LUT-3 · 2,090 | 14.12% | 24.98% | 23.44% | 28.32% | 34.58% |
| Two dense blocks · one per unit | 9.12% | 9.28% | 10.94% | 11.00% | 10.34% |
| Two dense blocks · eight central | 9.22% | 9.84% | 9.88% | 9.88% | 9.88% |

Arity-5 and arity-6 sparse networks achieved large improvements in
the seed-42 runs with either budget control. At exactly 18,432 bits,
arity 5 moved from 10.36% to 84.98%, and arity 6 moved from 10.08%
to 77.28%. Arity 5 stayed ahead at equal width as well, reaching 89.68%
in that single run. The arity-5 budget model reaches a mean of 72.69 and
a maximum of 75 pixels per vote, up from 26.67 and 27 for LUT-3. Its first
layer can reach only 640 of 784 pixels because it has 128 cells with five
slots each. Every class in the sparse LUT-3 control had a structural
union of 771–778 pixels, larger than any class union in the budget
LUT-5 model. The seed-42 result rules out an explanation based solely
on total class-level pixel coverage.

With direct mixing, all three arities let every class access all 784
pixels. At seed 42 ternary contributions reached 67.62%. Unary and
pairwise reached 34.40% and 29.98%. Ternary grouping adds parameters
and changes score resolution. The unary-versus-pairwise comparison holds
bits and pixel coverage fixed while changing the contribution partition,
vote count and margin. A direct model also removes hidden-layer credit
assignment from the problem.

Global hidden coverage was insufficient in these runs. The best
seed-42 one-block endpoint was 19.72% with one cutoff, against 34.58%
for the 43,680-bit sparse LUT-3 control with the same K. The four- and
eight-cut central encodings initially represented all 512 examples in
the sampled training batch distinctly. Rich initial encodings did not
survive training. The full-range four-cut control started near
saturation, providing only four distinct embeddings in that batch.

| Final validation on paired model seeds | Seed 42 | Seed 43 | Seed 44 | Mean | Mean training CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse LUT-3 · 512 · 18,432 bits | 18.98% | 16.22% | 16.52% | 17.24% | 15.31 s |
| Sparse LUT-5 · 128 · 18,432 bits | 84.98% | 85.22% | 85.16% | 85.12% | 13.84 s |
| Direct unary | 34.40% | 50.06% | 41.64% | 42.03% | 21.06 s |
| Direct pairwise | 29.98% | 51.44% | 58.74% | 46.72% | 19.21 s |
| Direct ternary | 67.62% | 61.96% | 57.04% | 62.21% | 17.58 s |
| Dense hidden · one cutoff | 19.72% | 32.40% | 15.30% | 22.47% | 24.48 s |

The confirmatory runs varied only the circuit seed. The exact-budget
arity-5 result held in all three paired starts and used less training
CPU in each. Direct ternary led unary in all three seeds and pairwise
in two. Pairwise beat unary in two seeds and beat ternary in seed 44.
The one-cut hidden model's endpoint varied from 15.30% to 32.40%,
compared with 34.58% for the single-run matched sparse control.

## Update stability and representation

| Seed-42 condition | Bits flipped per update | Consecutive reversals / flips | Bits flipped repeatedly | Nonzero evidence entries | Final frozen sign agreement | Final missing evidence | Sampled loss decreases / increases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse LUT-3 · 512 | 5.90% | 9.15% | 84.37% | 42.89% | 87.01% | 55.55% | 7 / 6 |
| Sparse LUT-5 · 128 | 0.60% | 2.18% | 14.87% | 61.32% | 63.08% | 40.37% | 12 / 1 |
| Sparse LUT-6 · 64 | 0.52% | 2.41% | 11.57% | 55.66% | 59.00% | 45.88% | 13 / 0 |
| Direct unary | 22.62% | 43.20% | 59.84% | 76.09% | 97.29% | 24.69% | 7 / 6 |
| Direct ternary | 4.72% | 34.01% | 19.40% | 39.08% | 82.41% | 60.93% | 5 / 8 |
| Dense hidden · one cutoff | 1.03% | 20.66% | 11.06% | 19.27% | 94.02% | 90.21% | 9 / 3 |
| Dense hidden · four central | 0.40% | 28.92% | 8.87% | 8.64% | 100.00% | 96.97% | 6 / 2 |
| Dense hidden · eight central | 0.12% | 21.63% | 3.04% | 5.84% | 99.77% | 96.07% | 2 / 1 |
| Dense hidden · four full-range | 0.02% | 11.17% | 0.37% | 3.74% | 95.83% | 96.29% | 3 / 2 |
| Two dense blocks · one per unit | 0.16% | 8.26% | 4.02% | 17.08% | 86.26% | 88.09% | 9 / 3 |
| Two dense blocks · eight central | 0.18% | 27.55% | 5.11% | 8.81% | 100.00% | 96.05% | 3 / 2 |

In the sparse budget comparison the arity-5 model flipped about one
tenth the fraction of entries of the arity-3 model. Its mean absolute
entry evidence was 2.52 versus 9.04, and its mean pressure was 4.33 versus
4.70. It received nonzero evidence at more entries and made fewer large
batch-to-batch reversals. Final frozen sign agreement was lower, 63.08%
versus 87.01%. Samples of exact loss change support the stability
result while showing that frozen sign agreement and successful learning
can diverge. At fixed nominal H=32, smaller per-entry evidence also
changes how long a bit needs to accumulate pressure. The experiment
leaves the relative roles of local expressivity and effective
flip timing unresolved.

Arity 5 visited about 27.5% of first-layer table patterns per update
versus 52.3% for arity 3. Its head visited 99.8% versus 57.4%. On the final
training probe, all 128 second-layer arity-5 signals were distinct and
nonconstant, with mean binary entropy 0.938 bits. The arity-3 second
layer had 113 of 512 constant signals, 115 duplicate signals beyond
the first occurrence of each pattern, and mean entropy 0.416 bits.
Arity 5 predicted all ten validation classes, with a 1.18% tie rate
versus four unpredicted digits and 12.14% ties for arity 3. Its mean
correct-minus-rival margin was +22.90 votes versus −12.41.

| One-block seed-42 condition | Distinct embeddings at init → final | Final constant encoded bits | Pivotal positions at init → final | Positions receiving threshold credit at init → final | Final validation ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense hidden · one cutoff | 364 → 14 | 8 / 16 | 4.77% → 0.42% | 0.00% → 0.23% | 82.38% |
| Dense hidden · four central | 512 → 3 | 62 / 64 | 15.48% → 0.00% | 1.59% → 0.00% | 99.74% |
| Dense hidden · eight central | 512 → 8 | 121 / 128 | 32.86% → 0.36% | 10.66% → 0.02% | 98.96% |
| Dense hidden · four full-range | 4 → 4 | 61 / 64 | 0.06% → 0.11% | 0.00% → 0.02% | 99.68% |

In the central four-cut model a high mean count variance survived
(32.18 at initialization and 86.39 at completion), but those varying counts
lay on the same side of the thresholds for almost all rows. The final
64 encoded bits contained 62 constants and only three distinct embeddings
on 512 diagnostic images. Its per-rank mean occupancy was about 50%
despite individual saturation, and its final frozen sign agreement was
100% among nonzero pairs while 97% of entry–batch comparisons had
missing evidence. The wide four-cut model saturated from initialization.
At the end of the eight-cut central run, only 0.02% of contribution–example
positions received credit from any cutoff in the probe. This exposes where
information and credit vanish. It does not establish which update first
caused saturation.

The final eight-pixel intervention probe changed decoded predictions on
5.52% of positions for sparse LUT-3 and 1.61% for budget LUT-5. In the
four-cut central block none of the sampled interventions changed the
decoded digit. These are functional measurements at eight fixed coordinates,
and they are distinct from structural paths or robustness on unseen images.
The archives also contain per-class precision and recall, score means
conditioned on the correct label, margins, confusion, and occupancies for
every evaluated checkpoint.

Composition made the separation between score variation and useful output
clearer. With eight central cutoffs in each of two blocks, the final
first block still produced 499 distinct encodings in the 512-row
training probe. The second block produced only two, with 63 of its 64
bits constant. The second block had only 0.011% of contribution–example
positions receiving pivotal threshold credit. Validation ties reached
99.52% and accuracy was 9.88%. The one-cut composition retained 364
distinct first-block encodings and nine in the second block. It ended
at 10.34% validation accuracy with 96.30% ties. Both finished below the
majority baseline despite a full structural receptive field for every
final vote through the blocks.

## Computational performance

The runs used CPython 3.14.7, a four-logical-CPU AMD EPYC 7B13 host on
Linux x86-64, and a 13.6 GiB memory limit. The packed training and
validation batches occupied about 6.2 MiB by recursive Python object
size. The parent packs once and reuses read-only batches across forked
workers. Each process owns its model and pressure accumulators. The
runner also supports spawn, passing the packed data once to each worker
at initialization.

The budget LUT-5 model processed the same 55,000 training rows and had
the same 18,432 executable bits as sparse LUT-3. It used 13.98 versus
15.34 training CPU seconds in the seed-42 sweep. The main approximate
cost shift was in the number of cells and counters. Arity-5 backward
consensus took 6.37 s, evidence accumulation 1.93 s, and the optimizer
1.80 s. Sparse LUT-3 spent 6.33, 2.21, and 2.44 s in those stages.
The equal-cell LUT-5 and LUT-6 cases used 30.56 and 44.46 training
CPU seconds, so an epoch at equal width was more expensive.

Direct ternary used 17.43 training CPU seconds, or about 3,156
training examples per CPU second. One-block hidden q=1 used 27.13 s,
or about 2,027 examples per CPU second. Its dominant stage was
consensus at 9.71 s. Fixed aggregate forward counting is included
in forward cost. The full timing records separate forward execution,
output scoring and credit, consensus, evidence, optimizer work,
diagnostics, evaluation, and prepared data. They report both worker
CPU and elapsed process-pool wall time.

| Sweep | Workers | Swept wall | Summed training CPU | Summed worker CPU |
| --- | ---: | ---: | ---: | ---: |
| Sparse | 3 | 113.13 s | 153.99 s | 198.34 s |
| Direct | 3 | 35.03 s | 57.40 s | 75.69 s |
| Hidden | 3 | 89.05 s | 126.51 s | 167.98 s |
| Composed | 2 | 39.68 s | 54.58 s | 72.00 s |
| Confirmation | 3 | 145.19 s | 220.60 s | 291.52 s |

Epoch and sweep times include concurrent execution. The study did not
run a matched wall-time speedup comparison against a serial full sweep.
Small serial and process runs reproduce their training results and
diagnostics apart from timing.

## Hypothesis assessment

| Hypothesis | Assessment for the tested cases | Evidence |
| --- | --- | --- |
| H6.1 Local expressivity | Empirically supported | Arity 5 and 6 substantially improved both sparse panels. The arity-5 gain survived an exact executable-bit match over three seeds. Higher arity also changed receptive fields, and the gains were nonmonotonic. |
| H6.2 Global information mixing | Unresolved as an independent benefit | Direct ternary gave a useful globally covered classifier. Full hidden coverage did not beat the sparse equal-bit and same-head control. Coverage, local grouping, and the absence of a hidden credit path all differ in the direct comparison. |
| H6.3 Programmable mixing | Unresolved at a comparable score resolution | The ternary variants have extra bits, different groups and a smaller K and margin. The equal-bit unary and pairwise comparison also changes K, so it does not isolate nonlinear contributions. |
| H6.4 Intermediate information preservation | Contradicted for the tested training conditions | Central q=4 and q=8 improved initial resolution and pivotal opportunity. Both ultimately lost effective representation and credit, and had worse endpoints than q=1. The paired full-range control started nearly saturated. |
| H6.5 Architecture-induced stability | Empirically supported for the higher-arity sparse variants | At matched bits, arity-5 and arity-6 models rewrote fewer entries and reduced sampled same-batch loss more consistently. Frozen sign agreement fell, and in dense models low turnover could coincide with loss of credit. |
| H6.6 Computational usefulness | Empirically supported for the sparse extension and direct ternary pilot | The seed-42 sparse budget arity-5 model improved accuracy at slightly less training CPU. Direct ternary was the fastest direct seed-42 arm. The tested fixed-threshold compositions did not produce a learning benefit for their cost. |

## Limitations and reproduction

The evidence concerns one epoch, one split and example order, a fixed
H=32, binary pixels, and seeded random routes and tables. Varying
dimensions changes the sampled networks. Sparse cell and executable-bit
controls answer different questions. The dense encoding sweep and
composition had one seed per multi-cut setting. Grouped direct
comparisons do not match vote resolution and width simultaneously.
There is no official test number for Step 6. The study omitted arity
8, within-unit overlap, threshold calibration, an XNOR-only control,
and a full q4 composition epoch.
No additional optimizer or objective was introduced. Packed shard
parallelism was unnecessary for these CPU runs.

Run from the `step06-research` checkout with Python 3.11 or newer. NumPy is optional
and accelerates dataset packing.

```sh
python -m pip install '.[mnist]'
python -c 'from lrp.mnist import load_mnist; load_mnist(download=True, include_test=False)'
python -m unittest discover -s tests -v
```

The data loader validates the canonical gzip digests. Default split
seed is 42, shuffle seed is 4201, and model seed is 42. Reproduce the
subset sanity check and the main sweeps with the commands below.

```sh
python -m experiments.step06_mixing --workers 3 \
  --condition sparse-lut6-budget --condition direct-lut1 \
  --condition hidden-q8 --condition composed-q4 \
  --train-limit 1025 --validation-limit 256 \
  --models-dir artifacts/step06-pilot --output artifacts/step06-pilot.json.gz

python -m experiments.step06_mixing --stage sparse --workers 3 \
  --output artifacts/step06-sparse.json.gz
python -m experiments.step06_mixing --stage direct --workers 3 \
  --output artifacts/step06-direct.json.gz
python -m experiments.step06_mixing --stage hidden --workers 3 \
  --output artifacts/step06-hidden.json.gz
python -m experiments.step06_mixing --workers 2 \
  --condition composed-q1 --condition composed-q8 \
  --models-dir artifacts/step06-composed --output artifacts/step06-composed.json.gz
python -m experiments.step06_mixing --workers 3 \
  --condition sparse-lut3-512 --condition sparse-lut5-budget \
  --condition direct-lut1 --condition direct-lut2 --condition direct-lut3 \
  --condition hidden-q1 --seed 43 --seed 44 \
  --models-dir artifacts/step06-confirmation --output artifacts/step06-confirmation.json.gz

python -m experiments.mnist evaluate --split validation \
  --model artifacts/step06-composed/composed-q8-42.json \
  --output artifacts/step06-composed-reload.json
```

Each compressed archive stores configuration, metadata, training and
validation metrics, per-batch diagnostics, and sampled frozen states.
Sparse (archive path `experiments/results/step06-sparse.json.gz`) ·
Direct (archive path `experiments/results/step06-direct.json.gz`) ·
Hidden (archive path `experiments/results/step06-hidden.json.gz`) ·
Composed (archive path `experiments/results/step06-composed.json.gz`) ·
Confirmation (archive path `experiments/results/step06-confirmation.json.gz`)
