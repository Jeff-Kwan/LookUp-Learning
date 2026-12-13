# Step 7 — Programmable communication and information preservation

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Implementation and controls

The comparison holds the learner fixed. All trials use the same 55,000
training images and 5,000 validation images, pixel threshold 128, split
seed 42, shuffle seed 4201, nominal batch size 512 and final batch size
216. Each epoch has 108 unconditional global updates. Validation is
measured at updates 0, 27, 54, 81 and 108. The head uses ten populations
of 128 LUT-3 votes and an integer margin of 32. All primary architecture
trials use H=32. The granularity panel changes only the specified
architecture or integer threshold. The threshold applies to every
trainable entry, including those in the head. The official test set
was reserved. [Step 6 report](step06-dense-programmable-mixing.md)

The new architectures reuse independently trainable, variable-arity LUTs,
packed consensus, popcount evidence and simultaneous updates from one
frozen trace. Independent, grouped and butterfly networks differ in
routing. A grouped stage applies one independently parameterized LUT
per output coordinate with shared local input groups. Permutations and
retained input aliases are references to existing signals. No table
is shared across output coordinates.

The reversible body alternates two directional XOR couplings per
communication stage. In a group, corrections for one register depend
only on the other register. XOR gates and zero padding are fixed nodes.
The inverse recomputes each correction in reverse order and XORs it back.
Changing any correction table leaves this invariant intact. For random
and zero-correction initialization, the paired condition uses the same
routes and head, while the identity-initialized nonreversible control
sets each ordinary table to copy its own coordinate.

The fixed encoding nodes reuse packed count planes and emit either a
threshold result or a binary or Gray bit. For exact count encoders,
the local backward rule compares encoded counts at `s_without_vote`
and `s_without_vote + 1`. Gray toggles exactly one coordinate for a
single vote change. Packed signed masks propagate these local effects
through the existing consensus rule. XOR aggregation uses exact
parity sensitivity. Fixed nodes receive neither trainable bits nor
pressure. Model JSON version three stores the new nodes and immutable
communication schedule metadata. Earlier model versions remain loadable.

Step 6 is recoverable at `step06-research` (`481c04e`). The full
seed-42 LUT-3, narrow LUT-5, wide LUT-5 and budget LUT-6 references
reproduced all shared training diagnostics, all five validation
checkpoints and both final metrics. Independent scalar tests verify
multi-output group routing, fixed operators, exact signed credit
including masks and conflict merging, and count-code behavior.
Reconstruction is tested exhaustively on small domains under arbitrary
tables and table replacements, plus training checkpoints of the
larger models. A saved five-stage reversible butterfly also exactly
inverted all 512 images at each of its ten trained subrounds. All 97
active tests passed on CPython 3.12 and 3.14.

The structural designs borrow mixed-radix reach from butterfly
factorizations, discrete coupling from invertible generative programs,
and small programmable contributions from LUTNet. XOR is an
algebraic control motivated by distributed representations. Those
references supply constructions and analogies. The present tests
measure their behavior under native discrete LRP training. [Dao et al.](https://proceedings.mlr.press/v97/dao19a.html) · [Tran et al.](https://arxiv.org/abs/1905.10347) · [Wang et al.](https://arxiv.org/abs/1904.00938) · [Kanerva](https://doi.org/10.1007/s12559-009-9009-8) · [Kleyko et al.](https://arxiv.org/abs/2111.06077)

## B. Computational granularity

The narrow sparse conditions have 18,432 executable bits. Hidden widths
are 512, 256, 128 and 64 for arities 3, 4, 5 and 6. The 512×512
LUT-5 reference uses 43,008 bits. H values 128, 64, 32 and 16 follow
the uniform-input threshold-to-expected-visitation approximation for
arities 3 through 6. On MNIST this schedule is a controlled heuristic.

| Sparse seed-42 trial | H | First-layer visited patterns | Bits flipped/update | Loss decreases / 13 | Final validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| LUT-3 · 512×512 | 32 | 52.26% | 5.896% | 7 | 18.98% |
| LUT-3 · 512×512 | 128 | 52.26% | 0.094% | 13 | 80.64% |
| LUT-4 · 256×256 | 64 | 38.92% | 0.186% | 13 | 84.00% |
| LUT-5 · 128×128 | 8 | 27.54% | 12.378% | 6 | 12.56% |
| LUT-5 · 128×128 | 32 | 27.54% | 0.600% | 12 | 84.98% |
| LUT-5 · 128×128 | 128 | 27.54% | 0.115% | 12 | 73.56% |
| LUT-6 · 64×64 | 16 | 17.86% | 8.271% | 8 | 17.38% |
| LUT-6 · 64×64 | 32 | 17.86% | 0.516% | 13 | 77.28% |
| LUT-5 · 512×512 | 32 | 28.38% | 0.482% | 12 | 89.68% |

Inertia rescues much of the small-arity gap. Raising H from 32 to 128
moved the seed-42 LUT-3 run from 18.98% to 80.64%. LUT-4 at H=64
reached 84.00%, close to LUT-5 at H=32. LUT-5 at H=8 fell to 12.56%
and at H=128 fell to 73.56%. LUT-6 fell from 77.28% at H=32 to
17.38% at H=16. The uniform-visitation schedule therefore helped at
arities 3 and 4 and failed to transfer to arity 6. Entry visitation,
actual evidence and the effective rate of executable change all differ
with arity. The wide LUT-5 run remains a higher-budget reference.

At H=32, arity-3 flipped 5.90% of bits per batch on average.
At H=128 it flipped 0.094% and achieved much better validation. Arity-5
at H=8 flipped 12.38%, compared with 0.60% at H=32 and 0.115% at
H=128. A high enough threshold can stabilize training. A threshold
that is too high can also delay useful changes. Each change in H
affects the LUT-3 head as well as the hidden layers, so these results
cannot isolate hidden expressivity from effective optimization timing.

## C. Communication

Each principal topology uses the same 800-coordinate embedding. The
784 image bits are followed by 16 fixed zeros. The mixed-radix schedule
is 5, 5, 4, 4, 2. The two-stage prefix uses arities 5 and 5 and
61,440 trainable bits including the head. The complete five-stage model
has 90,240 bits. Within a depth, independently wired, random-grouped
and butterfly conditions pair their initial tables, widths, stage
arities, budget and head. Their feature groupings differ. In
particular, the first butterfly stage exploits the row-major
coordinate order while random regrouping can mix distant pixels
immediately.

The complete ordinary butterfly has exactly one path from every
original pixel to every final body coordinate. The output head combines
those paths and introduces reconvergence. Reversible coupling is
directional. The same schedule, with two subrounds per stage, does
not imply uniform global reach. The experiment records graph reach,
unique sources, path multiplicities, fan-out, sampled overlap of
dependency sets, and active features for each stage. Packed interventions
at eight preselected image coordinates measure how many signals and
predicted digits actually change.

| Seed-42 topology | Two-stage median body receptive field | Two-stage final validation | Five-stage median body receptive field | Five-stage final validation |
| --- | ---: | ---: | ---: | ---: |
| Independent | 24 | 90.60% | 500 | 12.08% |
| Random grouped | 25 | 90.30% | 500 | 13.90% |
| Row-major butterfly | 25 | 32.94% | 784 | 11.60% |

The first two butterfly stages act within 25-coordinate row-major blocks.
Random grouping covers similarly many pixels per coordinate but spreads
those inputs across a broader portion of the image. The short row-major
butterfly had final mean output entropy about 0.49 bits per vote versus
0.91 for the two random arrangements. It also left two digits without a
validation prediction. Its early signal–example credit was more plentiful
than in either successful short control. Quantity of local wishes alone
cannot account for the predictive gap.

All three five-stage models failed to turn their increased reach into
higher accuracy. Every tested body still preserved all distinct rows
in the frozen input probe, including the full butterfly with exactly
one path per pixel to every final body coordinate. These measurements
separate reach and sample distinctness from learned access to useful
features. The move from two stages to five also adds arity-4 and arity-2
stages, so it does not isolate depth at one arity.

A seed-42 geometry control permuted only the original 784 coordinate
aliases with a separate seeded generator. It left padding positions,
all table draws, head coordinates and the number of dependencies per
feature fixed. Validation rose from 32.94% to **89.50%**. Median body
reach stayed at 25 pixels and mean output entropy rose from 0.49 to
0.91 bits. The shuffled model lowered loss on 13 of 13 sampled
minibatch updates, versus eight of 13 in the row-major butterfly.
The result demonstrates a large placement effect in the tested
two-stage schedule. It does not establish a benefit from the butterfly
connectivity over matched independent or random-grouped wiring.

## D. Information preservation

Two-stage reversible bodies split each five-coordinate group into
registers of size two and three. Every stage applies both directional
corrections and therefore uses four sequential operations along
its longest path, including the fixed XORs. These bodies use 19,200
parameter bits including the head, near the 18,432-bit sparse
reference. Ordinary same-width same-stage transforms use 61,440 bits.
Comparisons by stage count and by parameter count address different
questions. A five-stage reversible butterfly exercises the full
schedule. Input anchoring preserves original image bits as aliases
beside each learned stage and in the head. It matches the ordinary
independent two-stage parameter budget while enlarging routing
availability.

At the initial, halfway and final snapshots, the inverse is checked
against the actual packed diagnostic inputs. Collisions are measured
against distinct already-binarized images. Retained aliases and
invertible bodies can preserve image distinctions even if consumers
cannot extract useful features.

| Seed-42 control | Bits | Sequential depth | Final validation | Exact inverse rows at updates 0 / 54 / 108 |
| --- | ---: | ---: | ---: | ---: |
| Random grouped, random initialization | 61,440 | 3 | 90.30% | — |
| Random grouped, identity initialization | 61,440 | 3 | 90.26% | — |
| Independent with input anchoring | 61,440 | 3 | 54.06% | — |
| Random reversible, random corrections | 19,200 | 9 | 57.06% | 512 / 512 / 512 |
| Random reversible, identity corrections | 19,200 | 9 | 54.48% | 512 / 512 / 512 |
| Butterfly reversible, random corrections | 19,200 | 9 | 21.54% | 512 / 512 / 512 |
| Butterfly reversible, identity corrections | 19,200 | 9 | 18.92% | 512 / 512 / 512 |
| Five-stage butterfly reversible, identity corrections | 27,200 | 21 | 16.92% | 512 / 512 / 512 |

Every reversible case reconstructed all 512 rows at each snapshot.
The best reversible arm was random grouping with random corrections,
at 57.06% on seed 42. Its near-budget nonreversible LUT-5 reference
reached 84.98%. On the same random-grouped ordinary body, identity
initialization reached 90.26%, close to 90.30% with random tables.
Starting from identity was therefore compatible with learning, while
exact continued reversibility did not yield the same endpoint.
Input anchoring also preserved the original signals but peaked at
69.48% after three quarters of the epoch and ended at 54.06%.
Different encodings of preserved information can make it more or less
useful to the fitted head.

The complete reversible butterfly reached a median of 350.5 original
pixels per final body coordinate, with a range of 158–784. This falls
short of global reach at every coordinate despite exact inversion.
The two-stage random reversible body had a median field of only 13
pixels. Its correction entries and head together rewrote 4.88% of
available bits per batch, compared with 0.60% in narrow sparse LUT-5.
These comparisons preserve the nominal threshold, while the reversible
correction tables have fewer inputs and very different entry visitation.

## E. Count communication

The paired count models have 16 mixing units, each with 262 contributions
from groups of arity three and a one-pixel tail. They use 43,680 trainable
bits including the head. Binary, Gray and the central nine-cut
threshold model expose 144 hidden coordinates. The corresponding
head routes and tables are paired, as are the dense contributions.
The one-cut threshold and XOR comparisons expose 16 coordinates and
are paired separately.

Across adjacent counts from zero to 262, binary changes 1.989 bits
on average and up to nine, Gray changes exactly one, and nine-cut
thresholds change 0.034 on average. Binary and Gray preserve the
integer count for every possible value, while multiple vote patterns
can have the same count. Sensitivity for an example and contribution
is recorded both before downstream preferences and after consensus.
In binary, more than one encoded bit can request a change at the same
vote, so those requests can conflict. The unique changing Gray bit
removes this particular source of conflict.

| Seed-42 encoding | Hidden coordinates | Final count vectors / representations | Constant coordinates | Locally sensitive positions | Positions with an encoded wish → post-consensus | Final validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One threshold | 16 | 512 / 14 | 8 | 0.42% | 0.23% → 0.23% | 19.72% |
| Nine central thresholds | 144 | 512 / 1 | 144 | 0.007% | 0.00% → 0.00% | 9.88% |
| Binary | 144 | 512 / 512 | 29 | 100% | 69.40% → 55.49% | 14.38% |
| Gray | 144 | 512 / 512 | 39 | 100% | 51.78% → 51.78% | 14.28% |

The exact encoders repaired the measured loss of count distinctness
and local sensitivity. On seed 42, nine thresholds collapsed to a
constant embedding while both exact encodings kept every count
vector distinct. Gray eliminated conflicts between the changing
encoded coordinates at each vote. Binary still delivered more
post-consensus credit in this run because more of its changing
coordinates received wishes from the head. The repair improved
accuracy over the equal-width threshold control and did not match
the one-threshold reference. Neither exact encoder approached the
earlier 34.58% equal-bit sparse LUT-3 comparison, the predeclared
practical criterion for composing two repaired blocks.

## F. Algebraic mixing

The fixed XOR changes for any individual contribution intervention.
This property measures local sensitivity. The downstream head must
still send an informative request, and several vote changes in one
update can cancel. The diagnostics separate unchanged counts from
changed counts that leave parity unchanged.

The XOR model ended at 9.96% validation after one epoch. Its parity projection mapped 512 distinct count vectors to 510 distinct
representations on the probe, with nearly one bit of mean feature entropy
and no constant XOR coordinate. Every contribution could affect parity. Across training,
99.984% of XOR-coordinate example positions had conflicting downstream
requests. On the final frozen probe, none of the contribution–example
positions received a parity wish. All 13 sampled simultaneous updates
lowered the training-batch margin loss, yet none of those updates
changed a vote in the mixing population. In this trial, upstream
credit starvation was directly observed and multi-vote cancellation
was not needed to explain the result. Lower margin loss on the current
minibatch did not translate into validation classification.

## G. Learning performance

All table rows are final executables after exactly one training epoch.
Training CPU includes the lightweight per-batch counts. Timing for
validation and extra diagnostic probes is recorded separately.
The checkpoints below use the same held-out validation rows.

| Trial (seed 42) | Trainable LUTs | Parameter bits | Depth | Initial validation | Validation 25% → 50% → 75% | Final train | Final validation | Training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lut3-h32` | 2,304 | 18,432 | 3 | 9.00% | 14.86% → 11.78% → 12.82% | 19.01% | 18.98% | 15.85 s |
| `lut3-h128` | 2,304 | 18,432 | 3 | 9.00% | 67.98% → 76.94% → 79.38% | 80.95% | 80.64% | 15.41 s |
| `lut4-h64` | 1,792 | 18,432 | 3 | 10.22% | 75.50% → 80.40% → 83.10% | 84.35% | 84.00% | 14.94 s |
| `lut5-h8` | 1,536 | 18,432 | 3 | 10.36% | 10.88% → 12.42% → 8.54% | 12.72% | 12.56% | 14.69 s |
| `lut5-h32` | 1,536 | 18,432 | 3 | 10.36% | 70.38% → 81.74% → 83.78% | 85.48% | 84.98% | 14.29 s |
| `lut5-h128` | 1,536 | 18,432 | 3 | 10.36% | 48.46% → 64.64% → 70.56% | 74.00% | 73.56% | 14.32 s |
| `lut6-h16` | 1,408 | 18,432 | 3 | 10.08% | 15.64% → 13.54% → 17.26% | 17.54% | 17.38% | 14.19 s |
| `lut6-h32` | 1,408 | 18,432 | 3 | 10.08% | 57.04% → 69.56% → 74.52% | 77.66% | 77.28% | 13.75 s |
| `lut5-wide` | 2,304 | 43,008 | 3 | 11.16% | 61.98% → 86.02% → 88.58% | 90.03% | 89.68% | 28.51 s |
| `independent-s2` | 2,880 | 61,440 | 3 | 9.96% | 70.72% → 87.90% → 89.88% | 90.84% | 90.60% | 42.96 s |
| `grouped-s2` | 2,880 | 61,440 | 3 | 10.62% | 67.82% → 86.92% → 89.08% | 90.45% | 90.30% | 43.50 s |
| `butterfly-s2` | 2,880 | 61,440 | 3 | 10.94% | 22.68% → 20.90% → 25.18% | 33.49% | 32.94% | 41.12 s |
| `independent-s5` | 5,280 | 90,240 | 6 | 9.60% | 11.56% → 12.02% → 10.34% | 12.71% | 12.08% | 65.72 s |
| `grouped-s5` | 5,280 | 90,240 | 6 | 9.78% | 10.72% → 14.52% → 10.68% | 13.70% | 13.90% | 65.71 s |
| `butterfly-s5` | 5,280 | 90,240 | 6 | 9.32% | 12.44% → 9.48% → 9.06% | 11.58% | 11.60% | 63.04 s |
| `grouped-id-s2` | 2,880 | 61,440 | 3 | 12.58% | 54.84% → 86.28% → 89.08% | 90.73% | 90.26% | 39.40 s |
| `anchored-s2` | 2,880 | 61,440 | 3 | 9.42% | 44.84% → 65.70% → 69.48% | 54.49% | 54.06% | 42.17 s |
| `rev-grouped-random-s2` | 2,880 | 19,200 | 9 | 11.84% | 25.08% → 33.98% → 45.40% | 56.17% | 57.06% | 18.39 s |
| `rev-grouped-identity-s2` | 2,880 | 19,200 | 9 | 12.58% | 29.14% → 38.32% → 49.14% | 55.04% | 54.48% | 18.20 s |
| `rev-butterfly-random-s2` | 2,880 | 19,200 | 9 | 11.44% | 14.98% → 13.48% → 13.14% | 22.56% | 21.54% | 18.15 s |
| `rev-butterfly-identity-s2` | 2,880 | 19,200 | 9 | 12.58% | 26.08% → 15.28% → 22.06% | 19.83% | 18.92% | 18.01 s |
| `rev-butterfly-identity-s5` | 5,280 | 27,200 | 21 | 12.58% | 13.10% → 12.32% → 15.98% | 16.68% | 16.92% | 26.93 s |
| `count-threshold1` | 5,472 | 43,680 | 3 | 8.42% | 35.16% → 35.58% → 24.86% | 19.99% | 19.72% | 27.43 s |
| `count-threshold9` | 5,472 | 43,680 | 3 | 10.08% | 9.86% → 9.88% → 9.88% | 9.87% | 9.88% | 21.95 s |
| `count-binary` | 5,472 | 43,680 | 3 | 10.72% | 12.84% → 14.98% → 13.70% | 14.48% | 14.38% | 40.10 s |
| `count-gray` | 5,472 | 43,680 | 3 | 9.66% | 11.18% → 20.76% → 21.48% | 15.14% | 14.28% | 35.94 s |
| `xor-mix` | 5,472 | 43,680 | 3 | 9.86% | 11.08% → 9.88% → 10.06% | 10.68% | 9.96% | 19.54 s |
| `butterfly-s2-shuffled` | 2,880 | 61,440 | 3 | 8.50% | 55.34% → 85.14% → 88.82% | 89.60% | 89.50% | 42.49 s |
| `independent-w1000-s2` | 3,280 | 74,240 | 3 | 9.36% | 31.34% → 29.28% → 30.38% | 34.21% | 34.14% | 49.24 s |
| `independent-w1000-s3` | 4,280 | 90,240 | 4 | 8.84% | 37.58% → 36.60% → 28.36% | 42.66% | 41.96% | 61.64 s |
| `butterfly-w1000-s3` | 4,280 | 90,240 | 4 | 9.68% | 11.74% → 15.30% → 12.52% | 21.00% | 21.34% | 53.46 s |
| `lut5-three` | 1,664 | 22,528 | 4 | 9.44% | 41.96% → 69.36% → 76.02% | 79.58% | 79.66% | 17.04 s |
| `lut5-four` | 1,792 | 26,624 | 5 | 9.44% | 12.24% → 12.38% → 27.24% | 30.08% | 28.76% | 20.07 s |
| `lut5-four-budget` | 1,536 | 18,432 | 5 | 10.26% | 9.04% → 10.42% → 21.92% | 26.58% | 25.68% | 13.98 s |

| Paired circuit seeds | 42 | 43 | 44 | Mean validation | Mean training CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lut3-h128` | 80.64% | 82.34% | 83.00% | 81.99% | 15.18 s |
| `lut5-h32` | 84.98% | 85.22% | 85.16% | 85.12% | 13.77 s |
| `independent-s2` | 90.60% | 90.96% | 90.40% | 90.65% | 42.80 s |
| `grouped-s2` | 90.30% | 90.48% | 90.12% | 90.30% | 42.57 s |
| `butterfly-s2-shuffled` | 89.50% | 89.72% | 90.20% | 89.81% | 41.38 s |
| `rev-grouped-random-s2` | 57.06% | 44.72% | 39.00% | 46.93% | 18.26 s |
| `count-binary` | 14.38% | 8.96% | 10.38% | 11.24% | 39.73 s |
| `count-gray` | 14.28% | 23.30% | 17.34% | 18.31% | 38.28 s |

The confirmation varies the circuit seed while holding the split and
training order fixed. The seed-42 results for the original panels
are listed in the first table. Each condition in the paired comparison
adds two complete epochs on separate circuit draws.

Across three circuit seeds, LUT-3 at H=128 averaged 81.99%, closing
much of the H=32 reference gap. LUT-5 at H=32 still led each matched
start and averaged 85.12%. The shallow independent, random-grouped and
shuffled butterfly conditions averaged 90.65%, 90.30%, and 89.81% at
61,440 bits, with similar measured training CPU. The strongest random
reversible condition averaged 46.93%. Gray averaged 18.31%, compared
with 11.24% for binary, and led binary on seeds 43 and 44. This is
preliminary evidence that the code geometry can affect the fit even
when both encoders are lossless. Both were far below the successful
shallow controls.

## H. Credit and optimization dynamics

At each update the study records signed informative example–signal
positions as well as cells with any credit. A consensus conflict is an
example–signal position where both zero and one were requested before
the merge. Evidence coverage uses trainable truth-table entries as
the denominator. Per-batch occupied patterns count input assignments
seen regardless of the credit. Consecutive reversals count entries
that flip on adjacent updates. Repeated flips use any earlier update.
These denominators differ and capture different ways learning can stall.

Initialization, midpoint and final probes compare the same first four
training batches at frozen tables. Nonzero sign agreement is measured
over entry–batch pairs for which both batches supplied evidence.
The missing-evidence fraction measures all entry–batch positions.
Representation, information retention and inverse probes use the first
of those batches. Eight sampled table-entry flips at initialization
and completion measure functional damage to each stage and the final
prediction. Update 1 and every ninth update are rescored before and
after the installed proposal on the same training examples. The
additional probes leave pressure and training example exposure unchanged.

| Seed-42 condition | Final frozen sign agreement | Final missing evidence | Consecutive reversals / flips | Loss decreases / 13 | Predictions changed by eight-pixel probe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse LUT-3, H=32 | 87.01% | 55.54% | 9.15% | 7 | 5.52% |
| Sparse LUT-3, H=128 | 71.8% | 48.3% | 0.0% | 13 | 3.10% |
| Sparse LUT-5, H=32 | 63.08% | 40.42% | 2.18% | 12 | 1.61% |
| Independent two stages | 61.9% | 64.1% | 2.5% | 13 | 2.05% |
| Butterfly two stages, row-major | 78.5% | 72.7% | 8.9% | 8 | 11.72% |
| Butterfly two stages, shuffled | 61.8% | 63.9% | 3.9% | 13 | 1.34% |
| Random reversible, two stages | 77.2% | 26.9% | 6.6% | 12 | 5.40% |
| Dense binary | 69.1% | 51.0% | 5.8% | 8 | 42.60% |
| Dense Gray | 61.9% | 53.3% | 5.7% | 8 | 24.83% |
| Dense XOR | 72.8% | 78.2% | 0.8% | 13 | 88.72% |

Productive same-batch updates and low functional volatility coincide
in the successful short random and shuffled-body cases. Higher frozen
nonzero sign agreement by itself points the other way in the two
butterflies. Averaged layer-one informative-position rates were
37.08% for short independent wiring and 46.38% for the weaker
short row-major butterfly. The contrast shows why distinguishing actual
wishes, conflicting requests, per-entry evidence and the outcome of
the simultaneous update matters.

The final table-entry perturbation probe found a nonzero effect on
head vote bits in five of eight draws for both dense Gray and XOR,
and seven of eight draws for sparse LUT-5. Among nonzero effects the
head-vote Hamming fractions averaged about 0.059%, 1.013% and 0.014%,
respectively. These are small-sample functional diagnostics. They
separate unvisited or ineffectual entry flips from effective ones
and show potentially large perturbation amplification in the parity
case. They do not estimate stability across all possible edits.

For binary and Gray, none of the changed integer counts in 13
sampled minibatch updates were lost at encoding. A minority of
updates changed some votes in a group while leaving the count
unchanged. That happened on 3,277 of 89,920 changed group–example
positions for binary and 3,897 of 87,165 for Gray. The cancellation
at the sum itself is distinct from binary's coordinate-level credit
conflicts. Both encoders can retain the count exactly and still
produce an ineffective learned representation for the head.

## I. Architectural scalability and cost

The width/depth comparisons use the same 128-vote head. The complete
ordinary 800-coordinate butterfly is five communication stages.
Its partial 1000-coordinate comparison uses 216 fixed zero positions.
The equal-parameter comparison reallocates 90,240 bits between the
800-coordinate five-stage body and a 1000-coordinate three-stage
body with arities 5, 5 and 4. The common two-stage prefix at widths
800 and 1000 provides a width comparison, with different padding loads.
Sparse LUT-5 depth controls supply a separate check of depth and
bit budget without the butterfly grouping.

| Seed-42 scaling trial | Bits | Validation | Training CPU |
| --- | ---: | ---: | ---: |
| Independent, width 800 and two stages | 61,440 | 90.60% | 42.96 s |
| Independent, width 1,000 and two stages | 74,240 | 34.14% | 49.24 s |
| Independent, width 1,000 and three stages | 90,240 | 41.96% | 61.64 s |
| Independent, width 800 and five stages | 90,240 | 12.08% | 65.72 s |
| Butterfly, width 1,000 and three stages | 90,240 | 21.34% | 53.46 s |
| Butterfly, width 800 and five stages | 90,240 | 11.60% | 63.04 s |
| Sparse LUT-5, 128×128 | 18,432 | 84.98% | 14.29 s |
| Sparse LUT-5, three layers of 128 | 22,528 | 79.66% | 17.04 s |
| Sparse LUT-5, four layers of 128 | 26,624 | 28.76% | 20.07 s |
| Sparse LUT-5, four layers of 64 | 18,432 | 25.68% | 13.98 s |

Width expansion at fixed input dimension adds a substantial number of
constant coordinates in this comparison. It changes the effective
distribution of information along the routes. The exact-budget
1000-coordinate three-stage cases are better than their five-stage
800-coordinate counterparts but remain far below the successful
two-stage models. Results for the pure sparse LUT-5 depth controls
also deteriorate at constant width and at the four-layer exact-bit
budget. The matched-bit width-64 model sees at most 320 pixels in
its first layer, versus at most 640 for width 128, which is a separate
capacity and reach change. These cases provide no evidence for a
general depth or width scaling law.

The runtime was CPython 3.14.7 on an AMD EPYC 7B13 with four visible
logical CPUs and approximately 13.6 GiB of available cgroup memory.
Prepared immutable batches occupy roughly 6.2 MiB in the parent.
Independent worker processes reuse the packed batches by forking on
this host. The elapsed sweep times and summed CPU measure concurrent
experiments. Per-model records break down forward execution, output
scores and direct credit, backward consensus, evidence, optimizer,
lightweight diagnostics, validation, and probing. Fixed-operation
forward and backward costs are isolated on the four frozen probe
batches. These timings include the small measurement overhead of
instrumenting the fixed nodes.

| Sweep | Workers | Wall time | Summed training CPU | Summed worker CPU |
| --- | ---: | ---: | ---: | ---: |
| Granularity | 3 | 125.78 s | 145.94 s | 199.08 s |
| Topology | 3 | 194.45 s | 322.06 s | 426.10 s |
| Preservation | 3 | 120.55 s | 181.23 s | 251.10 s |
| Encoding | 3 | 99.73 s | 144.97 s | 201.38 s |
| Scaling | 3 | 164.53 s | 257.91 s | 340.19 s |
| Confirmation | 3 | 301.17 s | 502.84 s | 670.89 s |

| Seed-42 trial | Examples/s wall | Forward CPU | Scores and direct credit | Consensus | Evidence | Optimizer | Final fixed-op probe CPU, forward / backward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lut5-h32` | 2,056 | 1.23 s | 0.69 s | 6.50 s | 1.94 s | 1.84 s | — |
| `lut5-wide` | 1,406 | 2.61 s | 0.62 s | 14.43 s | 3.60 s | 3.45 s | — |
| `independent-s2` | 899 | 3.98 s | 0.67 s | 22.28 s | 5.27 s | 5.17 s | 0.2 / 0.2 ms |
| `grouped-s2` | 893 | 4.05 s | 0.67 s | 22.71 s | 5.31 s | 5.18 s | 0.1 / 0.1 ms |
| `butterfly-s2-shuffled` | 959 | 3.93 s | 0.67 s | 21.99 s | 5.12 s | 5.28 s | 0.1 / 0.2 ms |
| `rev-grouped-random-s2` | 2,206 | 1.59 s | 0.67 s | 7.49 s | 2.67 s | 2.64 s | 14.8 / 31.3 ms |
| `count-binary` | 1,016 | 3.41 s | 0.64 s | 19.78 s | 5.15 s | 5.11 s | 23.2 / 185.5 ms |
| `count-gray` | 1,311 | 3.08 s | 0.57 s | 17.84 s | 4.63 s | 4.50 s | 18.9 / 151.9 ms |
| `xor-mix` | 2,348 | 2.78 s | 0.65 s | 4.37 s | 2.20 s | 4.21 s | 2.2 / 0.2 ms |

No matched serial full-sweep speedup is inferred from the process-pool
times. Final fixed-op probe costs include packed counting or XOR and
the associated active fixed-node backward work, not the LUT evidence
and optimizer work elsewhere in the graph.

## J. Hypothesis assessment

| Hypothesis | Assessment | Evidence in this study |
| --- | --- | --- |
| H7.1 Structured communication | Contradicted as an advantage in the matched cases | Shuffling restored shallow butterfly accuracy without enlarging fields. The shuffled topology did not establish an advantage over the matched random controls. The full row-major butterfly reached all pixels and learned poorly. |
| H7.2 Information preservation | Contradicted as a sufficient intervention in the tested cases | Reversible and anchored bodies preserve input information. Neither approached the strong ordinary reference. Even the weak deep ordinary bodies had zero sampled representation collisions. |
| H7.3 Reversible computation | Unresolved as an architectural benefit | Exact inversion persists across changes to nonlinear corrections, and random reversible communication learned above the majority baseline. The matched-stage and near-budget comparisons give no predictive advantage for these coupling schedules. |
| H7.4 Lossless integer communication | Supported for preservation and local credit | Binary and Gray removed the threshold representation collapse and Gray eliminated cross-bit vote conflicts. Neither repair established useful accuracy at the level of sparse controls. |
| H7.5 Algebraic mixing | Contradicted as productive mixing in the tested XOR case | Local sensitivity was complete, but the downstream head produced conflicts on almost every parity feature position. The near-chance model gave no evidence of useful native learning through this parity block. |
| H7.6 Computational granularity | Supported | Raising H substantially rescued LUT-3, while lowering H collapsed LUT-5. The outcome depends jointly on arity and effective evidence per entry. The uniform-visitation schedule is a rough guide and the role of hidden expressivity remains partly confounded. |
| H7.7 Architectural scalability | Contradicted by the tested width and depth escalations | More stages did not improve either the mixed-radix networks or sparse LUT-5 at these settings. Expanding the width also changed zero padding, which limits the width inference. |

## K. Recommended architecture

Keep the two-layer sparse LUT-5 with H=32 as the parameter-efficient
reference and the wider LUT-5 as a simple accuracy reference. For
larger shallow bodies, the two-stage independently wired and random-grouped
models are the most direct high-accuracy controls. The shuffled butterfly
is a competitive structured placement to compare where regular connectivity
matters, without evidence of a learning advantage over random routes.
An informative follow-up would pair the same input permutations across
topologies at two and more stages, and vary fixed head and hidden inertia
separately. That would distinguish early input placement, depth and
effective granularity without changing the learner.

## L. Reproduction and limitations

Use the `step07-research` checkout, Python 3.11 or newer and the same canonical MNIST
archives. Optional NumPy accelerates preprocessing. The training path
uses packed Python integers. The default seed is 42 unless specified.

```sh
python -m pip install '.[mnist]'
python -c 'from lrp.mnist import load_mnist; load_mnist(download=True, include_test=False)'
python -m unittest discover -s tests -v
```

Run the mixed-operator sanity pilot, then full trials. The sanity pilot
uses only 1,025 training examples to exercise the partial batch and
model serialization. It is excluded from predictive comparisons.

```sh
python -m experiments.step07_communication --workers 1 \
  --condition butterfly-s2 --condition rev-butterfly-identity-s2 \
  --condition anchored-s2 --condition count-threshold9 --condition count-binary \
  --condition count-gray --condition xor-mix --train-limit 1025 --validation-limit 256 \
  --models-dir artifacts/step07-pilot --output artifacts/step07-pilot.json.gz

python -m experiments.step07_communication --stage granularity --workers 3 \
  --output artifacts/step07-granularity.json.gz
python -m experiments.step07_communication --stage topology --workers 3 \
  --models-dir artifacts/step07-topology --output artifacts/step07-topology.json.gz
python -m experiments.step07_communication --stage preservation --workers 3 \
  --models-dir artifacts/step07-preservation --output artifacts/step07-preservation.json.gz
python -m experiments.step07_communication --stage encoding --workers 3 \
  --models-dir artifacts/step07-encoding --output artifacts/step07-encoding.json.gz
```

```sh
python -m experiments.step07_communication --stage scaling --workers 3 \
  --models-dir artifacts/step07-scaling --output artifacts/step07-scaling.json.gz
python -m experiments.step07_communication --workers 3 \
  --condition lut3-h128 --condition lut5-h32 \
  --condition independent-s2 --condition grouped-s2 --condition butterfly-s2-shuffled \
  --condition rev-grouped-random-s2 --condition count-binary --condition count-gray \
  --seed 43 --seed 44 --models-dir artifacts/step07-confirmation \
  --output artifacts/step07-confirmation.json.gz

python -m experiments.mnist evaluate --split validation \
  --model experiments/results/step07-models/butterfly-s2-shuffled-42.json \
  --output artifacts/step07-shuffled-validation.json
```

The results use one split, one training order, one epoch and a limited
number of circuit seeds. Full ordinary and reversible butterflies use
mixed arities, so changing stage count changes both sequential depth
and the mix of primitive arities. Widening a communication body adds
zero padding. Reversible comparisons match width and stage count in
one panel and approximate a strong sparse budget in another. The
grouping patterns, subrounds, bit budgets and effective optimization
rates still differ. The diagnostics describe finite fixed probes and
cannot establish absence of collisions on unseen inputs for ordinary
bodies.

The campaign omitted arities 7 and 8, near-identity partial correction
initialization, accumulating feature banks, extra training-order seeds,
two or more complete ordinary butterfly blocks, and deep lossless
count encodings. The one-block count results were below the stated
composition criterion. The five-stage butterfly results did not
justify much larger stacks in this protocol. No configuration was
selected on official test performance.

Granularity (archive path `experiments/results/step07-granularity.json.gz`) ·
Topology (archive path `experiments/results/step07-topology.json.gz`) ·
Preservation (archive path `experiments/results/step07-preservation.json.gz`) ·
Encoding (archive path `experiments/results/step07-encoding.json.gz`) ·
Scaling (archive path `experiments/results/step07-scaling.json.gz`) ·
Confirmation (archive path `experiments/results/step07-confirmation.json.gz`) ·
Saved executables (archive path `experiments/results/step07-models/README.md`)
