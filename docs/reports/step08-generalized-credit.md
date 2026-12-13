# Step 8 — Generalized credit and adaptive computational composition

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Implementation and controls

Each trial uses the existing MNIST split of 55,000 training and 5,000
validation images, split seed 42, shuffle seed 4201, pixel threshold 128
and batches of 512 with a 216-image tail. The executable is evaluated
at initialization and after updates 27, 54, 81 and 108. The objective
is the integer multiclass margin with 128 LUT-3 votes per class and
margin 32. Every adjustable table entry and routing bit uses H=32.
Both parameter types process the same frozen trace and commit together.
The official test set stays reserved. Step 7 code, archives and
representative models are recoverable at `step07-research` (`8baaaed`).
[Step 7 report](step07-programmable-communication.md)

**Packed majority.** The existing signed Boolean sensitivities propagate
masked wants-zero and wants-one requests. Consensus keeps positions with
unanimous requests. Majority preserves multiplicity until every consumer
and direct objective has contributed, then compares packed count planes
and emits one ternary preference per row. Equal nonzero counts abstain.
Repeated slots within a LUT still participate in one joint source
intervention. Fixed XOR, threshold and count-bit nodes use the same
local rules under both merges. No-conflict rows can bypass counting.

**Accumulating state.** Each hidden stage appends a bank of LUT outputs to
the addressable signal pool. A read from any previous stage is an index
into the same packed trace. No vectors are duplicated. Expanded pools
choose operands uniformly over available signals; common original
first-stage routing and final-stage head routing keep the paired
reference initialization. The three controls are layered routing,
accumulating hidden routing with a final-stage head, and accumulating
hidden routing with an all-state head. The equal-width comparisons
retain the same stage sizes, arities, LUT count and table bit count.

**Static selectors.** A port stores two distinct candidate references
and a static selection bit. Both candidate sources precede its
instruction and come from the permitted operand pool. Frozen and
adaptive arms have the same candidates, selected first operand,
tables, inputs, head and credit rule. Frozen selectors consume no
optimizer entries. For an adaptive port, the current LUT output is
available from the frozen trace. The alternative output changes
only that port and leaves the table and other ports fixed. The local
evidence is the cost at selector zero minus the cost at selector one
against frozen output wishes. Evidence uses the current routes for
table entries. Updating a route can change what an entry means, and
the optimizer still retains accumulated table pressure unless that
table entry flips. Ordinary reverse propagation reaches selected
sources only.

The optimizer stores per-cell pressure as table entries followed by
enabled routing ports. Updating both kinds of bits uses the existing
integer inequality and resets only a flipped bit's pressure.
Version-four executable JSON holds candidate references and selectors.
Resolution replaces selector metadata with the already-selected
ordinary source indices. This preserves every computed signal,
including the predictions, and removes candidate-bank storage.
It leaves graph pruning outside the experiment.

The correctness fixtures cover packed versus independent scalar request
counts, masked supervision, repeated slots, exact fixed macro credit,
a useful majority decision and a reconvergent wrong majority sign.
Selector fixtures cover exhaustive scalar local comparisons, zero
effect when candidates agree or a slot is ignored, discovery through
local evidence, destructive joint route edits, simultaneous route and
table updates, and lack of ordinary credit on unselected routes.
The training tests compare serial and process results and verify that
diagnostics leave the learned executable and routing trajectory intact. All 120
active tests passed on CPython 3.12 and 3.14.

## B. Generalized credit

The primary crossover compares consensus and majority on identical
starts in the shallow width-128 LUT-5, four-stage width-128 LUT-5,
XOR mixing, and independent width-800 two-stage LUT-5 architectures.
At updates 0, 54, and 108, isolated interventions force sampled
signals to zero and one and replay all downstream uses together.
The comparison evaluates the full classifier margin on every
diagnostic example. Signals are sampled within each stage, with both
lower and higher fan-out represented. This measures the exact loss
direction for that isolated signal, which can differ from the signed
local approximation on reconvergent paths.

Direction agreement conditional on nonzero exact credit counts
abstentions as misses. Precision divides correct directions by
nonzero approximate preferences, including false credit in the
denominator. Local recovered positions are conflicts resolved by
majority in its own backward traversal. They need not equal the
difference in total coverage between two traversals.

| Seed-42 crossover | Final validation consensus → majority | Training CPU consensus → majority | Backward CPU consensus → majority |
| --- | ---: | ---: | ---: |
| Shallow LUT-5 | 84.98% → 86.00% | 14.38 → 16.18 s | 6.50 → 8.14 s |
| Deep LUT-5 | 28.76% → 9.72% | 20.61 → 23.16 s | 9.82 → 12.13 s |
| XOR mixing | 9.96% → 10.12% | 21.20 → 41.73 s | 4.58 → 21.01 s |
| Wide LUT-5 | 90.60% → 89.68% | 43.46 → 48.92 s | 22.30 → 27.36 s |

| Final consensus-trained state | Sampled positions | Approximate coverage consensus → majority | Exact-direction agreement when exact is nonzero | Precision consensus → majority |
| --- | ---: | ---: | ---: | ---: |
| Shallow LUT-5 | 3,072 | 34.67% → 45.77% | 68.41% → 90.99% | 95.59% → 96.30% |
| Deep LUT-5 | 6,144 | 50.68% → 63.88% | 57.68% → 76.43% | 79.13% → 83.18% |
| XOR mixing | 3,072 | 0.00% → 88.18% | 0.00% → 81.09% | — → 67.74% |
| Wide LUT-5 | 4,608 | 31.25% → 32.81% | 88.79% → 92.80% | 96.81% → 96.36% |

Each row of the second table is a comparison on one fixed executable,
so differences measure the merge and its propagated requests rather
than the outcome of two trainings. The sampled wide model includes
its fixed padding bank. On the final consensus-trained XOR state,
majority gave the correct direction at 1,835 positions, the opposite
direction at 366, and a wish at 508 positions whose exact effect was
zero. On its own final state the majority-trained XOR network had
informative requests on 7,052 of 8,192 XOR feature–example positions.
The additional supervision produced more updates and validation
stayed near the majority-class baseline.

In the deep network majority improved sampled agreement while
increasing average table flips from roughly 105 to 328 per batch.
Loss rose on six of 13 sampled simultaneous updates, compared with
one under consensus. This distinguishes locally better credit from
a useful joint executable change under the fixed pressure rule.
Shallow majority had a higher endpoint on seed 42, after starting
more slowly at the first checkpoint. Wide majority was slower and
finished slightly lower. These results justify retaining consensus as
the reference rather than replacing it globally.

All four consensus reference runs matched the shared non-timing
Step 7 trajectories. That includes five validation checkpoints,
both final evaluations, all 108 batch summaries, and shared
frozen-study and same-batch objective fields.

### Packed 2:1 supermajority

The added merge accepts a one request when `N1 > 0` and
`N1 >= 2*N0`, and accepts zero under the symmetric test. It abstains
at three versus two and accepts at two versus one. Empty and
unanimous rows use the packed fast path. Conflicting rows use packed
count planes and double the opposing count by shifting its plane
index. The propagated result remains ternary. Zero counts never
create a preference. The optimizer, data, initialization and
evaluation are held fixed in the paired tests.

This extension runs every architecture and circuit seed used for
majority, including shallow, deep, XOR and wide reference cases
and frozen and adaptive variants of the two accumulating states.
All three merges are probed on the same saved frozen models to
distinguish directional accuracy from end-to-end effects.

| Paired seed-42 model | Consensus validation | Majority validation | 2:1 validation | 2:1 training CPU |
| --- | ---: | ---: | ---: | ---: |
| Shallow LUT-5 | 84.98% | 86.00% | 84.10% | 16.47 s |
| Deep LUT-5 | 28.76% | 9.72% | 10.70% | 22.34 s |
| XOR | 9.96% | 10.12% | 9.96% | 39.22 s |
| Wide LUT-5 | 90.60% | 89.68% | 90.46% | 49.64 s |
| All-state frozen | 59.86% | 56.04% | 50.84% | 23.48 s |
| All-state adaptive | 67.22% | 63.64% | 52.78% | 39.23 s |
| Body frozen | 87.46% | 63.36% | 86.88% | 18.89 s |
| Body adaptive | 86.72% | 84.06% | 85.40% | 28.52 s |

| Final consensus-trained model | Consensus exact direction | Majority exact direction | 2:1 exact direction | 2:1 recovered (full trace) | 2:1 conflicting abstentions (full trace) |
| --- | ---: | ---: | ---: | ---: | ---: |
| shallow | 68.41% | 90.99% | 89.45% | 14,390 | 12,265 |
| deep | 57.68% | 76.43% | 74.77% | 29,932 | 37,945 |
| xor | 0.00% | 81.09% | 27.53% | 3,389 | 4,803 |
| wide | 88.79% | 92.80% | 92.80% | 20,439 | 47,058 |

| Matched fan-out at B=512 | Consensus µs | Majority µs | 2:1 µs |
| --- | ---: | ---: | ---: |
| 1 | 4.95 | 5.78 | 5.66 |
| 4 | 13.35 | 24.39 | 25.63 |
| 16 | 45.55 | 75.98 | 77.53 |
| 64 | 181.16 | 303.74 | 303.93 |
| 256 | 684.77 | 1348.16 | 1297.72 |

The paired repetitions put the stricter merge between majority and
consensus on shallow LUT-5 (84.32% versus 83.73% and 85.12%).
It gave less variable shallow endpoints than ordinary majority
in these three starts and did not beat consensus on any of them.
The ordinary four-stage network remained near chance, averaging
11.34%. The frozen accumulating body averaged 86.17% with 2:1
credit, above majority's 78.29% and below consensus's 87.07%.
The adaptive accumulating body averaged 87.03% with 2:1 credit,
85.68% with majority and 87.70% with consensus. The stricter rule
mitigated the failures of ordinary majority in the accumulating
body while leaving the simpler consensus control slightly ahead.

On seed 42, the stricter merge improved the frozen accumulating
body from 63.36% with majority to 86.88%, close to consensus
at 87.46%. Its average table flips fell from 525 to 243 per batch.
Adaptive 2:1 credit on the same body reached 85.40%, versus 84.06%
for adaptive majority and 86.72% for adaptive consensus. The
ordinary deep LUT-5 remained near chance. The wide model reached
90.46%, close to 90.60% for consensus.

On the same frozen LUT-5 programs, 2:1 supermajority retained most
of majority's exact-direction agreement. It was more restrictive
on XOR. It supplied informative wishes at 3,389 of 8,192 XOR
feature–example positions on the final probe, and the upstream
mixing LUTs had nonzero net evidence at about 15,413 entries per
batch on average. Nevertheless the final executable was byte-for-byte
identical to the consensus XOR executable. Neither model had any
net change from initialization in its mixing-table bits. The
majority model changed 6,888 such bits from initialization, yet
also classified near chance. These cases distinguish receiving
credit, accumulating sufficient opposition to flip a bit, and
learning a useful computation.

The packed 2:1 timing sweep has similar costs to ordinary majority
within the same synthetic comparison. It shifts the opposing planes
rather than allocating a separate per-example doubled count.
Its end-to-end cost still depends on changes to the number of
requests that survive each merge.

## C. Computational state

The two- and four-stage accumulation panel holds hidden width at 128
and initially holds the merge at consensus. The final-stage head
keeps a late-stage interface while expanding what that stage can use.
An all-state head also gains access to raw inputs and earlier
features. Every candidate pool is inventoried by source stage,
and selected operand origins, nonadjacent reads, active
consumers, reuse and head depth are measured at frozen checkpoints.
Actual feature usefulness is checked using downstream perturbations
on a small fixed subset. Structural depth and sampled functional
influence describe different properties.

| Seed-42 body | Table bits | Final validation | Head slots reading learned signals | Head votes at maximal nominal depth |
| --- | ---: | ---: | ---: | ---: |
| Layered, two stages | 18,432 | 84.98% | 100% | 1,280 / 1,280 |
| Accumulating body, two stages | 18,432 | 86.14% | 100% | 1,170 / 1,280 |
| All-state head, two stages | 18,432 | 52.36% | 24.97% | 234 / 1,280 |
| Layered, four stages | 26,624 | 28.76% | 100% | 1,280 / 1,280 |
| Accumulating body, four stages | 26,624 | 87.46% | 100% | 437 / 1,280 |
| All-state head, four stages | 26,624 | 59.86% | 39.30% | 47 / 1,280 |

Final-stage-head accumulation restored useful four-stage learning
without giving the head a direct input path. The fourth hidden
stage itself read 430 of 640 operands directly from raw input
and another 147 from nonadjacent learned stages. Intermediate
signals therefore had real opportunities for functional reuse, and
the improvement did not require all head votes to use the longest
chain. Selected intervention probes found earlier learned signals
that affected later features and the output votes, alongside
probed signals with no measurable output effect.

With an all-state head, restricting no classifier ports diluted
access to the learned banks in the tested uniform routing. More
early features had a structural path to an output, but raw inputs
occupied 60.70% of four-stage head slots and 75.03% of two-stage
head slots. The two controls distinguish a useful shortcut inside
the body from the lower-performing case of broadly exposing nearly
everything directly to the classifier.

## D. Dependency learning

Four-stage width-128 layered and accumulating models compare
adaptive routing against frozen versions. Hidden and head ports both
learn in the adaptive models. Each has 26,624 table bits plus 6,400
routing bits. A wider ordinary four-stage LUT-5 model at width 178
has 33,024 table bits, which supplies the same total adjustable
budget with additional LUTs. The primary route test compares identical
initial computation and candidate sets. The bit-budget control addresses
how the extra capacity is spent.

Local routing evidence is compared with the complete margin change
under sampled isolated route flips, using both large local contrasts
and randomly chosen ports in the body and head. On sampled actual
updates the same frozen program is also evaluated with table edits
only, route edits only, and the combined commit. These counterfactuals
are scored separately from training. They help detect local
interference without feeding it into the optimizer.

| Seed-42 paired state | Frozen validation | Adaptive validation | Adaptive body selectors ever flipped | Adaptive head selectors ever flipped |
| --- | ---: | ---: | ---: | ---: |
| Layered | 28.76% | 22.96% | 78.05% | 70.34% |
| All-state head | 59.86% | 67.22% | 68.05% | 78.80% |
| Accumulating body, final-stage head | 87.46% | 86.72% | 28.52% | 76.74% |

The same total-bit wider layered control reached 35.08%. Spending
the extra bits on selectors in the layered case was less effective
in this run than spending them on more fixed LUTs. Adaptive routing
on the all-state model improved its paired seed-42 endpoint and
restored predictions for all classes, while the frozen model
never predicted digits 5, 8 or 9. The gains therefore depended on
the operand pool and readout.

The all-state adaptive model averaged 55.2 body and 150.4 head
selector flips per minibatch. Layered adaptation averaged 44.9 and
48.0, respectively. Identical candidate vectors in the all-state
case accounted for 6.22% of body and 3.46% of head selector–batch
positions. All observed selector flips changed the locally
evaluated output for some rows on their frozen minibatch. This is
a local effect, not proof of predictive improvement. The
all-state experiment retained positive pressure on about 538 body
table entries and 401 head table entries in matrices whose operand
selections changed on an average update.

For the layered and all-state seed-42 samples, isolated local and
global loss directions agreed in each of 12 sampled body flips
per model and in each of 12 head flips per model. The sample
includes ports with strong absolute evidence as well as randomly
drawn ports, limiting the generality of this comparison. For one
head vote the direct multiclass integer credit can reproduce the
local loss difference exactly with all other votes held fixed.
Hidden changes can affect several votes and have no such guarantee.

Across the three paired starts the all-state adaptive model averaged
67.87% versus 57.55% for frozen routing and improved every seed.
With the stronger final-stage head, adaptive routing averaged
87.70% versus 87.07% and led in two of the three paired starts.
Training CPU in that final-stage comparison averaged 31.71 s
adaptive and 17.69 s frozen. The extra capacity yielded a much
larger gain when the initial readout was the weaker all-state
arrangement.

## E. Combined architecture

The four-stage interaction panel compares majority, accumulation,
and adaptive dependency selection against their paired controls.
The comparison retains the consensus reference and explicitly tests
majority with accumulation and route learning. A larger number of
learned routes, live features, or coherent wishes is evaluated
alongside classification accuracy.

With the all-state head, adaptive routing raised majority validation
from 56.04% to 63.64% on seed 42. The same routing comparison under
consensus went from 59.86% to 67.22%. Majority helped neither of those
endpoints relative to the corresponding consensus arm. The all-state
benefit of learning routes was therefore present under both merges,
and the combined model did not beat adaptive routing under consensus.

The stronger accumulating-body architecture exposed a different
interaction. Under consensus, its frozen and adaptive endpoints
were 87.46% and 86.72%. Under majority they were 63.36% and 84.06%.
Learning routes recovered 20.70 points within majority on this
start. The combined configuration still finished 3.40 points below
the simpler consensus model with fixed routes. This is evidence
of an interaction between state, selectors and the merge. It is
not a demonstration that all three are needed for the strongest
learning. Across three seeds, adaptive routing improved the
majority body endpoint in every pair, from 78.29% to 85.68% on
average. The largest difference was the seed-42 recovery. The
other two paired gains were 1.02 and 0.46 points. The combined
majority mean remained below the 87.07% fixed-route consensus
mean and the 87.70% adaptive consensus mean.

## F. Learning results

All results are final executables after one epoch. Training CPU
excludes validation and read-only probes. Reported prediction and
loss curves use the same validation examples at each checkpoint.

| Seed-42 configuration | Merge | Table bits | Routing bits | Initial validation | Validation 25% → 50% → 75% | Final train | Final validation | Training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shallow-consensus` | consensus | 18,432 | 0 | 10.36% | 70.38% → 81.74% → 83.78% | 85.48% | 84.98% | 14.38 s |
| `shallow-majority` | majority | 18,432 | 0 | 10.36% | 40.14% → 81.62% → 84.44% | 86.18% | 86.00% | 16.18 s |
| `deep-consensus` | consensus | 26,624 | 0 | 9.44% | 12.24% → 12.38% → 27.24% | 30.08% | 28.76% | 20.61 s |
| `deep-majority` | majority | 26,624 | 0 | 9.44% | 10.76% → 10.18% → 9.50% | 9.88% | 9.72% | 23.16 s |
| `xor-consensus` | consensus | 43,680 | 0 | 9.86% | 11.08% → 9.88% → 10.06% | 10.68% | 9.96% | 21.20 s |
| `xor-majority` | majority | 43,680 | 0 | 9.86% | 9.86% → 10.02% → 10.10% | 10.42% | 10.12% | 41.73 s |
| `wide-consensus` | consensus | 61,440 | 0 | 9.96% | 70.72% → 87.90% → 89.88% | 90.84% | 90.60% | 43.46 s |
| `wide-majority` | majority | 61,440 | 0 | 9.96% | 61.86% → 60.00% → 86.54% | 90.15% | 89.68% | 48.92 s |
| `body2-fixed` | consensus | 18,432 | 0 | 9.76% | 43.66% → 79.38% → 84.94% | 86.15% | 86.14% | 13.71 s |
| `all2-fixed` | consensus | 18,432 | 0 | 9.76% | 48.28% → 57.18% → 59.34% | 52.75% | 52.36% | 14.70 s |
| `body4-fixed` | consensus | 26,624 | 0 | 9.72% | 64.66% → 82.18% → 86.78% | 87.63% | 87.46% | 17.20 s |
| `all4-fixed` | consensus | 26,624 | 0 | 8.68% | 46.12% → 62.44% → 56.64% | 59.81% | 59.86% | 16.66 s |
| `layered4-frozen` | consensus | 26,624 | 0 | 9.44% | 12.24% → 12.38% → 27.24% | 30.08% | 28.76% | 20.81 s |
| `layered4-adaptive` | consensus | 26,624 | 6,400 | 9.44% | 9.52% → 9.90% → 11.82% | 22.93% | 22.96% | 38.30 s |
| `all4-frozen` | consensus | 26,624 | 0 | 8.68% | 46.12% → 62.44% → 56.64% | 59.81% | 59.86% | 20.79 s |
| `all4-adaptive` | consensus | 26,624 | 6,400 | 8.68% | 50.76% → 58.70% → 57.48% | 67.34% | 67.22% | 35.96 s |
| `layered4-budget` | consensus | 33,024 | 0 | 10.52% | 11.14% → 11.60% → 22.78% | 35.28% | 35.08% | 24.93 s |
| `all4-frozen-majority` | majority | 26,624 | 0 | 8.68% | 58.32% → 59.38% → 60.36% | 56.55% | 56.04% | 21.96 s |
| `all4-adaptive-majority` | majority | 26,624 | 6,400 | 8.68% | 63.34% → 58.34% → 65.60% | 63.90% | 63.64% | 36.05 s |
| `body4-frozen` | consensus | 26,624 | 0 | 9.72% | 64.66% → 82.18% → 86.78% | 87.63% | 87.46% | 17.99 s |
| `body4-adaptive` | consensus | 26,624 | 6,400 | 9.72% | 73.50% → 84.96% → 86.50% | 87.26% | 86.72% | 31.71 s |
| `body4-frozen-majority` | majority | 26,624 | 0 | 9.72% | 46.28% → 58.08% → 50.78% | 63.52% | 63.36% | 20.51 s |
| `body4-adaptive-majority` | majority | 26,624 | 6,400 | 9.72% | 41.46% → 35.80% → 74.30% | 84.16% | 84.06% | 30.06 s |
| `layered8-fixed` | consensus | 43,008 | 0 | 9.54% | 10.32% → 10.40% → 10.04% | 10.33% | 10.10% | 33.22 s |
| `body8-fixed` | consensus | 43,008 | 0 | 9.84% | 77.00% → 83.64% → 86.54% | 86.62% | 86.92% | 25.44 s |
| `all8-fixed` | consensus | 43,008 | 0 | 8.68% | 34.12% → 51.42% → 55.98% | 70.91% | 71.18% | 30.59 s |
| `shallow-supermajority` | supermajority | 18,432 | 0 | 10.36% | 34.00% → 58.66% → 79.68% | 84.91% | 84.10% | 16.47 s |
| `deep-supermajority` | supermajority | 26,624 | 0 | 9.44% | 9.94% → 10.70% → 10.10% | 10.29% | 10.70% | 22.34 s |
| `xor-supermajority` | supermajority | 43,680 | 0 | 9.86% | 11.08% → 9.88% → 10.06% | 10.68% | 9.96% | 39.22 s |
| `wide-supermajority` | supermajority | 61,440 | 0 | 9.96% | 60.24% → 86.86% → 89.68% | 90.74% | 90.46% | 49.64 s |
| `all4-frozen-supermajority` | supermajority | 26,624 | 0 | 8.68% | 42.40% → 64.44% → 64.12% | 50.71% | 50.84% | 23.48 s |
| `all4-adaptive-supermajority` | supermajority | 26,624 | 6,400 | 8.68% | 52.68% → 64.20% → 63.16% | 53.54% | 52.78% | 39.23 s |
| `body4-frozen-supermajority` | supermajority | 26,624 | 0 | 9.72% | 47.66% → 76.92% → 84.40% | 86.47% | 86.88% | 18.89 s |
| `body4-adaptive-supermajority` | supermajority | 26,624 | 6,400 | 9.72% | 29.02% → 42.20% → 78.44% | 86.12% | 85.40% | 28.52 s |

| Paired circuit seeds | 42 | 43 | 44 | Mean validation | Mean training CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shallow-consensus` | 84.98% | 85.22% | 85.16% | 85.12% | 14.42 s |
| `shallow-majority` | 86.00% | 84.90% | 80.28% | 83.73% | 16.22 s |
| `deep-consensus` | 28.76% | 25.06% | 26.32% | 26.71% | 20.54 s |
| `deep-majority` | 9.72% | 10.58% | 10.22% | 10.17% | 23.07 s |
| `body4-frozen` | 87.46% | 87.44% | 86.32% | 87.07% | 17.69 s |
| `body4-adaptive` | 86.72% | 88.38% | 88.00% | 87.70% | 31.71 s |
| `all4-frozen` | 59.86% | 58.06% | 54.72% | 57.55% | 20.94 s |
| `all4-adaptive` | 67.22% | 58.44% | 77.96% | 67.87% | 36.33 s |
| `body4-frozen-majority` | 63.36% | 85.16% | 86.34% | 78.29% | 19.98 s |
| `body4-adaptive-majority` | 84.06% | 86.18% | 86.80% | 85.68% | 30.95 s |
| `shallow-supermajority` | 84.10% | 84.38% | 84.48% | 84.32% | 16.16 s |
| `deep-supermajority` | 10.70% | 12.34% | 10.98% | 11.34% | 22.75 s |
| `body4-frozen-supermajority` | 86.88% | 85.02% | 86.62% | 86.17% | 19.25 s |
| `body4-adaptive-supermajority` | 85.40% | 87.50% | 88.18% | 87.03% | 29.89 s |

## G. Learning dynamics

The basic run records table and route evidence magnitudes, pressure,
turnover and consecutive and repeated flips. A measured candidate
difference is distinct from an actual executable change. If a
candidate is identical on a batch or the LUT has no wishes, a route
can receive zero evidence without a full alternative LUT evaluation.
The routing diagnostics keep those cases distinct from an evaluated
alternative that leaves the output unchanged. Frozen-state evidence
agreement is based on the same four training batches at each snapshot.

In each of the seed-42 layered and all-state adaptive runs, route-only
counterfactual commits increased loss on zero of 13 sampled minibatches.
The corresponding table-only and combined ascents were 5 and 7
for the layered model, and 4 and 5 for the all-state model. In the
all-state arm mean route-only loss change was −4.05 votes' worth of
margin loss per example, table-only −0.55, and the actual joint
change −0.66. The combined change was much smaller than the sum
of the separate changes. The layered adaptive model had little
joint progress despite productive isolated route edits, and its
validation was worse than its frozen control.

Mean absolute evidence at all-state adaptive selectors was 5.04 per
body port and 7.45 per head port, versus 3.35 per truth-table entry
overall. This illustrates that the fixed threshold gives different
effective update timing for functions and dependencies. Retained
table pressure and simultaneous remapping could contribute to
interference. The experiment measured the interaction and did not
separately manipulate pressure reset behavior.

Body accumulation with majority and adaptive routing averaged
470.6 table flips per update, compared with 137.0 under adaptive
consensus in the same state, even though both used H=32.
In the majority arm, 98.65% of head selectors changed at least once
and 94.22% changed more than once. Its mean sampled route-only
loss change was −3.66 per example while the joint change was −1.04.
This arm learned despite heavy selector turnover. The rate of
parameter rewriting by itself does not determine the endpoint.

## H. Computational hierarchy

The graph summaries distinguish all instructions, instructions
accessible in an operand pool, producers reachable by selected
dependencies, potential dependencies from unused candidates,
instructions receiving evidence, and sampled functional influence.
The selected active chain can differ from the nominal count of stages.
When latent capacity is reused, the diagnostic records both
nonadjacent source links and whether forcing a sampled signal can
affect later signals, output votes or the margin.

In the seed-42 body4 frozen model, 351 of 512 hidden instructions
had selected paths to the outputs and 207 learned signals had
multiple active consumers. In the adaptive consensus model those
counts fell to 316 and 197. The final hidden stage read 461 raw
operands out of 640, up from 430, and the number of head votes
at selected depth five fell from 437 to 297. The learned graph
retained some longer paths and made more short routes. These
changes show how dependency learning can reorganize a shallow
effective computation within a nominally four-stage network.

For the frozen body4 final probe, forcing one first-stage signal
changed later-stage positions in all three following hidden banks
and changed 207 output-vote positions. The margin changed for
eight of 64 probe images. Six of the eight sampled hidden signals
changed votes somewhere, while two had no observed output effect.
The positive cases identify reuse across stages within the sampled
inputs. They do not establish that the longest chain was necessary
for the validation improvement.

In the all-state adaptive condition the fraction of head operands
from learned banks stayed close to 39% throughout training, and
the count of reused instructions fell from 453 to 441. Selection
changed specific dependencies and improved one seed's endpoint
without an aggregate shift toward deeper features.

| Seed-42 eight-stage state | Table bits | Final validation | Longest selected chain |
| --- | ---: | ---: | ---: |
| Layered | 43,008 | 10.10% | 9 |
| Accumulating body, final-stage head | 43,008 | 86.92% | 8 |
| All-state head | 43,008 | 71.18% | 8 |

The eight-stage body-only result stayed near the four-stage body's
87.46%, while ordinary layering collapsed. Its last hidden bank had
284 raw operands out of 640. Only 201 of 1,280 head votes were at
selected depth eight, while 524 were at depth six and 407 at
depth seven. The all-state model had 12 head votes at depth eight
and several shallower alternatives. This supports trainability of
a deeper *layout* with shorter accessible paths. The result is still
below the historical two-layer width-512 LUT-5 reference at the same
43,008 table bits (89.68% on seed 42). It supplies no evidence
of an accuracy gain from increasing learned computational depth.

## I. Computational efficiency

The trials run on CPython 3.14.7 with four logical AMD EPYC 7B13
CPUs visible, 13.6 GiB cgroup memory, and process-level parallelism
for independent runs. The parent packs data once. Read-only batches
are available to forked workers by copy on write. Forward execution,
output credit, backward propagation, entry evidence, routing
alternative evaluation and popcounts, optimizer work and diagnostics
are recorded separately. Clean backward timings compare the two merges
on the same frozen trace. The merge profiles also count incoming
consumer masks and packed count-plane storage. These measurements
exclude Python object overhead from the reported plane payload.

A small timing control uses a shared source and 1–256 identity
consumers across packed batches of 128, 512 and 1,024 rows. Its CPU
timing includes propagation as well as aggregation. This separates
planned fan-out and batch width from architecture and data changes.
The full-model inference probe compares the saved adaptive executable
and the resolved executable on the same batches.

| Fan-out, B=512 | Consensus median backward | Majority median backward | Majority peak count planes |
| ---: | ---: | ---: | ---: |
| 1 | 9.69 µs | 11.97 µs | 0 |
| 4 | 27.48 µs | 43.00 µs | 4 |
| 16 | 99.39 µs | 156.84 µs | 8 |
| 64 | 348.36 µs | 548.03 µs | 12 |
| 256 | 1,267.98 µs | 2,267.32 µs | 14 |

The 14 planes amount to at most 896 bytes of packed payload in the
B=512 stress case. This excludes Python objects and buffered request
masks. The width-800 MNIST run had a moderate majority penalty,
whereas collapsed XOR under consensus propagates almost nothing
through the mixing parts. Majority's recovery of those requests
therefore changes the workload itself. The clean frozen XOR
probe on the final consensus state took 31.89 ms with consensus
and 194.94 ms with majority. Its end-to-end training CPU rose
from 21.20 to 41.73 s. The all-state adaptive arm spent 7.53 s
on alternate LUT evaluation and 2.37 s on routing evidence
within 35.96 s of training CPU.

The archived all-state adaptive model was 154,216 bytes. Its resolved
executable was 57,009 bytes. Resolving removed 12,800 candidate
references while keeping the 6,400 already-selected references, all
1,792 LUTs and their ordinary forward order. Loading the two files
and running the validation partition produced exactly the same
packed intermediate traces and all 5,000 predictions. Median CPU
for validation forward and decoding was 0.2081 s full and 0.2089 s
resolved across three passes. Selecting static routes in advance
already removes candidate evaluation at inference, so the measured
benefit of resolution here is stored model size. The executable
still includes structurally dormant cells.

The combined four-stage body model likewise matched all 5,000
validation traces and predictions. Its full and resolved files
were 163,931 and 60,165 bytes, and median CPU was 0.1880 and
0.1950 s, respectively. These short inference timings do not
establish a speed gain from changing the file representation.

The adaptive 2:1 body model also matched all 5,000 validation
traces and predictions. Its model size went from
163,873 to 60,110 bytes after resolution.

| Sweep | Workers | Sweep wall | Summed training CPU | Summed worker CPU |
| --- | ---: | ---: | ---: | ---: |
| credit | 3 | 175.26 s | 229.63 s | 349.12 s |
| state | 3 | 57.21 s | 62.27 s | 95.67 s |
| routing | 3 | 98.34 s | 140.79 s | 199.31 s |
| combined | 2 | 49.49 s | 58.02 s | 79.03 s |
| body-routing | 3 | 80.35 s | 100.27 s | 141.22 s |
| depth | 3 | 65.46 s | 89.24 s | 138.24 s |
| confirmation | 3 | 249.32 s | 362.00 s | 530.32 s |
| combined-confirmation | 3 | 80.79 s | 102.22 s | 142.86 s |
| supermajority | 3 | 176.96 s | 237.79 s | 355.42 s |
| supermajority-confirmation | 3 | 134.45 s | 177.94 s | 267.74 s |

| Seed-42 model | Examples/s wall | Forward | Output | Backward | Table evidence | Route alternatives | Routing evidence | Optimizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shallow-consensus` | 2,731 | 1.23 s | 0.67 s | 6.50 s | 1.91 s | — | — | 1.94 s |
| `shallow-majority` | 2,430 | 1.23 s | 0.67 s | 8.14 s | 1.94 s | — | — | 2.01 s |
| `shallow-supermajority` | 2,468 | 1.24 s | 0.68 s | 8.19 s | 1.94 s | — | — | 2.20 s |
| `deep-supermajority` | 1,884 | 1.77 s | 0.63 s | 11.78 s | 2.58 s | — | — | 2.75 s |
| `xor-supermajority` | 1,060 | 2.85 s | 0.67 s | 19.21 s | 5.29 s | — | — | 4.86 s |
| `all4-adaptive` | 1,294 | 1.69 s | 0.64 s | 8.96 s | 2.35 s | 7.53 s | 2.37 s | 4.38 s |
| `body4-frozen` | 2,364 | 1.77 s | 0.69 s | 7.36 s | 2.19 s | — | — | 3.10 s |
| `body4-adaptive-majority` | 1,759 | 1.58 s | 0.61 s | 7.53 s | 1.93 s | 5.32 s | 1.99 s | 4.05 s |
| `body4-adaptive-supermajority` | 1,889 | 1.45 s | 0.55 s | 7.36 s | 1.73 s | 5.08 s | 1.91 s | 3.67 s |

The per-stage figures show CPU seconds. Run archives also account for
evaluation, read-only probes, input preparation, and the cost of
supporting routing measurements. Earlier archive keys call all
backward propagation `backward_consensus`, even when the configured
merge is majority or supermajority.

## J. Hypothesis assessment

| Hypothesis | Assessment | Observation |
| --- | --- | --- |
| H8.1 Generalized credit | Empirically supported for local credit recovery | Majority improved exact-direction agreement and recovered previously lost wishes on the sampled states. More accurate wishes did not consistently improve learning at H=32. The 2:1 merge recovered some useful endpoints within majority's failure cases in the accumulating body. |
| H8.2 Computational efficiency | Empirically supported for practical packed operation | Both multiplicity-aware rules completed independent CPU epochs through the wide reference. Packed counting requires a small number of live planes per local merge. Additional work was substantial in XOR and offered no predictive gain there. |
| H8.3 Computational accessibility | Empirically supported for accumulation with a final-stage head | Four-stage fixed-body accumulation improved mean validation from 26.71% to 87.07% with the same number of trainable table bits. Direct all-state head access was worse, and the body gains included shorter routes. |
| H8.4 Dependency learning | Empirically supported in the all-state head comparison | Adaptive selectors improved all three paired starts in that context. They reduced the endpoint in the seed-42 layered control and produced a much smaller mean gain at higher CPU cost in the stronger body. |
| H8.5 Adaptive composition | Contradicted as a predictive advantage over the simpler tested combinations | Routing helped the accumulating majority body, and the 2:1 combined model reached 87.03%. Fixed-route consensus reached 87.07% at much lower cost, and adaptive consensus reached 87.70%. The interaction did not establish a new overall advantage. |
| H8.6 Architectural scalability | Unresolved for increasing useful computational depth | Body accumulation kept an eight-stage layout trainable where the matched layered network collapsed. Selected depths and final accuracy did not establish increasingly useful long chains or a scaling trend. |

## K. Minimal supported methodology

Keep consensus and fixed-routing body accumulation with a
final-stage head as the strongest simple method established for
deeper layouts. Its four-stage model averaged 87.07% with
26,624 adjustable bits and 17.69 s of training CPU. Keep
the narrow two-layer LUT-5 as the lower-cost reference at
85.12%. The earlier wide shallow models still provide a stronger
accuracy reference at a larger budget.

Adaptive routing is supported when the permitted readout is the
weaker all-state arrangement. Its smaller gain under the
final-stage head did not justify making route learning a default.
The 2:1 rule is a useful ablation of conflict tolerance and
reduced majority's failure in the accumulating body. Consensus
remains the simpler choice given the measured accuracy and cost.
A focused next investigation could distinguish reuse of an earlier
learned feature from the raw-input paths that shorten the composed
body. That distinction remains open under uniform operand sampling.

## L. Reproduction and limitations

Run from the `step08-research` checkout. Python 3.11 or newer is required.
NumPy is an optional preprocessing aid; all execution, backward
merging and training use packed Python integers.

```sh
python -m pip install '.[mnist]'
python -c 'from lrp.mnist import load_mnist; load_mnist(download=True, include_test=False)'
python -m unittest discover -s tests -v
python -m experiments.step08_credit_benchmark --output artifacts/step08-credit-kernel.json.gz

python -m experiments.step08_composition --condition shallow-majority --condition xor-majority \
  --condition all4-adaptive-majority --condition all4-frozen-majority \
  --workers 1 --train-limit 1025 --validation-limit 256 \
  --models-dir artifacts/step08-pilot --output artifacts/step08-pilot.json.gz

python -m experiments.step08_composition --stage credit --workers 3 \
  --models-dir artifacts/step08-credit --output artifacts/step08-credit.json.gz
python -m experiments.step08_composition --stage state --workers 3 \
  --models-dir artifacts/step08-state --output artifacts/step08-state.json.gz
python -m experiments.step08_composition --stage routing --workers 3 \
  --models-dir artifacts/step08-routing --output artifacts/step08-routing.json.gz
```

```sh
python -m experiments.step08_composition --condition all4-frozen-majority \
  --condition all4-adaptive-majority --workers 2 --models-dir artifacts/step08-combined \
  --output artifacts/step08-combined.json.gz
python -m experiments.step08_composition --condition body4-frozen --condition body4-adaptive \
  --condition body4-frozen-majority --condition body4-adaptive-majority --workers 3 \
  --models-dir artifacts/step08-body-routing --output artifacts/step08-body-routing.json.gz
python -m experiments.step08_composition --condition layered8-fixed --condition body8-fixed \
  --condition all8-fixed --workers 3 --models-dir artifacts/step08-depth \
  --output artifacts/step08-depth.json.gz

python -m experiments.step08_composition --workers 3 --seed 43 --seed 44 \
  --condition shallow-consensus --condition shallow-majority \
  --condition deep-consensus --condition deep-majority \
  --condition body4-frozen --condition body4-adaptive \
  --condition all4-frozen --condition all4-adaptive \
  --models-dir artifacts/step08-confirmation --output artifacts/step08-confirmation.json.gz
python -m experiments.step08_composition --workers 3 --seed 43 --seed 44 \
  --condition body4-frozen-majority --condition body4-adaptive-majority \
  --models-dir artifacts/step08-combined-confirmation \
  --output artifacts/step08-combined-confirmation.json.gz

python -m experiments.step08_credit_benchmark --supermajority \
  --frozen-models artifacts/step08-credit/*-42.json \
  --output artifacts/step08-credit-kernel-supermajority.json.gz
python -m experiments.step08_composition --stage supermajority --workers 3 \
  --models-dir artifacts/step08-supermajority --output artifacts/step08-supermajority.json.gz
python -m experiments.step08_composition --workers 3 --seed 43 --seed 44 \
  --condition shallow-supermajority --condition deep-supermajority \
  --condition body4-frozen-supermajority --condition body4-adaptive-supermajority \
  --models-dir artifacts/step08-supermajority-confirmation \
  --output artifacts/step08-supermajority-confirmation.json.gz

python -m experiments.step08_inference \
  --model experiments/results/step08-models/all4-adaptive-42.json \
  --resolved artifacts/step08-all4-resolved.json --output artifacts/step08-all4-inference.json.gz
python -m experiments.step08_inference \
  --model experiments/results/step08-models/body4-adaptive-majority-42.json \
  --resolved artifacts/step08-body4-resolved.json --output artifacts/step08-body4-inference.json.gz
python -m experiments.step08_inference \
  --model experiments/results/step08-models/body4-adaptive-supermajority-42.json \
  --resolved artifacts/step08-body4-supermajority-resolved.json \
  --output artifacts/step08-inference-supermajority.json.gz
```

Paired confirmation conditions were fixed after the seed-42 panels.
The additional seeds vary the circuit while preserving split and
training order. The full runs fit one epoch only. The eight-stage
and wide majority comparisons were single-seed tests. Tested candidate
banks have two operands per enabled port. The campaign omitted
larger banks, routing-only body/head ablations, additional data-order
seeds, and adaptive routing at eight stages. None of those omissions
was compensated for by retuning H. The read-only intervention samples
bound the evidence about causal feature reuse to the inspected
signals and examples.

Credit and probes (archive path `experiments/results/step08-credit.json.gz`) ·
Fixed accumulation (archive path `experiments/results/step08-state.json.gz`) ·
Routing (archive path `experiments/results/step08-routing.json.gz`) ·
Combined all-state (archive path `experiments/results/step08-combined.json.gz`) ·
Body routing and interaction (archive path `experiments/results/step08-body-routing.json.gz`) ·
Depth (archive path `experiments/results/step08-depth.json.gz`) ·
Confirmation (archive path `experiments/results/step08-confirmation.json.gz`) ·
Combined confirmation (archive path `experiments/results/step08-combined-confirmation.json.gz`) ·
Inference equivalence (archive path `experiments/results/step08-inference.json.gz`) ·
Combined model inference (archive path `experiments/results/step08-inference-combined.json.gz`) ·
Adaptive 2:1 model inference (archive path `experiments/results/step08-inference-supermajority.json.gz`) ·
Packed kernel (archive path `experiments/results/step08-credit-kernel.json.gz`) ·
Three-way frozen probes and kernel (archive path `experiments/results/step08-credit-kernel-supermajority.json.gz`) ·
Supermajority crossover (archive path `experiments/results/step08-supermajority.json.gz`) ·
Supermajority confirmation (archive path `experiments/results/step08-supermajority-confirmation.json.gz`) ·
Saved executables (archive path `experiments/results/step08-models/README.md`)
