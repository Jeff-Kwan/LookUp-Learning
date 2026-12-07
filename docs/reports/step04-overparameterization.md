# Step 4 Overparameterization and Discrete Effective Smoothness

## Implementation

The experiment holds each teacher and dataset fixed and expands only the
student. The primary learner is Step 3 packed consensus with one complete
frozen training trace, one backward pass, and one simultaneous proposal
over every trainable LUT. It accepts nonincreasing training-objective loss,
including ties. A repeated table configuration at the same schedule
position terminates a deterministic trajectory. Logical and objective
losses are recorded separately.

The [expansion implementation](../../lrp/overparameterization.py) builds
either independent copies or a seeded permutation of source copies for each
role-to-role edge. Repeated slots share a mapped source within a consumer.
The primary readout is a fixed ternary tree of majority LUTs. Consensus
propagates through it using ordinary LUT sensitivities. Flat majority uses
exact pivotal output masks with the same backward pass in the body. The
population objective uses repeated targets with the existing multi-output
supervision. It rewards every correct vote even when the decoded majority
is unchanged.

The [training runner](../../experiments/step04_learning.py) records update
and process-CPU checkpoints and keeps the pre-acceptance candidate.
[Landscape diagnostics](../../experiments/step04_perturbations.py) replay
saved states and count functional damage, loss interactions, and population
score effects outside training timing. [Architecture and ensemble controls](../../experiments/step04_controls.py)
check teacher embeddings and measure connectivity independently.

## Representational guarantees

For each base role, assign its teacher LUT to all copies. Induction over
topological order then gives the teacher signal at every copy, because
all permutation-selected predecessors agree. A majority tree or flat
majority decodes that shared bit, and every vote has zero error under
population supervision. This argument holds for unseen inputs as well
as the measured examples. Embedding checks run in the harness before
training. Learner initialization samples each body LUT independently.
The readout is fixed and remains outside the trainable set.

At K = 1, the majority tree has no extra cells and the expanded graph has
the base routing. For a base with N trainable roles and m outputs, the
strict comparison gives KN trainable LUTs and m(K−1)/2 fixed readout
LUTs at the tested powers of three. The replicated body keeps its depth.
The tree readout adds log base 3 of K layers. This is a coupled difference
in width and aggregation depth, so the flat control is needed to
distinguish their effects. A hierarchical majority can disagree with a
flat majority on the same vote vector.

With independent copies, population loss decomposes into member losses.
The backward requests for each member match those from its own narrow
task. Global acceptance still checks the sum across copies, which can
permit some member losses to rise if others decline. The separately
trained ensemble control gives each narrow learner its own acceptance.

## Architecture and readout controls

All 30 strict tree architectures reproduced every teacher output at every
replica and at the logical readout, with every body LUT structurally active.
At K = 81 the parity, reconvergent, and adder bodies contain 324, 405,
and 648 trainable LUTs, respectively. Their fixed readouts add 40, 80,
and 200 LUTs. Measured full-batch sizes are 512, 512, and 256. The shared
partial control uses the same 128 examples across widths, with 96 for
training and 32 held out.

Before aggregation, the independent reconvergent family has K disconnected
five-cell body components when shared external inputs are excluded. With the
chosen interconnected routing, K = 9 has one 45-cell component and K = 81
has one 405-cell component. Permutations on parity keep K four-cell
components, and the adder retains K seven-cell components plus K
isolated sum cells. The latter two lifts admit replica relabelings
equivalent to independent copies. They serve as capacity controls,
while the reconvergent task tests actual interconnection.

An initial-readout control holds body tables and routes fixed and changes
only the readout in four paired starts of the reconvergent teacher. The
table shows the mean fraction of observed member-output positions with
informative credit in the interconnected family, and mean decoded
disagreements between the two readouts out of 1,024 logical bits.

| K | Tree informative vote fraction | Flat informative vote fraction | Decoded disagreements |
| ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 1.0000 | 0 |
| 3 | 0.5192 | 0.5192 | 0 |
| 9 | 0.2539 | 0.2745 | 107 |
| 27 | 0.1211 | 0.1494 | 196.5 |
| 81 | 0.0626 | 0.0919 | 264 |

Both hard readouts dilute direct member credit as the population grows in
this control. Flat majority retains more pivotal members at K = 81, and
the actual logical predictions often differ from the tree readout.

## Experimental protocol

The primary sweep used K = 1, 3, 9, 27, and 81 with 30 starts per
condition, all three fixed teachers, and both families above K = 1.
Families use the same initialization table bytes at matched K. Widths
use the same trial seeds, while role-major table draws need not align
each role-copy coordinate across K. The permutation seed is 4041.
Layer-wise controls use the same nonincreasing acceptance policy and
recompute the trace between cuts. Flat and population controls are
restricted to K = 9. Random entry mutation, whole-LUT replacement,
and restarts use the same task and CPU cutoff at K = 1 and at selected
wide configurations. Updates to the structured learner always use the
entire fixed observed batch.

The learner records objective, logical and population errors, changed
entries and cells, corrected and spoiled predictions, rejected loss
increases, and per-depth informative entry counts. CPU checkpoints
include initialization, scoring, credit, fitting and logical decoding.
External aggregation time is tracked separately. Population-score
changes and perturbation replays are measured after training and
excluded from the optimizer's per-run CPU timing. Terminal
deterministic trajectories carry forward to later update checkpoints.
Narrow ensemble members are grouped by seed without selection, and their
training CPU is summed separately from evaluation.

## Learning results

The primary study completed 2,070 runs across 69 conditions. The table
reports mean best logical training errors by update 100. The possible
error counts are 512 for parity, 1,024 for the reconvergent teacher,
and 1,280 for the adder. Values above K = 1 are shown in independent
then interconnected order. Each mean uses 30 starts.

| K | Nine-bit parity | Reconvergent shared outputs | Four-bit adder |
| ---: | ---: | ---: | ---: |
| 1 | 121.33 | 336.60 | 239.97 |
| 3 | 177.07 / 151.43 | 320.07 / 353.40 | 167.50 / 241.73 |
| 9 | 205.10 / 198.80 | 310.13 / 361.13 | 206.87 / 187.80 |
| 27 | 235.87 / 235.43 | 326.80 / 344.20 | 196.57 / 189.43 |
| 81 | 239.23 / 235.43 | 331.20 / 344.20 | 175.40 / 190.30 |

Exact successes at K = 1 were 16, 8, and 10 of 30. Above K = 1,
parity reached zero in at most 10 starts per condition, reconvergent
shared in at most two, and the adder in only one. Every global hard-tree
trajectory at K = 81 stopped at a nonzero fixed point. At that width
the interconnected distributions had medians 247, 334, and 179 and
ranges 74–262, 272–444, and 99–382, respectively. Narrow medians
were 0, 470, and 324. Widening can trade away the zero-loss tail while
improving typical loss on the adder and shrinking seed variation.
For K = 81 interconnected minus narrow, paired bootstrap 95%
intervals in logical error percentage points were +13.79 to +31.02
for parity, −6.97 to +9.06 for shared outputs, and −9.28 to +1.87
for the adder. These intervals resample starts within one teacher
per task, so they do not quantify variation across teachers.

For the shared teacher, the mean accepted logical error trajectory at
K = 1 was 515.47 initially, 437.93 after one update, and 336.60 by ten.
At interconnected K = 81, the corresponding means were 504.13,
420.60, and 344.20. The K = 81 parity run showed slower progress
(256.20 to 249.33 to 235.43 versus 257.60 to 243.47 to 121.33).
The wide adder showed some benefit after the first move (639.97 to
384.83 to 190.30 versus 625.93 to 341.57 to 239.97). These different
trajectories separate changes after initialization from starting loss.

At 10 ms none of the six K = 81 global conditions had completed a
first proposal. At 100 ms the interconnected K = 81 means were
235.70, 345.87, and 249.77, compared with 121.33, 336.60, and
239.97 for narrow global consensus. Median CPU time for K = 81
versus K = 1 was 29.57 versus 0.46 ms on parity, 82.43 versus
0.60 ms on the shared task, and 132.69 versus 1.13 ms on the adder.
Narrow entry mutation reached means of **0.00, 4.27, and 0.00**
within 100 ms. Narrow whole-LUT replacement and restarts also
received the same time allowance. The corresponding narrow
restart means were 218.00, 333.00, and 390.37. A wide global
condition can beat this restart control without beating the best
simple narrow search.

Within 100 ms on the shared partial task, mean held-out loss out
of 64 was 12.43 for the narrow model, 6.20 for independent K = 9,
and 6.47 for interconnected K = 9. Mean training loss out of 192
was 35.83, 16.87, and 18.07, respectively. Exact training solutions
fell from 18/30 to 9/30 for either wide condition. This is evidence
for a narrow, task-specific mean generalization benefit.

The 15-run extension included the interconnected K = 243 adder with
1,944 trainable and 605 fixed LUTs. Its three starts reduced mean loss
from 602 to 196/1,280 within one second, from 498 at 100 ms. They
took a median of seven updates and 436 ms and all ended at nonzero fixed
points. The extended independent shared K = 81 mean was 275.33 at one
second versus 328.00 from the three paired narrow global starts and
308.67 from the narrow restart control. Interconnected K = 81 reached
366.67. This is actual training at more than one thousand LUTs.
The 10 ms endpoint at K = 243 was incomplete for two starts because
initialization alone exceeded it.

## Global versus layer-wise learning

The reconvergent teacher with interconnected K = 9 reached mean
loss 26.07/1,024 using layer-wise updates at both update 100 and
100 ms. Global updates reached 361.13. At K = 81 the layer-wise
mean was 28.33 by 100 updates and 155.80 by 100 ms, versus 344.20
and 345.87 for global. The narrow global-to-layer gap was 226.20
errors by update 100, while K = 9 and K = 81 gaps were 335.06 and
315.87. Parity also had a larger gap at K = 81 than at K = 1.
The adder gap narrowed by update 100, although both wide schedules
still had worse 100 ms loss than narrow layer-wise training. The
gap therefore provides little evidence that width generally fixes
simultaneous interference.

A separate ten-update, five-start probe disabled loss acceptance while
keeping the proposal rule fixed. Four of five parity K = 27 starts
worsened on their first proposal. Their mean best error anywhere
on the unconditional trajectory was 69.60/512, versus 244.60 for
the guarded runs. The unconditional probe uses its best visited
state as a diagnostic, and does not establish a stable learning
rule. It shows that immediate rejection can hide later improvement.

## Aggregation and independent-ensemble comparison

The next table gives mean best decoded logical error at K = 9 with
interconnected routes. A population objective can reach zero decoded
error with some votes still wrong.

| Task | Hard tree | Hard flat | Population objective, flat decoding | Final vote-error percent in same order |
| --- | ---: | ---: | ---: | ---: |
| Parity | 198.80 | 241.23 | 98.73 | 47.70 / 48.88 / 34.51 |
| Reconvergent shared | 361.13 | 371.53 | 205.53 | 44.45 / 43.18 / 28.17 |
| Adder | 187.80 | 341.40 | 83.70 | 35.60 / 34.73 / 18.38 |

Hard flat majority did not rescue these K = 9 comparisons.
Population supervision improved decoded loss on all three tasks,
and independent copies matched or beat the interconnected
population results on parity (87.03) and the reconvergent teacher
(156.47). No population run reached zero error on every vote.
The lower decoded loss therefore reflects the changed objective
and cannot establish a width advantage for the hard Boolean loss.
On interconnected shared K = 9, median external aggregation time
per complete run was 13.21 ms for flat and 11.17 ms for population.
The tree's aggregation executes inside the packed LUT engine.

The disjoint, unselected ensembles of nine separately trained narrow
models averaged 0.00 parity errors, 162.00 shared errors, and
105.33 adder errors across three ensembles per task. Their
mean summed training CPU was 3.79, 6.38, and 10.84 ms, respectively,
plus decoding and forward evaluation. These retrospective
controls use separate acceptance per narrow model and three
independent seed groups. They show that benefits of aggregation
can occur without interconnected training, even though they do
not provide a broad statistical comparison.

## Landscape and utilization

The landscape replay produced 504 checkpoint rows from three paired
starts per full-consensus condition. It measured initialization, the
state after proposal 1, update 5, and the
terminal state. Terminal aliases reused the same measurement. There
were 380 unique computations, 62,410 diagnostic forward evaluations,
and 70.05 seconds of diagnostic CPU. Single flips were exhaustive
for up to 64 entries and depth-stratified above that. Functional
damage is decoded Hamming distance divided by all measured output
bits. Loss changes and interactions are normalized by observed
logical bits. Cell-level influence complements a cell's packed column
and checks whether any decoded output changes.

For the reconvergent hard-tree teacher, the table shows percent
of logical bits changed by an initial single flip. The mean
including zeros and the conditional nonzero mean both fell with K.
The K = 1 row is common to both families.

| K | Mean damage independent / interconnected | Conditional damage independent / interconnected | Zero-effect flips independent / interconnected |
| ---: | ---: | ---: | ---: |
| 1 | 5.729 / 5.729 | 5.729 / 5.729 | 0.00% / 0.00% |
| 3 | 2.587 / 2.875 | 2.638 / 2.919 | 2.08% / 1.56% |
| 9 | 1.474 / 1.328 | 1.617 / 1.500 | 8.85% / 11.46% |
| 27 | 0.713 / 0.771 | 1.019 / 1.012 | 29.69% / 23.96% |
| 81 | 0.385 / 0.410 | 0.672 / 0.693 | 42.71% / 41.15% |

At interconnected K = 81, mean damage fell to 0.237% at the
terminal state, conditional damage to 0.547%, and the average
90th percentile to 0.716%. At that state 56.25% of sampled
entry flips had zero logical effect, but 65 of 72 sampled cell
interventions still changed the function. The mean fraction of
constant body signals was 0.91%, and the mean duplicate fraction was
5.43%. About 91.44% of all trainable cells received some informative
credit, while only 40.16% of table entries had nonzero aggregate
evidence. Thus inactivity contributes to the apparent smoothness,
and reduced conditional damage demonstrates smaller functional
effects even among changes that remain visible.

The same-LUT pair interactions were zero in the sampled strata.
On the shared-body-path stratum, narrow initialized states showed
four positive and ten negative interactions among 18 pairs, with a
mean signed interaction of −0.38 percentage points and a mean
absolute interaction of 0.66. At interconnected K = 81 all 18
sampled pairs in that stratum had zero logical interaction.
Strata overlap and pair samples are small. The raw data retain
their signed interactions and path classifications.

Whole updates behave differently. In the main reconvergent comparison,
the first proposal changed 42.86% of measured logical outputs at
K = 1 and 46.32% at interconnected K = 81. Parity rose from
30.42% to 47.81%. The adder fell from 42.32% to 41.17%.
In the exact constituent-flip comparison, the three first
global proposals at reconvergent interconnected K = 9 had
signed interactions of +0.818, +1.168, and +0.631 times the
observed bit count. Narrow values were +0.398, +0.277, and −0.063.
An interaction may exceed one because its counterfactual constituent
loss changes are summed. This diagnostic is capped at 160 flips
per proposal. For wide proposals exceeding the cap, the replay
measures actual joint damage and realized loss, with no exact
constituent sum. The replay computed 174 unique exact global
interactions within the flip cap. In ordinary reconvergent training,
mean harm per rejected proposal fell from 11.55% to 3.16% of labels
between narrow and interconnected K = 81. Rejection counts were
20 of 67 and 30 of 116 proposals, respectively. Less severe rejected
steps therefore coexisted with persistent rejection and larger
first-proposal functional changes.

A reconvergent K = 81 initial entry flip changed the normalized
population score by about 0.00068 on average in absolute value;
the mean absolute change per proposed full update was still about
0.061–0.085 in the three replayed initial states. Vote agreement
was near 50% and the mean normalized margin was 9.38% at
initialization and 13.30% at the terminal state. These observations
describe the measured populations and do not assume independent
perturbations. The score and boundary-crossing distributions are
stored alongside the decoded loss measurements.

## Hypothesis assessment and failure analysis

| Hypothesis | Assessment |
| --- | --- |
| H4.1 Programmable overparameterization | Mixed. Representability was preserved, and some moderate widths improved mean and held-out error. Parity degraded with width, exact solutions fell on all three main teachers, and there was no general win for interconnected capacity. |
| H4.2 Discrete effective smoothness | Supported for single-entry functional effects, including nonzero effects. The selected whole-update measurements contradict an inference that smaller flips guarantee smaller or less destructive collective updates. |
| H4.3 Global update scalability | Unresolved as a general claim. Global updates learned at 1,944 trainable LUTs, but width did not reliably close the layer-wise gap and all K = 81 global hard runs plateaued above zero. |
| H4.4 Optimization accessibility | Contradicted for escaping nonzero deterministic plateaus in the tested wide hard conditions. Useful early updates and informative cells were still present. |
| H4.5 Computational advantage | Contradicted against time-matched narrow entry mutation for the tested main targets. Some wider conditions beat narrow global consensus or random restarts in selected budgets. |

The evidence points to a combination of sparse pivotal readout
positions, collectives whose effects are far larger than an
individual change, and rejection that makes further identical
updates impossible. At larger widths the median run used more CPU
and often accepted useful early updates. The failure is the short
productive trajectory and nonzero terminal plateau, rather than
wholesale functional disconnection. Flat majority retained more
initial credit but performed worse at K = 9, so initial pivotal
coverage alone does not explain trainability.

## Recommendation

Keep the packed consensus learner and the fixed-teacher setup.
Wider computation softened individual perturbations and sometimes
improved mean loss, but it did not make the existing global hard-loss
rule consistently more effective. The next experiment should use
paired K = 9 and K = 27 snapshots of the reconvergent teacher.
From each frozen state, generate a hard-majority proposal and a
population-supervised proposal. Cross-score those same proposals
under both objectives before applying either. Compare pivotal coverage,
isolated entry effects, and whether hard-loss acceptance rejects
a proposal with useful score changes. Keep the independent architecture
and narrow entry mutation as controls. This separates the available
credit from the acceptance bottleneck without changing the learner.

## Reproduction

Run from the project root. All 100 tests passed on CPython 3.12.3 and 3.14.7, including the
80 existing Step 1–3 tests. Measurements used CPython 3.14.7
on an AMD EPYC 7B13 under Linux x86_64. Primary training took
116.56 CPU seconds and 118.68 wall seconds. The five-start pilot
took 2.63 seconds wall and the three-start extension took 6.38.
Start seeds run from 20264000 through 20264029, with search offset
271828. Routing uses 4041, and perturbation sampling uses 40511.
The paired intervals use 4,000 bootstrap resamples of the 30
seed-paired differences with seed 40412. Artifacts are listed
in the [results index](../../experiments/results/README.md).

```sh
python -m unittest discover -s tests -v
python -m experiments.step04_learning --preset pilot --trials 5 --max-updates 25 --cpu-budgets 0.01 --cpu-guard 0.3 --output experiments/results/step04-learning-pilot.json.gz
python -m experiments.step04_learning --preset main --trials 30 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 1.0 --output experiments/results/step04-learning.json.gz
python -m experiments.step04_learning --preset extended --trials 3 --max-updates 250 --cpu-budgets 0.01 0.1 1.0 --cpu-guard 1.2 --output experiments/results/step04-learning-extended.json.gz
python -m experiments.step04_controls --learning experiments/results/step04-learning.json.gz --unconditional --output experiments/results/step04-controls.json
python -m experiments.step04_perturbations --input experiments/results/step04-learning.json.gz --output experiments/results/step04-perturbations.json.gz --seeds-per-condition 3 --pairs-per-group 6 --global-entry-limit 160 --checkpoints 0 1 5 final
```

All archived acceptance decisions and endpoint minima were checked
against the raw traces. Three population-condition runs were
replayed with matching deterministic outcomes apart from timings.
This study used one fixed teacher per task and one permutation seed.
The main aggregation comparison was restricted to K = 9, and the
held-out comparison used one split of the shared task. The scale
extension used three starts and stopped at K = 243. Training
at 8,192 LUTs, larger sampled domains, and an exhaustive interaction
oracle for wide proposals were outside this experiment.
