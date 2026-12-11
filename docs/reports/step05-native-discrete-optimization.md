# Step 5 Native Discrete Optimization

## Implementation and guarantees

Step 5 keeps the fixed Boolean DAG, packed evaluation, and packed-consensus
backward pass. It changes the output loss, the acceptance policy, and the
timing of executable LUT flips. The main objective comparisons use flat
majority decoding on the same population. The Step 4 majority-tree path is
retained as a regression control.

For K odd, hard output loss is one error when fewer than Q = (K+1)/2 votes
are correct. The integer margin objective sums `max(0, M - correct_votes)`
over observed examples and logical outputs. The tested thresholds are Q,
the ceiling of 3K/4, and K, deduplicated when they coincide. The last
threshold is ordinary per-vote population loss. At K = 1 all margins agree
with Hamming loss. Raw integer objectives drive training. Cross-objective
comparisons use decoded Hamming loss.

A member is pivotal for hard loss when the other votes have exactly
Q−1 correct answers. For margin loss it receives the target on rows
where the other votes have fewer than M correct answers. With total
correct count c, that is the union of rows where c < M and rows
where c = M and the member is currently correct. Observation masking
is applied before these requests enter consensus. This produces the
exact downstream loss difference for a single member. The existing
DAG propagation remains approximate at reconvergence.

The optimizer keeps immutable executable tables and one nonnegative
integer pressure per trainable entry. It adds signed opposing evidence
to pressure and clamps it at zero. Once the threshold is reached,
it flips that entry and resets its pressure. All evidence, flips, and
pressure proposals use the same frozen state. With H = 1, opposing
integer evidence either triggers an immediate flip or leaves zero
pressure, reproducing sign-based fitting. Guarded rejection discards
both proposed tables and proposed pressure. Unconditional updates commit
both. A repeat requires identical executable tables, pressure, and
schedule position. The forward evaluator only reads the Boolean program.

The runners distinguish the current state, the best objective state,
and the best decoded training-error state. Each selector breaks metric
ties using the other training metric, then retains the earliest state. A saved
checkpoint never feeds back into an unconditional trajectory. Held-out
scores are reported for the states chosen by training information.
An optimized objective of zero terminates a run. Decoded zero under a
positive margin objective remains a reported event.

## Study design and controls

The Stage A comparison crosses immediate fitting under hard, minimal
margin, robust margin, and full agreement with guarded and unconditional
updates. Stage B compares immediate fitting with three batch-relative
inertia thresholds under hard and graded loss. Confirmation uses
separate starts and two additional reconvergent teachers generated
from seeds 50511 and 50512. The fixed routes admit a common embedding.
Teachers were selected for two distinct outputs up to complement,
output-one fractions in [1/8, 7/8], nine essential inputs, and actual
functional influence from both forks of the reconvergent subgraph.
Both streams qualified on their first draw. The output-one counts
were [392, 384] and [256, 64] out of 512. The learner receives
labels and fixed student topology without teacher tables.

The capacity sweep retains fixed targets, frozen routing within each
condition, and flat decoding. It compares one or more selected integer
optimizers against immediate hard consensus while varying K. The
study also compares against narrow and selected wide search controls.
All structured learning uses the entire fixed observation batch.
Perturbation replay and cross-scoring are measured separately from
the training CPU budgets.

The brief's related work motivates the questions about logic networks,
binary optimization inertia, and Boolean-domain training. The loss
and pressure rules above are the LRP mechanisms evaluated here.
[Deep Differentiable Logic Gate Networks](https://arxiv.org/abs/2210.08277),
[Latent Weights Do Not Exist](https://arxiv.org/abs/1906.02107),
[BOLD](https://arxiv.org/abs/2405.16339).

## Frozen-state cross-scoring

The diagnostic rebuilt flat readouts over the archived Step 4 body tables
and routes. Each candidate started from the same frozen body state and
used immediate global fitting. The diagnostic evaluated every candidate
under all four objectives. It used 95 distinct per-run states across 110 snapshot records from parity,
reconvergent sharing, and addition at K = 9 and 27. Of these, 36 were
initial states. The other snapshots include post-update and final states.
Hard-loss deltas refer to the reconstructed flat readout.

| Proposal objective | Direct credit, initial states | Direct credit, all states | Mean Boolean damage, all states | Strict own-objective improvements |
| --- | ---: | ---: | ---: | ---: |
| Hard | 22.66% | 20.35% | 38.97% | 58/95 |
| Minimal margin | 60.85% | 50.48% | 60.55% | 9/95 |
| Robust margin | 98.42% | 93.50% | 40.56% | 84/95 |
| Population | 100.00% | 100.00% | 34.32% | 87/95 |

The minimal margin supplied more direct credit yet proposed the
largest whole-program changes and improved its own objective on
only 5/36 initial states. Robust and population supervision improved
their own objectives in 28/36 and 30/36, respectively. All those
initial improvements would also pass a hard-loss guard. Across
the 95 replayed states, the hard guard would reject just one improving
minimal proposal, three improving robust proposals, and one improving
population proposal. For example, one K = 9 parity snapshot's
robust proposal reduced robust loss by 9 and population loss by 235,
while increasing decoded Hamming loss by 13. These counterfactuals
show both an objective-gating effect and a direction-quality effect.
A larger set of requests by itself can yield worse proposals.

In the 34 frozen states where hard consensus itself proposed a
hard-loss increase, robust margin supplied a candidate that improved
both hard and robust loss in 28 cases. Population supervision
improved both hard and population loss in 31. Minimal margin
did so in two. The successful alternative proposals in this
subset would pass the hard guard unchanged. Thus many Step 4
rejections reflected the proposal supplied by hard credit, even
though acceptance itself also matters along multistep trajectories.

## Objective and acceptance comparison

Stage A used 30 paired starts per configuration and 660 runs in total.
The following entries are mean best decoded training errors within
100 ms and the number of exact decoded solutions in parentheses.
The parity and reconvergent tasks have 512 and 1,024 observed logical
bits respectively. Every row uses K = 9, flat decoding, and immediate
fitting.

| Objective | Parity guarded | Parity unconditional | Reconvergent guarded | Reconvergent unconditional |
| --- | ---: | ---: | ---: | ---: |
| Hard | 241.23 (0) | 116.90 (3) | 371.53 (0) | 249.13 (0) |
| Minimal margin | 255.63 (0) | 252.03 (0) | 508.40 (0) | 279.73 (0) |
| Robust margin | 218.80 (3) | 99.60 (18) | 247.33 (2) | 19.47 (22) |
| Population | 98.73 (14) | 27.90 (20) | 205.53 (2) | 107.20 (5) |

The reconvergent robust unconditional arm visited zero decoded error
in 30/30 starts within 100 updates, with 26 reaching zero robust
objective. At the 100 ms checkpoint, 22 had visited decoded zero,
18 currently had zero decoded error, and 10 currently had zero
robust loss. Mean current decoded error there was 62.93 compared
with mean best visited 19.47. Four of the 30 trajectories ultimately
terminated on a cycle. Unconditional hard fit improved mean best
loss relative to guarded hard fit, while its 100 ms mean current
error of 368.33 was close to the guarded 371.53. These are distinct
benefits in accessibility and stability. Between the two policies and
objectives, the paired 100 ms comparison of robust unconditional with
guarded hard improved decoded error by 27.66 percentage points on
parity (95% paired bootstrap interval 19.19–35.77) and 34.38 on
the reconvergent teacher (31.32–37.38). Intervals resample initializations
within each teacher, using 4,000 draws and seed 50514. Reconvergent
robust unconditional accepted 278 objective increases in all. It
recorded 60 new decoded bests after a strictly earlier worsening,
counting recovery events rather than trajectories.

For the Step 4 parity tree regression, all 60 guarded runs across
K = 1 and 27 reproduced their archived initial losses, proposal
records (121 comparable updates), and terminal results. On the K = 27
tree, unconditional hard updates reached 29/30 exact solutions by
100 updates and 22/30 by 100 ms, against zero for the guard.
Mean best error was 4.27/512 by updates and 28.70 by 100 ms, versus
235.43 under the guard. On the same replicated body with flat
decoding, hard unconditional reached no exact solution at K = 27
and had mean best error 207.03/512 within 100 ms. At K = 1, both
tree policies visited the same 16 exact solutions, and unconditional
had worse mean current loss. This is a large width-by-policy effect
on one fixed target and hierarchy. It does not transfer to flat
majority on that target.

## Integer inertia

Stage B crossed hard, minimal, and robust loss with both policies
and four thresholds on ten paired starts of each development task.
All development rows had 512 observed examples. Thus H = 32, 128,
and 512 implement weak, moderate, and strong inertia. The table
reports mean best decoded error by 100 ms for the unconditional policy.

| H | Hard parity | Robust parity | Hard reconvergent | Robust reconvergent |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 127.50 | 100.40 | 256.00 | 0.00 |
| 32 | 118.90 | 0.10 | 127.00 | 5.80 |
| 128 | 204.70 | 126.80 | 289.80 | 85.40 |
| 512 | 247.80 | 229.70 | 418.20 | 263.80 |

Weak pressure rescued the guarded robust reconvergent arm from
244.40 to 29.20 errors in 100 ms. The analogous unconditional
arm was already at zero with immediate fitting for these starts,
so weak pressure reduced volatility at a slight cost in its best
100 ms score. Stronger thresholds produced smaller updates and
slower progress in the measured budgets. In unconditional robust
parity, the means at update 100 were 100.40, 0, 8.30, and 176.30
for H = 1, 32, 128, and 512, respectively. The middle two cases
show why an update-limited endpoint and a CPU-limited endpoint
need separate interpretation.

Under unconditional robust loss the reconvergent updates that
changed a LUT averaged 72.07 flips and 199.09 changed predictions
with H = 1. At H = 32 they averaged 9.00 flips and 51.47 changed
predictions. At H = 128 those means were 3.23 and 26.01. The median
interval between flips of the same entry rose from one update to
three and then 17. H = 32 had 94 quiet pressure-only updates out
of 272, and H = 128 had 402 out of 771. In robust parity, H = 32
first flipped between updates two and six. The median first flip was at update
three, and the 2,648 one-update reversals seen with parity H = 1
fell to zero with H = 32. H = 512 first flipped
between updates 26 and 86. These traces distinguish delayed,
still-learning states from complete-state fixed points. Weak
inertia can separate flip timing usefully, while strong inertia
can spend much of the budget waiting.

Minimal margin gives a complementary example. On the same
reconvergent development starts, H = 32 lowered the 100 ms mean
from 252.00 to 14.60 under unconditional updates and from 522.40
to 82.40 under the guard. For unguarded updates that flipped entries,
mean decoded changes fell from 754.85 to 119.81 bits.
Thus some apparently poor immediate credit became productive
when applied in smaller temporal increments.

Selection for confirmation minimized mean normalized best decoded
loss at the completed 100 ms checkpoints across development starts.
It selected one immediate variant and one nontrivial inertia
variant, both robust unconditional. The selected inertia threshold
is the weak batch-relative setting. Neither selection nor stopping
used held-out labels.

## Effective smoothness at matched states

The development landscape replay used three paired K = 9 reconvergent
starts and states at initialization, updates 1 and 5, and the end.
Single flips were sampled from frozen executable states, so pressure
did not enter the forward perturbation. On the identical three initial
bodies, mean single-flip functional damage was 1.44%, or 1.66%
conditional on a nonzero effect. The first robust global proposal
changed 55.08% of logical predictions with immediate fitting and
26.30% with H = 32. H = 128 made no first-step executable change.
The corresponding mean absolute population-score changes were
21.04%, 10.81%, and zero.

At update 5, the sampled robust H = 32 proposals changed 4.10% of
logical predictions on average versus 44.79% for H = 1. The
three H = 32 interactions there, in units of the full observed
bit count, were 0, −0.018, and +0.088. The H = 1 values were
+0.547, +2.219, and +0.094. The interaction can exceed one because
it subtracts the sum of separate entry effects. The probes used
up to 160 constituent flips. At initialization, 98.52% of entry
patterns had fewer than 128 observed visits, so even unanimous
credit could not flip them from zero pressure at H = 128. H = 32's smaller updates coincide
with improvement, yet the three immediate runs achieved lower
final decoded loss (0 versus 5.33). Lower update damage alone
cannot establish a superior learner.

## Confirmation and competitive search

Stage C used 20 previously unused paired starts per condition on the
two new reconvergent teachers, the adder, and the partial-observation
task. Values are mean best decoded training errors within 100 ms,
with exact-decoding counts out of 20 in parentheses. The structured
columns use K = 9 flat decoding. The entry baseline uses K = 1 and
the fast packed hard scorer.

| Task | Guarded hard | Unconditional robust H=1 | Unconditional robust weak | Narrow entry mutation |
| --- | ---: | ---: | ---: | ---: |
| New reconvergent A, 1,024 bits | 198.20 (0) | 17.90 (6) | 11.20 (1) | 1.20 (17) |
| New reconvergent B, 1,024 bits | 152.80 (0) | 132.30 (0) | 5.60 (12) | 18.50 (14) |
| Four-bit adder, 1,280 bits | 363.20 (0) | 21.40 (17) | 0.00 (20) | 0.00 (20) |
| Shared partial, 192 bits | 43.70 (0) | 6.05 (19) | 0.00 (20) | 0.00 (20) |

Weak inertia improved mean decoded loss over immediate fitting on
all four confirmation tasks at 100 ms. Its improvement was modest
and uncertain for teacher A (paired 95% interval −0.38 to +2.01
percentage points), but larger for teacher B (+10.79 to +13.82).
For A, weak inertia had fewer exact best-visited outcomes but
lower mean current error (11.30 versus 101.20). For B, weak
inertia had mean current error 6.30 versus 257.80. The weak
variant therefore improved stability in these comparisons.
Teacher B's weak mean beat narrow entry mutation within 100 ms,
while entry mutation produced more exact solutions. At 10 ms,
narrow entry mutation led the selected structured method on the
two new teachers and adder. Narrow whole-LUT replacements, restarts,
and layer-wise consensus were also measured. They did not displace
the narrow entry baseline at 100 ms on these four tasks.

On the partial task, the selected best decoded states had mean
held-out error 14.70/64 for guarded hard, 1.75/64 for immediate
robust, and 0/64 for weak robust. Narrow entry mutation and narrow
layer-wise consensus also reached zero held-out error in this
condition. The weak robust setting required H = 6 for this task's
96 training examples. These are results on the fixed Step 4 split.

## Fixed-target capacity and ensemble controls

The capacity sweep used twelve paired starts on the original shared
reconvergent target. All primary rows below use its interconnected
body above K = 1 and the same flat decoding at every K. Values are
mean best decoded errors out of 1,024 within 100 ms. I and W refer
to weak robust unconditional versus guarded hard and to weak
robust widening versus its own K = 1 condition, respectively.
The values for I and W are percentage points of logical error.

| K | Guarded hard | Robust unconditional H=1 | Robust unconditional H=32 | I | W |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 296.00 | 240.00 | 42.67 | +24.74 | 0.00 |
| 3 | 273.67 | 93.33 | 68.50 | +20.04 | −2.52 |
| 9 | 378.33 | 13.33 | 4.67 | +36.49 | +3.71 |
| 27 | 402.33 | 53.33 | 11.83 | +38.13 | +3.01 |
| 81 | 479.50 | 153.33 | 128.83 | +34.24 | −8.41 |

Improvement over the guarded baseline increased at moderate
width. That comparison alone would hide the worse absolute loss
at K = 81. For weak inertia, the paired interval on W was
−0.91 to +10.42 percentage points at K = 9 and −12.55 to
−2.18 at K = 81 (4,000 paired bootstrap draws, seed 50513).
For immediate robust, K = 9 improved over its own narrow
configuration by 22.14 points (11.59–32.68). Thus width had a
stronger measured effect with the immediate robust variant,
while inertia made the narrow reference much stronger.

Independent copies with weak robust learning achieved means
26.67, 1.33, 5.67, and 130.67 at K = 3, 9, 27, and 81.
Their moderate-width means were lower than the interconnected
values. The offline ensemble control grouped the
narrow runs without selecting members by their scores, and
decoded each group with flat majority. It used a supplementary
30-start narrow archive per condition, including the original
twelve starts. Eight of ten three-member weak ensembles reached
zero, as did all three nine-member weak ensembles. The mean
summed training CPU was 7.19 ms at K = 3 and 21.32 ms at K = 9,
plus forward scoring and decoding. Those small groups establish an
ensemble alternative on the measured target and do not estimate
its reliability across teachers.

A separate landscape replay used two paired starts for the
interconnected K = 9, 27, and 81 bodies. Initial conditional
single-entry damage fell from 2.10% at K = 9 to 1.10% and 0.74%
at the higher widths. At K = 81, switching from immediate to
weak robust reduced the initialized proposal's fraction of changed
entries from 42.81% to 4.89%, while decoded damage fell from
46.78% to 39.65%. Collective changes remained substantial even
at the lowest measured single-entry sensitivity.

The longer probe used three new starts, a 1,000-update limit,
and a 1 s CPU checkpoint. At K = 81 (405 trainable LUTs),
interconnected weak robust reached zero decoded and zero robust
loss in all three starts by one second, with medians of 11
updates and 390 ms. Immediate robust had mean best error 24/1,024
and two decoded-zero visits; all three hit the guard with
positive optimized loss. Guarded hard averaged 496.67.
Narrow entry mutation solved all three within 100 ms and took
a median of about 11 ms, while narrow restarts averaged 286.67
at one second. The wide result demonstrates accessible exact
solutions, with a substantial CPU cost relative to narrow entry
search. Flat output scoring and mask construction accounted for
a median of 42% of weak K = 81 training CPU in the long probe.
The few 10 ms endpoints whose initialization exceeded
the budget are marked unavailable in the archive.

## Hypothesis assessment and next experiment

| Hypothesis | Assessment |
| --- | --- |
| H5.1 Objective granularity | Supported in the tested cases for robust and population loss. Minimal margin supplied broader credit but often deteriorated under immediate fitting. |
| H5.2 Nonmonotonic optimization | Supported. The parity tree and reconvergent robust trajectories passed through objective increases and found configurations unavailable to the guard. Some unconditional paths remained cyclic or lost a previously perfect decoded state. |
| H5.3 Evidence-dependent plasticity | Supported for weak inertia on several tasks. Flip intervals spread out, proposal damage fell, and both learning and confirmation improved. Strong inertia often spent the available CPU budget accumulating pressure. |
| H5.4 Sustained learning | Supported in selected trajectories. Pressure-only steps led to later flips, and unconditional learning continued after worsening. Positive-loss fixed points, cycles, and budget limits remained. |
| H5.5 Exploitable overparameterization | Supported at moderate width on the fixed reconvergent target for immediate robust, with weaker evidence for weak robust. The high-width CPU result and independent ensemble control leave a general interconnected width advantage unresolved. |
| H5.6 Computational usefulness | Task-specific. Weak robust beat narrow entry mutation on mean error for one confirmation teacher, lost on the other, and tied on the adder and shared partial task. Narrow entry mutation was much faster on the wide one-second probe. |

Objective choice, acceptance, and update timing each mattered in
controlled comparisons. The cross-scoring showed that a different
objective can produce a better Boolean proposal from the same trace,
while minimal margin with inertia showed that an immediate failure can
mask useful evidence. These cases leave insufficient evidence to call
the backward mechanism itself the dominant limitation. The measured
limits are task-dependent complete-state cycles, rare-entry pressure
waiting, and the cost of wide vote scoring and repeated fitting.

The smallest next experiment is to profile and reduce the cost of
the exact vote scoring and mask construction on the same archived
K = 9 and K = 27 states, preserving bit-for-bit trajectories.
Then repeat the CPU comparison against separately trained narrow
ensembles and narrow entry search across the two confirmation
teachers. This tests whether the wide short-budget deficit persists
after accounting for implementation cost, while preserving the
objective and optimizer.

## Reproduction

Run from the `step05-research` checkout. The measurements used CPython 3.14.7
on an AMD EPYC 7B13 under Linux x86_64. All 122 tests passed on
CPython 3.12.3 and 3.14.7, including the original 100. New tests
cover exhaustive scalar vote credit, pressure persistence and
reset, immediate fitting equivalence, frozen proposals, transactional
rejection, complete-state cycles, and held-out isolation.

The seven training archives contain 2,572 runs. Pilot, A, B, C,
capacity, narrow ensemble-member, and long wall times were
8.88, 59.59, 108.19, 106.66, 55.05, 0.64, and 11.02 seconds,
respectively. The cross-score and landscape replays cost 3.45,
20.83, and 15.19 diagnostic CPU seconds for cross-scoring, Stage B
landscape, and capacity landscape respectively. They were excluded
from optimizer timing. Seeded replays reproduced non-timing
trajectory fields, and the audit checked acceptance and checkpoint
selection from raw records. Capture conditions and outputs are
indexed in the [results README](../../experiments/results/README.md).

The base initialization seeds were 20264000 for pilot/A/B,
20265500 for confirmation, 20266000 for capacity and ensemble
members, and 20267000 for the long probe. Routing seed was 4041
and the search offset was 271828. Landscape sampling used 50513.
Every condition keeps the measured labels fixed. Stage C, capacity,
and the long probe read the saved B selection before training.
CPU checkpoint values and the time-based development ranking
can vary across hosts.

```sh
python -m unittest discover -s tests -v

results=experiments/results
dev="$results/step05-learning-b.json.gz"
python -m experiments.step05_learning --preset pilot --trials 5 --max-updates 30 --cpu-budgets 0.01 0.1 --cpu-guard 0.25 --output "$results/step05-learning-pilot.json.gz"
python -m experiments.step05_learning --preset a --trials 30 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 0.4 --output "$results/step05-learning-a.json.gz"
python -m experiments.step05_learning --preset b --trials 10 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 0.4 --output "$dev"
python -m experiments.step05_learning --preset c --selection "$dev" --trials 20 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 0.3 --output "$results/step05-learning-c.json.gz"
python -m experiments.step05_learning --preset capacity --selection "$dev" --trials 12 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 0.35 --output "$results/step05-learning-capacity.json.gz"
python -m experiments.step05_learning --preset narrow --selection "$dev" --trials 30 --max-updates 100 --cpu-budgets 0.01 0.1 --cpu-guard 0.35 --output "$results/step05-learning-narrow.json.gz"
python -m experiments.step05_learning --preset long --selection "$dev" --trials 3 --max-updates 1000 --cpu-budgets 0.01 0.1 1.0 --cpu-guard 1.2 --output "$results/step05-learning-long.json.gz"
python -m experiments.step05_controls --learning "$results/step05-learning-narrow.json.gz" --output "$results/step05-ensembles.json"

python -m experiments.step05_diagnostics cross-score --input "$results/step04-learning.json.gz" --output "$results/step05-cross-scoring.json.gz" --task parity9_free --task shared_reconvergent --task adder4 --factor 9 --factor 27
python -m experiments.step05_diagnostics landscape --input "$dev" --output "$results/step05-landscape-b.json.gz" --task shared_reconvergent --factor 9 --objective hard --objective minimal --objective robust --policy unconditional --threshold 1 --threshold 32 --threshold 128 --seeds-per-condition 3 --flip-budget 32 --pairs-per-group 2 --influence-budget 12 --global-entry-limit 160
python -m experiments.step05_diagnostics landscape --input "$results/step05-learning-capacity.json.gz" --output "$results/step05-landscape-capacity.json.gz" --task shared_reconvergent --family interconnected --factor 9 --factor 27 --factor 81 --objective robust --policy unconditional --threshold 1 --threshold 32 --checkpoints 0 5 final --seeds-per-condition 2 --flip-budget 24 --pairs-per-group 2 --influence-budget 8 --global-entry-limit 64
```

The full 30-start sample was used in Stage A. Stage B, confirmation,
and capacity used 10, 20, and 12 starts respectively to keep the
CPU-budgeted comparisons tractable. Some immediate unconditional
conditions were clipped by the CPU guard before the update cap.
Capacity replication used one task and one routing seed, and the
long probe used three starts. The study omitted full width sweeps
on both new teachers, widths above K = 81, and exhaustive global
interactions on large proposals.
