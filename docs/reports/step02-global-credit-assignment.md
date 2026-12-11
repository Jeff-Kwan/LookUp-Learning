# Step 2 Global Credit Assignment

Exact reverse credit matched all individual intervention cost masks on the
tested trees. Joint targets removed the AND and XOR coordination barriers in
the diagnostic programs. A separate diagnostic showed that zero-loss activation
targets can require a function of inputs unavailable to the LUT being fitted.

## Implementation

Individual and inverse credit in `lrp/credit.py` expose packed interventions,
individual cost masks and preferences, a tree reverse traversal, and nearest
inverse lookup. Joint credit in `lrp/joint.py` exposes bounded enumeration
and factorized tree inference for a mutually non-ancestral cut.
Parameter learning in `lrp/learning.py` exposes frozen-trace fitting,
immutable table replacement, and exact one- and two-LUT neighborhood search.
All use Step 1's signal indexing, packed bit order, LUT execution, and local
fitter. The package inventory in `lrp/README.md` lists the interfaces in
`step05-research`. [Historical checkout guide](README.md#historical-checkout)

## Individual credit

For an active cell signal with one downstream consumer, forcing that signal
changes only the input slots carrying it. Any other child of the consumer
remains at its forward value, since its path is disjoint from the intervention.
The parent LUT therefore gives the exact replacement value at the consumer.
Selecting the corresponding downstream cost for that value gives the child's
cost. At the output the two costs are the observed target and its masked
complement. Induction from this base proves the reverse rule for the supported
tree. Repeated references within a consumer are substituted together, and
external inputs remain fixed even when reused.

Reconvergent XOR demonstrates the topology limit. With input column
`0b10` and target `0b11`, the two cost masks for forcing the common
ancestor were `0b11` and `0b11`. The individual cost masks for either
branch alone were `0b01` and `0b10`. Changing both branches together
cancels the sensitivity detected on either branch. Reverse and inverse
propagation reject active cell signals with distinct downstream consumers.

The tests cross-checked packed interventions against an independent scalar
trace on a DAG and compared all reverse masks on all 256 LUT tables and 60
random tree conditions. They covered repeated routes, skip connections,
unused cells, constant and identity paths, and partial masks. Unused cells
have equal intervention costs. Reverse credit returns the active cell masks.

For a tree with `C` cells, the reference oracle executes the other `C-1`
cells twice per queried cell. Requesting all cells therefore costs
`2*C*(C-1)` packed LUT evaluations. The implemented reverse algorithm uses
one forward pass and two forced evaluations per active nonroot cell. In a
fully active tree the total is `3*C-2`. These give quadratic and linear
packed work respectively at fixed batch size and arity.

| Cells | Oracle LUTs | Reverse LUTs | Oracle ms | Reverse ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1 | 0.020 | 0.023 |
| 4 | 24 | 10 | 0.173 | 0.068 |
| 13 | 312 | 37 | 1.371 | 0.230 |
| 40 | 3,120 | 118 | 15.398 | 0.687 |
| 121 | 29,040 | 361 | 146.548 | 1.195 |

All 358 cost masks agreed across the five sizes. At 121 cells the estimated
packed Boolean work was 666,724 operations for intervention and 9,241
for reverse. Traced peak Python allocations were about 34.4 and 38.0 kB,
respectively. These measurements use three wall-clock repetitions at 128
examples with 55 observed. Allocation tracking was a separate run. The
operation estimates count packed complements, conjunctions, disjunctions,
and output masks. They omit scalar loop and validation work.

## Joint and inverse credit

The enumerator tries `2^k` assignments under an explicit assignment budget
(default 256). Each assignment takes one packed downstream replay and is scored
independently for each observed example. The optimum minimizes prediction loss,
then the number of changed cut bits. Enumeration breaks ties by assignment
index and retains all error masks. Inactive cut members keep their original
values under the distance criterion.

The factorized method treats each affected downstream LUT as a deterministic
relation. For each feasible output bit, it minimizes the sum of conditional
child distances over compatible input configurations. These sums are exact
when the affected child scopes are disjoint. At the root, an error costs
`k+1`, larger than the maximum cut distance. Backtracking the minimizing local
choices recovers one coherent cut assignment. Fixed boundary inputs use the
forward trace, and repeated slots share one variable. A cut-dependent
reconvergence is rejected. Enumeration and factorized inference agreed on
each optimized objective and tie count tested, including every downstream LUT
table and 20 randomized trees with five cuts per tree. Equal-cost assignments
can differ because the methods use different deterministic tie rules.

Nearest inverse lookup selects one compatible input pattern per target, scoring
distinct mutable signals and holding external bits fixed. Its greedy choices
can differ from cut-wide optima in deeper graphs. It retains a cell's target
for fitting if no input configuration works. It leaves upstream signals
unsupervised for that request. Seeded ambiguity resolution is available.

| Diagnostic, eight observed rows | Independent loss | Joint loss | Joint flips | Rows tied at optimum |
| --- | ---: | ---: | ---: | ---: |
| AND | 8 | 0 | 16 | 0 |
| XOR | 8 | 0 | 8 | 8 |
| Majority | 8 | 0 | 16 | 8 |
| Multiplexer | 0 | 0 | 8 | 0 |
| Constant zero, desired one | 8 | 8 | 0 | 0 |

Independent targets here are imposed simultaneously, keeping the current bit
when it receives no preference. In AND and majority none of the 24 cut
example-state pairs had informative independent credit. XOR had 16
informative pairs and proposed two flips per row, so the error remained.
Inverse and factorized targets attained the joint diagnostic objective in
all five cases. Across 16 seeded random, partially observed downstream
programs, total regret was 46 for independent, 1 for inverse, and 0 for
factorized targets. Regret sums row-wise differences in
`(k+1) * prediction_error + changed_cut_bits`. The same runs had 117, 12,
and 0 unsupervised cut pairs, respectively. In the single inverse-regret
case, both methods achieved zero loss, while inverse lookup changed four
cut bits and the joint optimum changed three.

## Parameter realizability

For a single movable table, its upstream input patterns remain fixed.
The two downstream Hamming costs for an example differ by at most one,
so minimizing the preference errors for each LUT entry is equivalent to
minimizing global loss over that table. This justifies exact greedy
single-LUT optimization with individual credit. When several tables move,
both the downstream context and the upstream patterns can change.

In the contradictory-label case a hidden LUT can observe only `x0`, while
the requested output is `x1`. Joint intervention attained zero downstream
loss. All four supervised pairs fell into conflicting local patterns.
The minimum local fitting error, end-to-end candidate loss, and exact
hidden-LUT optimum were all 2. The fitted LUT retained every entry.

With the downstream gate frozen, inverse and joint proposals achieved the
full two-LUT parameter optimum in the AND and XOR traps. The improvement
ratio `eta` divides the candidate's reduction from initial loss by the
exact oracle's available reduction over the same tables. Independent proposals
had `eta = 0` in both. A separate fixed-readout case had initial loss 10 and
exact neighborhood optimum 2. The independent proposal changed ten table
entries across two cells and raised loss to 11, giving `eta = -0.125`.
The inverse and joint proposals each reached loss 8, giving `eta = 0.25`.
For the constant gate, available improvement was zero, so the ratio was
undefined.

A frozen-trace regression shows that two simultaneous fits can each have
zero local target error while the overall prediction remains wrong.
Recomputing the trace between proposals solved that case. Local fit errors
measure agreement on the original trace, so neither their sum nor exact
activation regret measures the resulting program error.

For four-bit parity, exhaustive search over the hidden and output tables
evaluated 65,536 configurations and reached zero loss. Enumerating the hidden
table and fitting the readout exactly reached the same optimum after 256
explicit configurations. Routing and all parameters outside the named
neighborhood are held fixed in each oracle.

## Learning protocol

The study used paired independent uniform LUT initializations and the same
targets, routing, trainable cells, policy, and readout schedule across methods
within each configuration. The two diagnostic traps started with zero
hidden tables and a fixed downstream gate. Matched-cut nine-bit parity
kept the parity readout fixed and trained all three hidden LUTs. In the
readout-refit conditions the output table was initially random, then fit to
observed labels at initialization and after every candidate. In the free
nine-bit parity condition all four tables were unknown and trainable, with no
analytical refit. Structured methods cycle through non-ancestral cuts from
output toward input. The random and greedy baselines propose changes over the
same trainable set. Greedy chooses the best individual exact LUT fit under the
current context before any common readout refit.

The baseline comparison includes whole-program random restarts within the
allowed table set, random one-entry mutations, random whole-LUT replacement,
and greedy exact single-LUT optimization. The primary policy accepts
nonincreasing training loss, including neutral changes. The trap and matched
parity configurations also test unconditional simultaneous updates and
sequential refitting that recomputes credit between cells. Both raw proposal
loss and post-refit candidate loss are recorded before acceptance.

The pilot used up to three initializations per selected task. The main study
used 100 initializations per primary condition, one hand-authored start per
trap, and 20 for each depth, partial-observation, and no-refit probe. The
primary endpoint caps were 12 proposals or sweeps and 1,200 work units,
reported separately. The work proxy counts eight units per packed LUT
evaluation, one per counted popcount, and one per inverse pattern check. It
adds factor pattern checks and scalar joint popcounts divided by observed
rows and rounded up. Candidate work counts
include rejected proposals and restarts. This proxy is a coarse operation
count and excludes Python overhead and some assignment bookkeeping. CPU and
wall timings complement it.

All enumerations use complete Boolean domains within the Step 1 limit.
The two partial-observation tasks use deterministic 75/25 masks. Model
selection, stopping, and all updates use the training mask. A harness test
complements every held-out label and verifies identical update traces,
budgets, and training endpoints across all eight methods. Held-out loss
is evaluated for the selected training checkpoint. Random teachers were
selected to ensure every external input is essential on the full domain.
Teacher parameters supply the frozen readout in matched-cut fixtures.

## Learning outcomes

The primary study completed 7,232 learning runs and 26 paired oracle
diagnostics. The table gives the percentage of starts reaching zero
training loss within 1,200 work units. Each listed condition had 100 starts.

| Condition | Independent | Inverse | Joint | Relational | Greedy | Restarts | Entry mutation | LUT replacement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four-bit parity | 94 | 93 | 76 | 76 | 94 | 13 | 89 | 14 |
| Nested AND/OR | 42 | 18 | 18 | 18 | 42 | 94 | 87 | 97 |
| Multiplexer composition | 30 | 10 | 5 | 5 | 30 | 23 | 71 | 30 |
| Random four-input teacher | 32 | 19 | 19 | 19 | 32 | 93 | 84 | 96 |
| Nine-bit parity, fixed readout | 83 | 0 | 0 | 0 | 83 | 0 | 4 | 0 |
| Nine-bit parity, refit readout | 73 | 0 | 0 | 0 | 73 | 0 | 0 | 0 |
| Random nine-input teacher, refit readout | 34 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |

The matched-cut parity learning curves below show mean best Hamming loss
across the 100 starts after the specified number of updates. The loss has
512 possible errors per trial. A stopped run carries its best value forward.
Joint enumeration and inverse lookup had identical curves here.

| Method | Start | 1 | 2 | 4 | 8 | 12 | Best at 1,200 work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 255.72 | 128.96 | 43.52 | 43.52 | 43.52 | 43.52 | 43.52 |
| Greedy | 255.72 | 224.16 | 156.80 | 43.52 | 43.52 | 43.52 | 43.52 |
| Inverse or joint | 255.72 | 245.68 | 245.68 | 245.68 | 245.68 | 245.68 | 245.68 |
| Relational | 255.72 | 245.56 | 245.56 | 245.56 | 245.56 | 245.56 | 245.56 |
| Restarts | 255.72 | 252.20 | 249.36 | 244.92 | 239.68 | 236.72 | 223.80 |
| Entry mutation | 255.72 | 253.08 | 251.04 | 248.64 | 240.04 | 229.64 | 139.36 |
| LUT replacement | 255.72 | 252.08 | 250.56 | 247.68 | 242.84 | 239.96 | 215.56 |

At 300 and 600 work units, mean best loss was 128.96 and 43.52 for
independent, 243.88 and 156.80 for greedy, and 242.84 and 216.56 for entry
mutation. The stored curves also track first attainment of zero loss and
of loss at most one sixteenth of the observed batch.

Among successful fixed-readout parity runs, independent and greedy updates
reached zero after a median of one and three sweeps, respectively. Median
CPU time per complete trial was 0.41 ms for independent, 1.09 ms for greedy,
8.78 ms for inverse, 31.67 ms for joint enumeration, and 253.33 ms for the
scalar relational implementation. The corresponding wall times were 0.41,
1.09, 8.79, 31.97, and 254.13 ms. Timings cover the run needed to collect
both endpoints and include early termination on zero loss. They do not
measure equal amounts of work. Relational inference's scalar per-row
implementation is a major cost on these small cuts.

Sequential joint and relational proposals raised the fixed-readout parity
success count from zero to 83/100, the same count as independent. On the
XOR trap, independent updates reached loss zero with sequential recomputation
and stayed at loss 8 when applied simultaneously. In the random-nine
refit condition, three of independent's 60 multi-cell proposals increased
raw loss by 60 errors in total before refitting. The accepted independent
trajectory counted 826 proposals, including 726 neutral proposals and
zero rejections after refitting. Measured pre-refit proposal loss exposes
interference that an accepted training curve can conceal.

In the no-refit nine-bit parity probe, independent reached zero in 13/20
starts under either endpoint. Greedy reached zero in 13/20 by sweep and
10/20 by work. All other methods reached zero in 0/20. In the depth-three
and depth-four probes, independent mean losses at the work cutoff were 3.30
of 128 and 39.10 of 512, from initial means 23.50 and 48.70. Joint,
relational, and inverse mean losses remained at the initial values in both
probes. The depth probes change teacher functions and domain size together,
so they cannot isolate depth effects.

For the partial nine-input teacher, mean held-out losses at the work cutoff
were 11.35/128 for independent, 18.20 for greedy, 28.60 for relational,
29.15 for restarts, 29.95 for entry mutation, 30.90 for joint enumeration,
33.90 for inverse, and 36.80 for LUT replacement. On partial four-bit parity,
entry mutation averaged 0.15/4 held-out errors and independent averaged
0.90/4. These are fixed-split diagnostics from 20 starts.


The second random nine-input teacher, drawn from seed 2045 on the same
architecture, produced zero exact solutions across all eight methods in the
20-start supplement. From mean initial loss 187.80/512, mean best work-cutoff
losses were 119.60 for joint and relational, 126.20 for independent and
greedy, 130.00 for restarts, 132.80 for entry mutation, 137.20 for inverse,
and 153.60 for LUT replacement. The work-limited ranking reversed between
independent and exact joint methods on the two nine-input teachers.

## Failure analysis

The AND and XOR traps isolate missing or conflicting independent activation
credit. The broader experiment isolates a different failure. On
`random9_partial`, seed 20262000, independent and joint choices could both
intervene to zero output loss. Independent changed 256 cut bits versus the
joint minimum of 142. Its real fit changed seven table entries across three
cells and achieved training loss 10 after common readout refitting. Exact
joint, relational, and inverse fits changed one table entry and each reached
117. The exact joint assignment supervised all 1,152 possible cut pairs
and incurred 135 unavoidable local errors. Independent supervised 641 pairs
and incurred 167 local errors. These local totals have different supervision
denominators, and neither total predicts the end-to-end gain in this case.

The fixed-cut parity optimizer gives another indication of a plateau:
inverse and joint methods generated 1,147 neutral proposals out of 1,200.
Their per-example distance objective favors changing one of several
interchangeable inputs to repair each erroneous row. A local deterministic
LUT then has to reconcile those choices across every row sharing its input
pattern. The observed plateaus and conflicting labels support investigating
this mismatch. The study did not distinguish all effects of tie selection,
sparsity, and realizability, or prove that longer search cannot leave the
observed plateaus.

## Hypothesis assessment

| Hypothesis | Assessment |
| --- | --- |
| H1 Compositional credit | Mathematically established for the supported active trees and empirically verified bit for bit. Reconvergent XOR defeats independent path reasoning. |
| H2 Coordinated credit | Empirically supported on the AND, XOR, and majority interventions. Coherent joint targets can clear these barriers. |
| H3 Realizable credit | Empirically supported in some matched parameter neighborhoods. The correspondence between exact activation optima and useful LUT updates is contradicted by the unrealizable-label diagnostic and the nine-input learning runs. |
| H4 Computational accessibility | Empirically supported on parity and the first random nine-input teacher for independent credit. The nested AND/OR, multiplexer, and alternate-teacher results leave a general efficiency advantage unresolved. |

## Next experiment

Keep reverse individual credit as the efficient baseline and factorized
inference as a joint activation reference. The smallest follow-up is to
freeze the readout in a two-hidden-LUT program whose hidden cells repeat
input patterns across examples. Compare nearest targets, sparse individual
targets, and joint targets constrained to give identical labels whenever a
cell's local input pattern repeats. Use the same initializations and the
65,536-configuration parameter oracle. Measure objective regret, local
contradictions, end-to-end gain, and exact-neighborhood improvement ratio.
This isolates whether tying labels across examples explains the observed
activation-to-parameter gap before adding deeper programs.

## Reproduction

Use the following commands from the `step05-research` checkout. Execution and experiments
use the Python standard library. All 54 tests passed on CPython 3.12.3 and
3.14.7, including all 30 Step 1 tests. The experiments ran with CPython
3.14.7 on an AMD EPYC 7B13 under Linux x86_64. The stored primary,
pilot, and alternate learning runs took 155.16, 5.00, and 6.04 seconds
of wall time. Timings vary with host load. Replaying the pilot reproduced all non-timing fields.

```sh
python -m unittest discover -s tests -v
python -m experiments.step02_credit --output experiments/results/step02-credit.json
python -m experiments.step02_learning --pilot --trials 3 --sweeps 12 --work-budget 1200 --output experiments/results/step02-learning-pilot.json.gz
python -m experiments.step02_learning --trials 100 --sweeps 12 --work-budget 1200 --output experiments/results/step02-learning.json.gz
python -m experiments.step02_learning --task random9_alt --trials 20 --sweeps 12 --work-budget 1200 --output experiments/results/step02-learning-alternative.json.gz
```

Credit diagnostics use seed 5832 and randomized tree tests use 5831.
Learning start seeds begin at 20262000, with search seed equal to start
seed plus 271828. Random teacher seeds are 2041–2045 and the observation
split seed is 6803. The [machine-readable outputs](../../experiments/results/README.md)
retain the task configurations, per-sweep curves, parameter diagnostics, and
work counters. The exact parameter oracle is bounded to two tables, so the
larger cuts have activation regret but no measured neighborhood improvement
ratio. Results use a small fixed teacher set and one mask per partial task.
