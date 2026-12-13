# Step 3 General DAG Learning

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

The signed and packed consensus backward passes both support shared cell
outputs, reconvergence, and multiple supervised outputs. The intervention
oracle shows errors in both directions at reconvergence. On 30 small random
DAG diagnostics, both approximate rules improved actual loss in a majority of
their first simultaneous proposals, and consensus had fewer worsening
proposals.

## Implementation and guarantees

Signed and consensus credit in `lrp/dag_credit.py` consume a frozen
forward trace and return credit for every signal. Supervision can use one
shared observation mask or one mask per declared output. A signal declared
as an output can also receive credit from downstream consumers. Repeated
references within one consumer are forced together. Signed credit adds
integer contributions and retains their magnitudes. Consensus ORs the
positive and negative requests separately and removes intersections once
all consumers have contributed. Both rules leave unsupervised rows at zero.

For an individual output on an active tree, forcing a child cell substitutes its
value in just one consumer. The exact signed difference at the child is
the consumer's signed difference times its local Boolean sensitivity.
Induction from direct supervision gives signed magnitudes of 0 or 1 and
the established preferences. Consensus has the same signs because a
tree cell receives a single downstream request per row. With several
outputs, signed accumulation is still exact when each individually
supervised output has a unique path from the intervened signal. Each
output's counterfactual difference then composes separately, and the
global objective sums those differences. Reconvergence within an output
invalidates that reasoning.

For each frozen pattern, weighted fitting in `lrp/dag_credit.py` chooses
one when the sum of signed evidence is positive and zero when it is
negative. Ties preserve the existing entry. This minimizes the local
linear surrogate because changing that one table entry from zero to one
changes the surrogate objective by the negative evidence sum. With unit
signed preferences this equals the original popcount fitter. With exact
counterfactual credit it also minimizes actual loss over a single movable
LUT, since that cell's input pattern depends only on fixed upstream tables.
A collection of these single-cell optima can interfere when installed
simultaneously.

The multi-output oracle in `lrp/dag_oracle.py` independently replays each
cell forced low and high, then accumulates the per-row masked difference
in errors over declared outputs. It uses the Step 2 intervention evaluator,
and costs two replays per queried cell. Tests also compare it with independent
scalar execution on random DAGs and compare one-LUT fits with all 256 table
configurations. The approximate backward passes do not call this oracle.

## Oracle diagnostics

The table shows each rule's per-example credit at the shared signal.
Each case has two examples with identical shared credit.

| Circuit | Exact | Signed | Consensus |
| --- | ---: | ---: | ---: |
| Three unanimous identity consumers | +3 | +3 | +1 |
| Two positive and one negative consumer | +1 | +1 | 0 |
| One positive and one negative consumer | 0 | 0 | 0 |
| Reconvergent XOR, shared state zero | 0 | +2 | +1 |
| Reconvergent AND, shared state zero | +1 | 0 | 0 |

In XOR the two branches change together and cancel. In AND either local
substitution alone has zero sensitivity. Forcing the shared signal changes
both inputs and solves the output. Full-program updates can separately modify
the output gate in these fixtures, so the shared-signal credits isolate the
intervention error more directly than the resulting full-program loss.

The 30 random circuits had 6, 9, or 12 cells, three declared outputs,
64 rows, and independent output masks. Metrics below exclude declared output
cells and rows without supervision from any output. Agreement in sign includes
zero-zero pairs. There were 3,866 oracle-nonzero pairs out of 9,728.

| Rule | Same sign and magnitude | Same direction | False credit | Missing credit | Opposite sign |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed | 7,283 | 8,187 | 1,070 | 317 | 154 |
| Consensus | 7,799 | 8,209 | 1,022 | 367 | 130 |

Among oracle-informative rows, signed preserved direction on 3,395 and
consensus on 3,369. Consensus discarded 518 mixed-sign signal-row requests
across these graphs, counting output, hidden, and external signals.
The largest signed magnitude in the randomly generated diagnostics was 26.
A contrived layered OR stress case produced signed credit
109,418,989,131,512,359,209 (3 to the power of 42), with exact and consensus
credit both 1. Python integers retain this path count without overflow.

For the random DAGs, mean loss before the simultaneous update was 48.70.
Signed fitting lowered this to 43.90, improving 20 and worsening nine of
the 30 candidates. Consensus reached 42.67, improving 26 and worsening
three. Even the exact per-cell oracle reached 43.07 after simultaneous
fitting, improving 24 and worsening five. Acceptance is omitted from this
diagnostic to expose interference.

## Backward execution costs

These are median CPU times over five backward-only calls on a frozen trace
at 1,024 packed examples. The diagnostic graphs use fixed layered routing,
random nonconstant LUT tables, two supervised outputs, and random targets.
The first layer has eight external sources. The active column is structural
and includes output cells. Timings and work counts for both 256 and 1,024
examples are in the diagnostic data (archive path `experiments/results/step03-diagnostics.json`).

| Width | Layers | Available | Active | Signed ms | Consensus ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 8 | 6 | 3.10 | 0.18 |
| 8 | 2 | 16 | 7 | 6.28 | 0.35 |
| 4 | 4 | 16 | 14 | 5.65 | 0.33 |
| 8 | 4 | 32 | 22 | 14.26 | 0.51 |
| 16 | 4 | 64 | 33 | 21.93 | 1.19 |
| 16 | 8 | 128 | 91 | 52.69 | 3.14 |
| 32 | 8 | 256 | 166 | 93.80 | 4.79 |
| 64 | 16 | 1,024 | 770 | 446.53 | 17.69 |

At the largest point both methods ran 4,458 packed LUT evaluations. They
differed in the representation of the propagated requests: consensus uses
packed mask algebra, while signed also walks affected examples and adds
integers. At that point signed used 457,431 integer credit additions, and
consensus discarded 5,886 mixed requests. Credit coverage was nonmonotone
across layers: signed coverage was 100% at supervised outputs, fell to
17.1% at layer 11, and rose to 56.8% at layer 1 as paths accumulated.
The maximum signed magnitude was 234. This one graph does not isolate
the effects of depth and fan-out. These timings isolate the backward mechanism. The training study
uses smaller graphs and accounts for initialization, fitting, and rescoring.

## Training design

The runner `experiments/step03_learning.py` compares signed and
consensus credit with layer-wise and full-program schedules. The same
frozen trace supplies every fit in one update. Layer-wise training cycles
through non-ancestral cuts from output toward input. The acceptance rule
admits candidate losses equal to or below the current training loss.
A deterministic run terminates when the table configuration and next
cut position repeat. This distinguishes a true repeat from one cut making
no changes while another may improve. Random baselines can escape a
repeated configuration, so they continue within budget.

All methods within a task use paired independently sampled LUT
initializations and the same trainable cells, topology, and examples.
The baselines are random entry mutation, random LUT replacement,
program restarts, and, on tractable graphs, greedy exact single-LUT fitting.
The exact simultaneous or cut-wise intervention learner is a small-graph
reference. The Step 2 regression tasks share the original analytical
readout schedule with every method. The free parity, multi-output, addition,
and random DAG tasks train all their tables with target labels only.

The main design uses 30 initializations per condition and compares outcomes
after 100 updates and after 10 ms of process CPU time. A run can continue
past either endpoint to record the other. The CPU endpoint includes
initialization and counts only completed proposals within the limit.
An additional guard bounds long individual trajectories. Raw scores,
proposal acceptance, and every update's CPU timestamp are retained. Counts
of forward and backward LUT evaluations, integer credit operations,
popcounts, table proposals, and candidate evaluations are separate;
they have no common conversion into a universal work unit.

The complete-domain layered experiment crosses widths 4 and 8 with hidden
depths 2 and 4. Each configuration uses a different routing and teacher
draw, so this is a preliminary comparison of matched teacher-student
complexity. The filtered teachers have balanced-enough and distinct output
bits by a fixed selection rule, with at least four essential inputs on
complete domains. The 4-by-2 unfiltered and filtered teachers share
routing and seed. The first unfiltered draw had a constant output, while
the first qualified draw was the third. The data include output balances,
essential inputs where available, repeated and constant hidden signals,
fan-out, and counts of available and structurally active cells. The 18-input
sampled task uses 256 supervised and 256 disjoint held-out inputs.

## Learning results

The primary study ran 4,770 trajectories across 18 tasks. All 10 ms CPU
endpoints were available. Three signed layer-wise runs on the largest
sampled task hit the 300 ms guard before 100 updates. Their provisional
update-budget losses are excluded from claims of a completed 100-update
comparison. Structured runs reaching zero or repeating a deterministic
state count as completed.

**Tree regression.** Against the saved Step 2 independent runs, the 240
paired signed and consensus layer runs matched initial loss, raw and
post-refit losses on every shared update, the acceptance decision, and
best loss by update 12. Exact success counts for each new rule were
26/30 on four-bit parity, 19/30 on nine-bit parity, 11/30 on nested
AND/OR, and 9/30 on the random four-input tree. Without readout refitting,
both layer rules solved 19/30 nine-bit parity starts within 100 updates
and consensus did so in 19/30 within 10 ms. Full consensus solved 17/30.
Random entry mutation was stronger at the 10 ms cutoff on these small
benchmarks, including mean loss 6.40 against consensus's 93.87 on free
nine-bit parity.

**Shared and arithmetic tasks.** The table gives exact solutions within
100 updates and within 10 ms, respectively, out of 30 starts in each
cell. All arithmetic masks cover the complete input domain. The shared
partial task uses 96 training and 32 held-out examples, each with two
outputs.

| Task | Signed layer | Consensus layer | Consensus full | Exact greedy | Entry mutation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared two-output | 29 / 29 | 29 / 29 | 26 / 26 | 29 / 29 | 25 / 30 |
| Reconvergent shared two-output | 13 / 0 | 15 / 15 | 10 / 10 | 21 / 4 | 3 / 19 |
| Shared two-output, partial | 28 / 28 | 28 / 28 | 25 / 25 | 30 / 30 | 26 / 30 |
| Half adder | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 |
| Full adder | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 |
| Two-bit ripple adder | 13 / 13 | 13 / 13 | 22 / 22 | 16 / 16 | 15 / 26 |
| Four-bit ripple adder | 7 / 1 | 7 / 7 | 13 / 13 | — | 0 / 2 |

Every exact layer-consensus solution on the three shared tasks used a
hidden signal that affected both outputs under intervention. This checks
functional reuse; it does not rely on matching teacher table bytes. In
the partial task the mean held-out loss was 2.13/64 for layer consensus
and 4.90/64 for full consensus. Exact greedy and entry mutation each
achieved zero mean held-out loss at the CPU cutoff. On reconvergent
shared training, exact simultaneous-per-cut intervention credit solved
15/30 by 100 updates, the same as consensus, with mean loss 101.33
versus consensus's 94.93. Its CPU endpoint solved 12/30. Exact greedy
had the best update-limited success count, but the entry mutation baseline
was stronger at the time limit.

**Layered DAGs.** Values are mean Hamming losses at 10 ms over 30 starts.
Each task has 768 supervised output bits. The last column is the lowest
mean among the three unguided search methods, with its identity shown.
No method solved any of these tasks exactly at either primary endpoint.

| Hidden width and depth | Active / available | Start | Signed layer | Consensus layer | Consensus full | Best unguided |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 by 2, unfiltered | 11 / 11 | 398.53 | 105.47 | 97.07 | 121.33 | 111.47, entry |
| 4 by 2, filtered | 11 / 11 | 384.93 | 166.00 | 117.60 | 210.27 | 150.13, entry |
| 8 by 2 | 17 / 19 | 397.53 | 199.33 | 163.53 | 191.40 | 223.73, LUT |
| 4 by 4 | 19 / 19 | 391.60 | 236.93 | 199.73 | 235.67 | 225.53, entry |
| 8 by 4 | 30 / 35 | 370.13 | 234.43 | 206.23 | 248.83 | 264.27, LUT |
| 8 by 4, sampled 18-input domain | 33 / 35 | 389.77 | 256.03 | 235.87 | 280.37 | 284.00, LUT |

At the CPU cutoff on the sampled task, layer consensus averaged 265.87/768
held-out errors, signed layer 269.80, full consensus 279.23, and LUT mutation
306.80. The two methods had different time and update rankings. Signed
achieved mean loss 203.52 at 100 updates among its 27 completed starts,
and consensus averaged 204.85 on those same seeds. At 10 ms, consensus led.
Within the filtered 2-by-2 grid, increased width or depth coincided with
higher residual layer-consensus loss in these four cases. Maximal active
fan-out was four or five and routing and teachers also changed. The grid
cannot identify fan-out, width, or depth as a cause in isolation.

## Curves and deterministic plateaus

The longer probe used three paired starts, a 1,000-update checkpoint,
a 50 ms CPU checkpoint, and the same 300 ms guard. Means below carry
forward a terminal exact or repeated-state result. All losses are raw
summed Hamming losses.

| Task and method | Update 1 | 10 | 100 | 1,000 | 50 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reconvergent shared, consensus layer | 397.33 | 0 | 0 | 0 | 0 |
| Reconvergent shared, entry mutation | 507.33 | 486.67 | 157.33 | 0 | 0 |
| Four-bit adder, consensus full | 333.33 | 40 | 40 | 40 | 40 |
| Four-bit adder, entry mutation | 636.67 | 584.67 | 194.67 | 0 | 0 |
| Sampled DAG, signed layer | 251.33 | 215.00 | 203.67 | 203.67 | 231.33 |
| Sampled DAG, consensus layer | 251.33 | 221.67 | 213.67 | 213.67 | 213.67 |
| Sampled DAG, entry mutation | 342.67 | 321.67 | 258.67 | 163.33 | 232.00 |

The signed and consensus learners were already at exact solutions or
repeated states by update 100 in this probe. Entry mutation eventually
passed both approximate rules on the sampled DAG under the longer update
budget, while layer consensus retained the better 50 ms mean. The three
sampled-DAG restart probes hit the CPU guard before update 1,000, so
their long-update endpoint is unavailable.

On the reconvergent shared task, full consensus had 13 worsening
multi-cell proposals out of 66, raising raw loss by 1,160 errors in total.
Layer consensus had one out of 51, raising loss by 32. Both rejected
those proposals. Median CPU time per run was 1.06 ms for full and
1.85 ms for layer consensus, versus 9.30 and 15.96 ms for signed.
The cheaper full schedule also had more repeated-state stops and fewer
exact fits on that task. Full updates helped the adders, so the schedule
effect is task-dependent.

The experiment provides direct examples of false credit, missing credit,
discarded consensus conflicts, and signed accumulation beyond finite
intervention magnitude. The larger training failures are directly
associated with repeated states and measured proposal interference.
The data do not attribute every plateau to path cancellation or
accumulation. All benchmark targets have known representations in
their fixed topologies, so lack of teacher representability cannot
explain the failures.

## Hypothesis assessment

| Hypothesis | Assessment |
| --- | --- |
| H3.1 Compositional generalization | Supported. Both passes run on general DAGs and preserve the supported tree behavior. Finite-intervention exactness fails at reconvergence. |
| H3.2 Practical credit usefulness | Empirically supported on random diagnostics and all measured layered DAGs. Directional errors remain, and exact oracle credit was no guarantee of useful simultaneous updates. |
| H3.3 Shared computational learning | Empirically supported. Exact shared-output solutions used a hidden signal that counterfactually affected both declared outputs. |
| H3.4 Computational scalability | Empirically supported under the short CPU budget on the tested layered teachers. Long search sometimes overtook deterministic learners, and learning trends beyond the tested architectures remain unresolved. |

## Recommendation

Use **layer-wise packed consensus** as the default for the next controlled
routing experiment, with signed credit as a diagnostic reference and
entry mutation as a time-matched baseline. Packed consensus preserved
the tree behavior, learned shared functions, and had the strongest
10 ms mean across the tested layered DAGs. Keep the next experiment
small and hold the teacher fixed while varying redundant student
capacity or the smallest permitted routing move. Retain fixed routing
as a control and record how often each variant escapes an observed
deterministic fixed point. The measured bottleneck is sustained progress
after fast initial descent. Step 3 supports a bounded follow-up and
does not establish an advantage from overparameterization.

## Reproduction

Run from the `step05-research` checkout on Python 3.11 or later. The measured
runs used CPython 3.14.7 and an AMD EPYC 7B13 under Linux x86_64.
All 80 tests passed on Python 3.12.3 and 3.14.7, including the
54 original Step 1 and Step 2 tests.
The primary study took 42.44 CPU seconds and 44.95 wall seconds.
Pilot and long probes took 2.30 and 7.36 wall seconds. Execution
times and counts at the CPU cutoff can vary by host. A replay of
30 reconvergent-shared runs reproduced the common iteration records
and complete fixed-update outcomes after excluding timings.

```sh
python -m unittest discover -s tests -v
python -m experiments.step03_diagnostics --output experiments/results/step03-diagnostics.json
python -m experiments.step03_learning --trials 2 --max-updates 20 --cpu-budget 0.005 --cpu-guard 0.2 --output experiments/results/step03-learning-pilot.json.gz
python -m experiments.step03_learning --trials 30 --max-updates 100 --cpu-budget 0.01 --cpu-guard 0.3 --output experiments/results/step03-learning.json.gz
python -m experiments.step03_learning --task shared_reconvergent --task adder4 --task dag_w8_d4_sampled --trials 3 --max-updates 1000 --cpu-budget 0.05 --cpu-guard 0.3 --output experiments/results/step03-learning-long.json.gz
```

Diagnostic seed is 3302, and the independent scalar oracle test uses
3301. Training starts use 20262000 through 20262029, with a search
offset of 271828. The [machine-readable outputs](../../experiments/results/README.md)
include exact routing and random teacher seeds, split seeds, architecture
diagnostics, and all update traces. The sampled domain uses seed 30801,
and the shared-task split uses 30802. Layered teacher filtering uses
training output-one fractions in [1/8, 7/8], output diversity up to
complement, and at least four essential inputs for complete domains.

Training used at most 35 available LUTs and 512 packed rows. Larger
widths and depths were measured in isolated backward passes only.
The study omitted learning runs on hundreds of active LUTs, 4,096-row
training, and multiple teacher draws for every width-depth point.
No initialization ablation was run. The long results are three-start
probes, and only the two designated tasks measure held-out performance.
