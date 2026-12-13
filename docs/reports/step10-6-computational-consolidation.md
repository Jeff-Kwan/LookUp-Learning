# Step 10.6 — Computational consolidation and evidence reconciliation

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Dense array training reproduced the packed Q16 executables and
pressures while reducing representative one-epoch training CPU
from 37.20 to 2.52 seconds. Cap-free greedy adaptation sustained
83.86%–84.94% accuracy across three fixed-threshold MNIST seeds.
Float64 preserved more weak credit without curing independent
mixer collapse. Pressure can lose its local justification and
later become useful again. Residual reconciliation and targeted
invalidation slowed the tested greedy learners. Simple decay
stabilized independent updates across all three seeds and
remained below ordinary greedy.

## A. Computational consolidation

Step 10.5 is preserved at tag `step105-research` (commit `8dacd04`).
The Step 10.6 training path keeps the original sequential Lookup →
Count → Lookup executable and the 1,280 sparse LUT-3 head votes.
Unary and activation bits sit in separate contiguous arrays.
Evidence, old pressure, eligibility, and accepted edits have distinct
arrays. The final receiver and head proposals commit together.
A standalone saved executable still uses the existing Boolean model
format and packed interpreter.

For an ordinary unary table, the affine coefficient is
\(U(1)-U(0)\) and its offset is \(U(0)\). The dense bank forms exact
integer counts, gathers its activation values and their two adjacent
differences, and obtains mixer evidence with two matrix contractions
and an input-complement reduction. Activation evidence uses grouped
address reductions. This path avoids an explicit batch × receiver ×
source sensitivity tensor. The sparse LUT-3 head uses grouped
reductions for backward evidence and handles repeated operands as one
joint source intervention. The dense predecessor recurrence uses the
four identity/negation cases, including sensitive consumers with zero
credit in the bounded denominator.

For integer contractions we bound any partial sum by
\(k\max|A|\max|B|\). When the bound is at most \(2^{24}\) we may
execute in binary32 and cast the exactly representable integer
result back. Binary64 is used up to \(2^{53}\); wider integer
paths use a sufficient integer accumulator or arbitrary Python
integers. NumPy does not approximate the executable forward count.
General sparse and other packed circuit types still have their
original kernels. The Step 10.5 packed learner remains the numerical
and executable reference, including for deeper arbitrary-width
signed propagation.

The isolated 784→32 initial forward plus adjacent-sensitivity
kernel took 18.735 ms packed, 12.043 ms with integer matrix
multiplication, and 1.168 ms with exact binary32 contraction.
Packed evidence took 26.247 ms and the array calculation took
1.591 ms. For 216 rows the same forward costs were 10.870,
5.274 and 0.589 ms, and evidence fell from 23.139 to 0.754 ms.
The initial input conversion took 0.945 ms at 512 rows and
0.343 ms for the tail. At the late full conditional checkpoint,
forward and adjacency took 21.346 versus 1.100 ms, and entry
evidence took 42.928 versus 1.520 ms. The smaller second layer
32→32 showed a smaller forward saving, 0.656 to 0.304 ms.
The packed sparse shallow reference took about 0.080 CPU seconds
per initial 512-row training update. It uses no dense matrix path.
Packed profile (archive path `experiments/results/step106-packed-profile.json`),
isolated kernels (archive path `experiments/results/step106-kernel-probe.json`)

The complete Q16 running costs include input conversion and turnover
accounting. This matched replay used the same data and verified
the same final executable and pressures. The timing panels
include a current packed replay, alongside the array runner's
recorded wall time and RSS.

| One-epoch Q16 workload | Training CPU, packed → array | Batch wall, packed → array | Whole worker wall, packed → array | Peak worker RSS, packed → array |
| --- | ---: | ---: | ---: | ---: |
| Top-one mixer, 784→32 | 37.20 → 2.52 s | 40.03 → 9.47 s | 48.48 → 13.77 s | 52.1 → 124.1 MiB |
| Bounded full, 784→32→32 | 42.05 → 2.83 s | 44.79 → 10.74 s | 52.40 → 15.40 s | 55.5 → 126.5 MiB |

These are about 14.8× CPU reductions on the complete training
loop. Unpacked batches retained to evaluate the training
partition account for some of the larger worker footprint.
The isolated initial head probe clocks forward and class
scoring at 9.73 versus 2.84 ms, direct Q16 CE at 23.33 versus
3.12 ms, head entry evidence at 43.16 versus 3.45 ms, and the
full backward update at 130.68 versus 6.04 ms. Float64
backward took 9.69 ms. Complete timings are more informative
than adding isolated kernel measurements. Shared-host
concurrency varied between runs.
Packed epoch timing (archive path `experiments/results/step106-packed-epoch-timing.json`),
array epoch runs (archive path `experiments/results/step106-depth-and-epoch.json.gz`),
head timing repeats (archive path `experiments/results/step106-precision-probe.json.gz`)

## B. Numerical equivalence

The Q16 path retains integer weights and pressure with encoded
threshold 512. The finite objective cases are rounded at the same
boundaries as Step 10.5 and the same half-away-from-zero rule is
used at merge points. For matched frozen minibatches, exact parity
covers the entire Boolean trace, head and hidden credit, every
applied parameter evidence value, and the post-update executable
and pressures. Checked cases include a 216-example tail, two dense
layers with either backward rule, narrower fan-in, a late
top-one state, and greedy with and without conditional activation.

Two fresh 108-update packed replays anchored the epoch check.
On single-stage top-one and two-stage bounded learning, the array
path ended with identical executables and integer pressure states.
Starting the next epoch from those states reproduced all checked
fields on its first minibatch. Repeated-source LUT inputs, boundary
counts, signed reductions, threshold ties and pressure ceilings,
and frozen simultaneous proposals also have targeted correctness
tests. Paired equivalence archive (archive path `experiments/results/step106-equivalence.json`)

## C. Floating-point learning arithmetic

Float64 derives the same exact forced-off versus forced-on objective
changes and uses ordinary evidence units throughout. Each sensitive
edge carries the true local finite intervention sign. The bounded
rule averages signed immediate consumers without rounding, with zero
credit returned for zero mass. Full normalization instead carries
unrounded signed totals and path mass until each fitting signal.
The executable bits and integer count-indexed behavior are
unchanged by the arithmetic representation. A float64 run keeps
\(H=32\), and a declined eligible candidate is capped at
\(32-1/16\) with the same criterion as the Q16 reference.
No optimizer comparison uses approximate equality to choose edits.

An independent 52-digit Decimal objective and propagation reference
on 12 rows per frozen model agreed with array float64 to
\(2.78\times 10^{-16}\) maximum absolute difference. Q16 direct
mean absolute error ranged from 0.01576 to 0.01989 ordinary
evidence units. In the initial one-layer model, 8,893 of 16,384
nonzero float hidden positions rounded to zero in Q16. At the
late top-one checkpoint, this happened to 163,431 of 655,360
nonzero direct vote positions and 2,302 of 16,384 hidden positions.
The late saved mixer pressure and the same input rows produced
1,945 Q16 eligible entries against 1,551 float64 entries. There
were 403 Q16-only and nine float-only cases. Q16 had 584 exactly
on the threshold. Float64 had none. At the epoch-one checkpoint
there were 20 versus 21 eligible entries, with only seven entries
in the symmetric difference.

One-layer full and bounded credit agreed exactly within both
representations under CE. On the archived two-stage model
unquantized full versus bounded gave mean absolute fitting
difference 0.002662 and 660 opposed nonzero signs across the two
banks. The corresponding Q16 mean absolute difference was
0.005089, with one opposed nonzero sign and 583 bounded-zero
positions that were nonzero under full. On its first bank, comparing
Q16 with unquantized bounded fitting erased 4,909 nonzero and
reversed five nonzero directions. These measurements distinguish
loss of weak evidence from a change in weighting along the graph.
Precision and Decimal comparisons (archive path `experiments/results/step106-precision-probe.json.gz`)

| Mixer allocation | Representation | E1 validation | E2 | E3 | E4 | E5 | E5 ordinary CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-one | Q16 | 67.70% | 78.32% | 81.80% | 83.98% | 85.48% | 0.87722 |
| Top-one | Float64 | 67.66% | 78.56% | 82.32% | 84.08% | 84.80% | 0.89931 |
| Independent | Q16 | 68.10% | 64.80% | 30.66% | 17.82% | 9.94% | 3.56625 |
| Independent | Float64 | 67.98% | 54.04% | 34.68% | 9.96% | 11.32% | 3.91136 |

Float64 retained the distinction between the productive capped
trajectory and independent collapse. The capped float64 model ended
0.68 points below the paired Q16 model on seed 42. Independent float64
had 99.82% final validation ties, similar to Q16 at 99.86%, and a
worse common CE. Better numerical fidelity did not resolve the
collective edit-allocation problem. In the same frozen initial
single-bank workload, median exact packed backward CPU was 130.7 ms
compared with 6.0 ms for array Q16 and 9.7 ms for array float64 with
one OpenBLAS thread. Array float64 spends more on sparse weighted
reductions than the array's narrow integer Q16 path.

The controlled two-stage comparison retained independent allocation
and used the same seed and first epoch for all four arithmetic and
propagation choices. The Q16 full endpoint comes from the exact
Step 10.5 reference and the Q16 bounded endpoint was reproduced.

| Representation | Backward rule | Validation accuracy | Validation CE | Max-rival hinge |
| --- | --- | ---: | ---: | ---: |
| Q16 | Full | 45.66% | 1.70437 | 37.501 |
| Q16 | Bounded | 41.10% | 1.74579 | 38.424 |
| Float64 | Full | 47.52% | 1.66303 | 35.670 |
| Float64 | Bounded | 45.44% | 1.69558 | 36.503 |

Float64 improved one-epoch validation by 1.86 points under full
normalization and by 4.34 under bounded normalization. The advantage
for full propagation narrowed from 4.56 to 2.08 points and retained
its direction. The float64 arms were identical on the fixed
validation probes through update 54, with the final gap emerging
in the last quarter. This supports numerical fidelity as an
independent consideration from backward algebra. A longer or wider
claim requires separate evidence. Two-stage diagnostic (archive path `experiments/results/step106-depth-and-epoch.json.gz`)

## D. Longer-term optimizer controls

The cap-free Q16 greedy mixer improved from 67.60% to 84.94% over
five epochs on seed 42. It was within 0.54 points of the archived
top-one mixer. Effective plasticity persisted. Mixer commits by
epoch were 372, 1,161, 1,495, 1,687 and 1,848. Identical fixed
termination and evidence semantics were checked against the
Step 10.5 implementation. The allocator searches only the
original eligible set, uses the remaining threshold as a charge
for each edit, and stops at strictly positive marginal usefulness.
It keeps the original deferred-eligibility ceiling. Ordinary
independent inertia still commits at equality.

| Q16 dense case, seed 42 | E1 | E2 | E3 | E4 | E5 | E5 ordinary CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed threshold, independent | 68.10% | 64.80% | 30.66% | 17.82% | 9.94% | 3.5662 |
| Fixed threshold, top-one | 67.70% | 78.32% | 81.80% | 83.98% | 85.48% | 0.8772 |
| Fixed threshold, greedy | 67.60% | 78.66% | 81.00% | 83.18% | 84.94% | 0.8997 |
| Fully editable, independent | 67.48% | 70.80% | 74.44% | 79.40% | 74.30% | 1.2972 |
| Fully editable, uncapped conditional | 67.48% | 71.02% | 65.88% | 76.92% | 82.10% | 0.9916 |
| Fully editable, top-one | 67.80% | 78.50% | 82.36% | 83.68% | 84.18% | 0.8966 |
| Fully editable, top-one conditional | 67.74% | 79.22% | 82.00% | 84.14% | 85.88% | 0.8713 |
| Fully editable, greedy | 68.44% | 78.24% | 80.72% | 83.02% | 84.20% | 0.9052 |
| Fully editable, greedy conditional | 68.58% | 77.04% | 81.16% | 82.42% | 84.80% | 0.8994 |

Uncapped conditional activation recovered from a third-epoch dip
and improved over independent full-body fitting at the endpoint.
The dip coincided with 4,875 mixer, 88 activation, and 10,404 head
commits in one epoch. Conditional fitting alone allowed substantial
instability. Greedy fully editable learners improved more steadily
with either the old or proposed activation counts. Across all five
epochs they committed 44 activation edits without conditional
fitting and seven with it. The small activation contribution
in those regimes limits claims about both families jointly
driving the gains. New five-epoch Q16 runs (archive path `experiments/results/step106-q16-completion.json.gz`),
[earlier control trajectories](step10-5-dense-graded-adaptation.md)

![Five-epoch Q16 controls](figures/step106-greedy-curves.png)

## E. Stale pressure

The frozen comparison held downstream fitting wishes and upstream
examples fixed, then evaluated every retained mixer bit against
each candidate receiver proposal. High pressure means old
pressure at least 24 in ordinary units. The obsolete share in
the table is the pressure held under ordinary retention by
changed-receiver, high-pressure bits with positive pre-edit gain
and zero or negative residual gain, divided by total retained
mixer pressure. These are current-batch labels.

| Frozen state and allocation | Eligible / accepted | High retained bits whose gain disappears / reverses | Obsolete share | Joint mixer gain | Complete CE change per example |
| --- | ---: | ---: | ---: | ---: | ---: |
| First mixer edit, all three policies | 1 / 1 | 0 / 0 | 0.00% | +1.1875 | −0.01500 |
| Epoch-one endpoint, independent | 12 / 12 | 25 / 139 | 1.61% | +4.0000 | −0.01758 |
| Epoch-one endpoint, top-one | 12 / 7 | 35 / 170 | 2.02% | +3.5000 | −0.01644 |
| Epoch-one endpoint, greedy | 12 / 8 | 20 / 160 | 1.77% | +3.1250 | −0.01496 |
| Epoch-five capped mixer endpoint, independent proposal | 1,751 / 1,751 | 1,086 / 524 | 9.87% | −107.8125 | +0.49771 |
| Epoch-five capped mixer endpoint, top-one proposal | 1,751 / 14 | 93 / 2,890 | 17.10% | +6.5625 | −0.01923 |
| Epoch-five capped mixer endpoint, greedy proposal | 1,751 / 15 | 67 / 3,305 | 19.40% | +6.3125 | −0.01805 |
| Epoch-five fully programmable endpoint, greedy conditional | 849 / 15 | 116 / 3,704 | 21.34% | +6.3750 | −0.01617 |

In the late mixer comparison the independent proposal had isolated
gains totaling +622.3125, yet its joint gain was −107.8125.
Its redundancy of +730.125 paired with a worse global objective.
On the same state, greedy preserved a positive joint gain and
improved global CE, with slightly smaller gain than top-one on
this batch. It still left a large population of locally obsolete
high-pressure directions. The independent proposal retaining a
smaller obsolete pressure share reflects its very different
acceptance set. It committed the competing edits directly.

Local and global changes relabeled some retained directions. After
the late mixer greedy proposal, global recredit gave positive
opposition to 198 of the 3,372 directions that lost or reversed
locally. After the late full greedy-conditional proposal, 281 of
3,820 changed from locally obsolete to globally positive. The
same local replay material verified the signed packed finite
gain independently for the most pressured witnesses. The
subsequent dated cohort followed 24 locally obsolete and 24
still-beneficial deferred directions from enrolments during
epoch-two updates 1–7, through update 54. Within each qualifying
batch, higher old pressure had priority. Every recorded
optimizer update agreed with the archived trajectory's mixer
counters. All 48 sampled directions became eligible again.
Among the locally obsolete cohort, 18 eventually committed,
each lowering actual isolated same-batch CE. Twelve directions
from the still-beneficial cohort committed and 11 lowered the
isolated CE. The remaining commit had positive local fitted gain
of 0.125 but raised isolated CE by 0.000417 per example.
Pressure cohorts were selected by eligibility and old pressure,
and these counts have the limited scope of that selection. A
zero or negative local residual can coexist with valuable
historical evidence under a later batch or changed global context.

Matched frozen and prospective replays (archive path `experiments/results/step106-staleness.json`)

## F. Evidence reconciliation

Every policy first computes pre-edit opposition from the same
frozen trace. Proposal formation uses that evidence for eligibility.
For each retained mixer bit, put \(a\) for old pressure,
\(e_{\rm pre}\) for pre-edit gain and \(e_{\rm res}\) for the
gain after the complete local proposal. All accepted edits
reset pressure. Original retention applies
\(\max(0,a+e_{\rm pre})\) and residual uses
\(\max(0,a+e_{\rm res})\).
The latter uses the old pressure directly, so the batch contributes
once. Targeted invalidation starts from residual fitting and resets
a retained bit only if a receiver changed, the old gain was
positive, and the residual gain is zero or negative. These
residual policies operate on mixer memory. With both families
editable the residual evaluates the final proposed activation table.

Global decay applies \(\max(0,\lambda a+e_{\rm pre})\) to every
adjustable family, with \(\lambda=2^{-1/108}\), one epoch per
half-life. The charge for a decay-aware mixer edit uses
\(H-\lambda a\). A retained eligible candidate uses the same ceiling
\(H-1/16\) across float64 policies. If a retained candidate crosses
the threshold only after residual evaluation, it waits for a
later batch. No recursion changes the selected executable on the
current batch.

On the same late ordinary-greedy state and 512 rows, original,
residual, and invalidation policies each accepted the same eight
edits and lowered CE by 0.005633 per example. The retained pressure
after the proposal was 484,797 under ordinary retention and
482,914 under residual fitting. Invalidation removed another
68,587 ordinary units across 3,564 entries. Decay is applied
before eligibility and reduced the late candidate count from
489 to 21 and accepted edits from eight to two. This paired
replay isolates memory changes from trajectory changes.
Matched pressure transitions (archive path `experiments/results/step106-matched-pressure.json`)

| Float64 fixed-threshold condition, seed 42 | E1 | E2 | E3 | E4 | E5 | E5 ordinary CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent, original | 67.98% | 54.04% | 34.68% | 9.96% | 11.32% | 3.9114 |
| Top-one, original | 67.66% | 78.56% | 82.32% | 84.08% | 84.80% | 0.8993 |
| Greedy, original | 66.26% | 78.68% | 81.84% | 84.36% | 85.00% | 0.8912 |
| Greedy, residual | 66.32% | 76.10% | 79.64% | 80.86% | 82.72% | 0.9358 |
| Greedy, residual and invalidation | 61.30% | 70.04% | 74.24% | 76.10% | 77.36% | 1.1509 |
| Independent, decay | 61.04% | 71.26% | 73.98% | 74.34% | 75.72% | 1.2265 |
| Greedy, decay | 60.28% | 71.50% | 73.36% | 74.84% | 75.52% | 1.2412 |

These matched float64 runs show a strong dependence on allocation.
Global decay made independent fitting useful over five epochs.
Greedy with the same decay retained fewer useful updates and
finished 9.48 points below ordinary greedy. Residual fitting also
continued to learn, with a 2.28-point deficit. At epoch five,
ordinary greedy saw 108,026 eligibility events and made 1,889
mixer commits. Residual saw 502 events and made 419 commits.
Invalidation made 122 commits and performed 40,704 pressure-reset
events, removing 180,761 ordinary units of pressure. The
fifth-epoch residual work took 0.165 CPU seconds under residual
and 0.127 under residual plus invalidation. It is affordable
in this workload. The outcome points to an optimization cost
from removing useful memory as well as any computational cost.
Paired pressure experiment (archive path `experiments/results/step106-reconciliation.json.gz`)

The fully editable float64 model reached 84.38% under ordinary
greedy, 85.16% with conditional fitting and 83.00% with residual
accumulation. Independent fitting finished at 78.96%, after
dropping to 57.14% at epoch three. Independent decay finished
at 75.44% on a steadier path. The fixed-threshold result was
stronger for decay than the fully programmable result. Across
seeds 42–44, independent float64 ended at 11.24%–11.40%, and
the same allocation with decay ended at 73.50%–76.14%.
Ordinary greedy ended at 84.44%–85.00% and residual greedy at
82.72%–83.48%. These interventions changed stability and
plasticity in different ways, depending on the preexisting
allocation rule.
Fully editable controls (archive path `experiments/results/step106-full-controls.json.gz`),
fully editable reconciliation (archive path `experiments/results/step106-full-reconciliation.json.gz`),
three-seed pressure pairs (archive path `experiments/results/step106-reconciliation-confirmation.json.gz`)

![Five-epoch float64 pressure and allocation controls](figures/step106-reconciliation-curves.png)

## G. Cap-free local optimization

Greedy fitting defines an executable step by marginal value.
Starting from the independently eligible set, it evaluates
each remaining edit at the current proposed count and accepts
the one with the largest strictly positive improvement after
charging its remaining threshold requirement. After an edit,
the count moves only on examples that visit that unary entry.
Adjacent-count evidence is recalculated from those proposed
counts. Small candidate groups and wider packed-batch reductions
share the same arithmetic and deterministic order. An accepted
edit can appear only once in the set. There is no predetermined
number of edits per receiver and no second global backward pass.

On the matched late 784→32 greedy workload, complete training
CPU was 386.76 ms packed and 28.02 ms in arrays. The frozen
optimizer-specific case accepted 24 edits and evaluated
4,822 local marginals. In on-policy epoch five, Q16 mixer greedy
evaluated 298,584 marginals with 0.450 CPU seconds spent in
reconsideration. It accepted 1,848 mixer changes and made up
to 31 changes on one minibatch across the receiver bank.
Float64 greedy evaluated 290,404 marginals in 0.430 CPU seconds.
Residual policies reduced both eligibility and reconsideration.
Those costs are small enough here to retain exact greedy
reconsideration. A ranked-prefix approximation was left out.

Q16 fixed-threshold greedy sustained useful learning on all
three seeds, finishing at 84.94%, 84.22%, and 83.86%. The
previous top-one arms finished at 85.48%, 84.38%, and 85.10%.
These paired results establish that a fixed cap is unnecessary
for sustained learning in the one-bank task. They still leave
top-one as the slightly stronger accuracy control in these seeds.
Cap-free confirmations (archive path `experiments/results/step106-cap-free-confirmation.json.gz`)

With two sequential dense banks, the float64 bounded greedy
diagnostic rose from 47.70% to 71.30% and the matched top-one
control from 47.80% to 74.56%. Greedy dipped in epoch three
after reaching 67.28% in epoch two. This is partial transfer
of the local optimization principle to a deeper circuit,
with weaker and less even learning than in the single bank.
Two-bank continuation (archive path `experiments/results/step106-depth-transfer.json.gz`)

## H. Learning results

These endpoints use full training and validation partitions. CE is
ordinary cross-entropy, and scaled CE is 32 times the displayed CE.
Hinge is the historical max-rival metric evaluated on every model.
Accuracy, margin distributions, ties, and per-class recalls at all
fixed checkpoints are available in the machine-readable curves.
Training CPU excludes validation, checkpoint serialization, and the
sampled exact global replays.

### Seed 42 measured runs

| Architecture | Evidence | Backward | Allocation | Pressure | Editable families | Epochs | Train CE | Val. CE | Val. hinge | Val. accuracy | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense 32 | q16 | bounded | top-one | original | Mixer + head | 1 | 1.4276 | 1.4251 | 23.442 | 67.70% | 2.52 |
| Dense 2 × 32 | q16 | bounded | independent | original | Mixer + activation + head | 1 | 1.7342 | 1.7458 | 38.424 | 41.10% | 2.83 |
| Dense 2 × 32 | float64 | full | independent | original | Mixer + activation + head | 1 | 1.6506 | 1.6630 | 35.670 | 47.52% | 3.09 |
| Dense 2 × 32 | float64 | bounded | independent | original | Mixer + activation + head | 1 | 1.6820 | 1.6956 | 36.503 | 45.44% | 3.00 |
| Dense 32 | float64 | bounded | top-one | original | Mixer + head | 5 | 0.8908 | 0.8993 | 11.910 | 84.80% | 14.32 |
| Dense 32 | float64 | bounded | independent | original | Mixer + head | 5 | 3.9117 | 3.9114 | 120.671 | 11.32% | 13.42 |
| Dense 32 | q16 | bounded | greedy | original | Mixer + head | 5 | 0.8890 | 0.8997 | 11.878 | 84.94% | 13.27 |
| Dense 32 | q16 | bounded | conditional | original | Mixer + activation + head | 5 | 0.9835 | 0.9916 | 14.080 | 82.10% | 13.36 |
| Dense 32 | q16 | bounded | greedy | original | Mixer + activation + head | 5 | 0.8986 | 0.9052 | 11.961 | 84.20% | 13.93 |
| Dense 32 | q16 | bounded | greedy-conditional | original | Mixer + activation + head | 5 | 0.8916 | 0.8994 | 11.934 | 84.80% | 14.30 |
| Dense 32 | float64 | bounded | greedy | original | Mixer + head | 5 | 0.8874 | 0.8912 | 11.727 | 85.00% | 15.18 |
| Dense 32 | float64 | bounded | greedy | residual | Mixer + head | 5 | 0.9275 | 0.9358 | 12.831 | 82.72% | 14.77 |
| Dense 32 | float64 | bounded | greedy | invalidation | Mixer + head | 5 | 1.1414 | 1.1509 | 17.691 | 77.36% | 15.42 |
| Dense 32 | float64 | bounded | independent | decay | Mixer + head | 5 | 1.2204 | 1.2265 | 18.638 | 75.72% | 13.97 |
| Dense 32 | float64 | bounded | greedy | decay | Mixer + head | 5 | 1.2317 | 1.2412 | 19.015 | 75.52% | 13.72 |
| Dense 32 | float64 | bounded | independent | original | Mixer + activation + head | 5 | 1.1141 | 1.1208 | 16.478 | 78.96% | 14.03 |
| Dense 32 | float64 | bounded | top-one | original | Mixer + activation + head | 5 | 0.8794 | 0.8855 | 11.833 | 84.46% | 14.30 |
| Dense 32 | float64 | bounded | greedy | original | Mixer + activation + head | 5 | 0.8920 | 0.8982 | 11.913 | 84.38% | 15.99 |
| Dense 32 | float64 | bounded | greedy-conditional | original | Mixer + activation + head | 5 | 0.8891 | 0.8944 | 11.809 | 85.16% | 15.55 |
| Dense 32 | float64 | bounded | greedy | residual | Mixer + activation + head | 5 | 0.9208 | 0.9348 | 13.042 | 83.00% | 15.19 |
| Dense 32 | float64 | bounded | independent | decay | Mixer + activation + head | 5 | 1.2311 | 1.2336 | 18.620 | 75.44% | 14.23 |
| Dense 2 × 32 | float64 | bounded | greedy | original | Mixer + activation + head | 5 | 1.0681 | 1.0668 | 22.658 | 71.30% | 20.80 |
| Dense 2 × 32 | float64 | bounded | top-one | original | Mixer + activation + head | 5 | 1.0033 | 1.0163 | 20.320 | 74.56% | 15.74 |
| Sparse 2 × 128 | Packed | consensus | independent | original | LUTs + head | 5 | 1.2934 | 1.3084 | 11.676 | 87.74% | 60.09 |

### Matched seed variation at five epochs

| Condition | Seed 42 | Seed 43 | Seed 44 | Mean | Range, pp |
| --- | --- | --- | --- | --- | --- |
| q16-mixer-greedy | 84.94% | 84.22% | 83.86% | 84.34% | 1.08 |
| float64-mixer-independent | 11.32% | 11.40% | 11.24% | 11.32% | 0.16 |
| float64-mixer-independent-decay | 75.72% | 76.14% | 73.50% | 75.12% | 2.64 |
| float64-mixer-greedy | 85.00% | 84.66% | 84.44% | 84.70% | 0.56 |
| float64-mixer-greedy-residual | 82.72% | 83.48% | 83.16% | 83.12% | 0.76 |

The packed top-one controls from Step 10.5 finished at 85.48%,
84.38% and 85.10%. They used the same circuit seeds, data order,
threshold and Q16 fitting semantics. The reported arrays support
exact one-bank matching in either backward formulation under CE.

### Executable sizes

The 784→32 dense model stores 85,536 Boolean entries. Of these,
50,176 are mixer entries, 25,120 are activation entries and 10,240
belong to the head. With fixed thresholds 60,416 entries remain
adjustable. The 784→32→32 model stores 88,640 adjustable Boolean
entries in the fully editable condition. The matched two-stage
sparse reference has 18,432 adjustable table entries. Counts
exclude the separately serialized operand indices and optimizer
state. No pressure-policy comparison changes its model size.

## I. Functional learning dynamics

Independent float64 mixer editing finished with 99.82% validation
ties and near-chance accuracy. The two ordinary greedy cases
kept changing connections and maintained approximately 365
and 363 distinct hidden outputs on the fixed 512-image sample.
Both retained seven constant coordinates. Residual and invalidation
kept 388 and 462 distinct outputs and scored lower. Diversity
measures what a bank varies across images. Its relation to class
separation depends on the input relationships and downstream head.

| Frozen endpoint | Newly active input contributions | Trained validation accuracy | Restore newly active | Restore all mixer |
| --- | ---: | ---: | ---: | ---: |
| Q16 greedy mixer | 2,995 | 84.94% | 72.20% | 32.78% |
| Float64 independent mixer | 3,575 | 11.32% | 11.32% | 14.90% |
| Float64 greedy mixer | 3,401 | 85.00% | 67.58% | 32.44% |
| Float64 greedy, residual | 964 | 82.72% | 75.62% | 32.80% |
| Float64 greedy, invalidation | 344 | 77.36% | 67.24% | 35.02% |
| Float64 independent, decay | 267 | 75.72% | 61.02% | 34.62% |

Each restoration keeps the trained head and all other instructions
fixed. Restoring a unary table changes its input dependence and
its contribution offset. These are interventions on groups of
learned parameters in an already trained circuit. The useful
greedy mixer relationships therefore appear in executable changes
that materially support accuracy. Many of the changes made by
the collapsed independent arm had no such effect in the same
frozen test.

Float64 full greedy conditional reached 85.16%, dropping to
84.94% after restoring its initial activation entries. In Q16 full
greedy, restoring initial activation raised accuracy from 84.20%
to 84.92%. The activation contributions are detectable and
depend on the trained model. In neither case do their frozen
effects account for most of the benefit of cap-free optimization.
Validation restoration experiments (archive path `experiments/results/step106-representation.json.gz`)

In the two-stage greedy run the fixed-row snapshot ended with
235 distinct vectors before the second bank and 179 after.
Thirteen of 32 first-bank channels and nine of 32 second-bank
channels were constant. Validation dipped at epoch three even
as mixer changes remained active. Under Q16 independent
conditional fitting, a large mixer/activation/head burst also
coincided with a dip. Short-horizon pressure or update counts
alone provide an incomplete view of stability.

The current sparse reference exactly repeated its historical
87.74% endpoint and required 60.09 CPU seconds over five
epochs. The optimized one-bank Q16 greedy mixer reached 84.94%
in 13.27 CPU seconds in the current study. Packed sparse
execution remains a useful inexpensive control per small
primitive. The regular dense implementation changed the
end-to-end cost comparison for these particular networks.
Sparse reference rerun (archive path `experiments/results/step106-sparse-reference.json.gz`)

## J. Theoretical synthesis

Discrete execution and quantization of learning evidence are
separate design choices. Floating-point finite differences preserve
weak terminal forces and resolve locally small backward differences.
That change affected deeper learning on the modest matched test.
In the single-bank task the independent optimizer still recruited
many simultaneously redundant directions. More precise evidence
can improve a candidate list while leaving the decision of how
many to commit unresolved. Bounded averaging still has a practical
regular matrix implementation and includes inactive sensitive
consumers in its denominator. Its equal-consumer weighting differs
from path weighting at depth, including without intermediate
rounding.

Several edits can cross the same discrete threshold. A greedy
marginal reconsideration handles this failure at the receiver.
In the exact-one fixture, three identical individually useful
edits jointly produce count three and undo the desired output.
A greedy step stops after the first useful edit. On disjoint
affected rows it can accept several complementary edits. These
two cases explain why fixed allocation can be effective without
being fundamental. In a composed circuit, one receiver changes
the input seen by another at the same time that both changes
were selected on the frozen trace. The local objective does not
guarantee complete-network descent. The two-bank learning dip is
consistent with unresolved interactions. It does not identify a
single causal pathway.

Old pressure represents evidence accumulated over several
minibatches. A local proposal removes some justifications in
the current batch. The next batch and a re-evaluated head can
restore some of them. The prospective replay establishes that
locally obsolete directions can later lower actual cross-entropy
when installed. Treating this cohort as globally stale would
discard evidence with future value. Residual accumulation gives
the memory transition a precise local meaning, and its more
conservative effects were measurable. It produced weaker
learning in the matched greedy comparisons. A receiver-level
change in context is information about the current requirement.
It does not establish that all previously seen requirements
have been resolved.

Simple pressure decay made uncapped independent learning viable
within this window, at lower accuracy than ordinary greedy.
Decay alone cannot distinguish interchangeable interventions.
Two identical opposed entry sequences with equal pressure remain
synchronized under the same scalar decay factor. For constant
opposition \(g\) and starting at zero, each pressure progresses
as \(g(1-\lambda^t)/(1-\lambda)\) until it flips. Either both stay
below threshold or both cross together. Decay reduces historical
accumulation, while exact marginal reconsideration detects shared
benefits under the current computation.

The central supported mechanism is therefore evidence-guided
cap-free local allocation with ordinary pressure retention.
The dense bank now makes useful contributions at substantially
lower training CPU. The sparse shallow reference still has
higher validation accuracy, and the sequential result at two
banks leaves optimization across longer chains unresolved.

## K. Hypothesis assessment

| Hypothesis | Assessment | Evidence |
| --- | --- | --- |
| H10.6.1 Computational regularity | Supported | Exact Q16 forward traces, credit, pressures, and representative full epochs matched. Dense CPU fell substantially, with higher measured worker memory. |
| H10.6.2 Numerical fidelity | Supported for fidelity, with mixed learning effects | Float64 matched Decimal and preserved weak credit. It improved both tested two-bank first epochs, with no single-bank stability rescue under independent editing. |
| H10.6.3 Cap-free coherent adaptation | Supported | Ordinary greedy sustained useful fixed-threshold learning on all three seeds and learned in the two-bank diagnostic. |
| H10.6.4 Evidence obsolescence | Supported locally | Frozen proposals often removed or reversed pre-edit gain at high-pressure entries. Many sampled directions later became useful again. |
| H10.6.5 Evidence reconciliation | Contradicted as an endpoint improvement for the tested greedy policies | Residual and targeted invalidation reduced edits and lost accuracy against ordinary greedy. This result leaves other tasks and reconciliation definitions open. |
| H10.6.6 Global pressure decay | Supported for stabilizing independent editing over five epochs | Decay rescued the independent fixed-threshold arms on all three paired seeds, at lower accuracy than ordinary greedy. It reduced performance when combined with greedy on seed 42. |

## L. Minimal supported methodology

Use the array execution, evidence and optimizer path on ordinary
sequential dense banks, and retain packed execution for the small
sparse reference and the general historical circuits. Q16 bounded
credit is a verified economical default for the established
one-bank CE architecture. Float64 is a useful numerical
comparison and a candidate for deeper studies, where weighting
semantics and quantization both affected behavior. For cap-free
dense learning, use greedy marginal allocation with original
pressure retention. The top-one learner remains a strong
comparison. With a fully editable activation table, conditional
fitting is a useful targeted diagnostic and its training benefit
remains smaller than the benefit of coordinating mixer edits.

## M. Reproduction and limitations

The packed reference is `step105-research` at `8dacd04`. The
parity-checked array reference is `step106-array-reference` at
`7c2ee36`. Runs used CPython 3.14.7 and NumPy 2.5.3, with
OpenBLAS 0.3.34.106.0, on Linux x86-64 with an AMD EPYC 7B13
and four logical CPUs. The array sweeps used two or three
process workers. Each numerical-library thread limit was one.
Current code also retains the packed path without NumPy.
The published data records per-worker peaks and stage timings,
with CPU for input conversion, evaluations, diagnostics,
marginal reconsideration, and checkpoint writes.

All substantive runs used the existing stratified MNIST 55,000/5,000
split with seed 42, pixels thresholded at 128, training order seeds
4201–4205, 512 rows per batch and the 216-row tail. The CE
temperature factor stayed 1/32 and the threshold stayed 32. The
fixed training probe is the first 2,048 training rows of the
first order. The official test partition remains reserved.
Validation, training, and common metric records are separate from
same-batch proposal replays. Reports capture quarter-epoch states
and actual full end-of-epoch evaluation.

Run from the `step106-research` checkout. Prepare MNIST in `data/mnist` and
use an environment with NumPy and Matplotlib installed.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
repro=artifacts/step106-reproduction
mkdir -p "$repro"
packed_checkpoints="$repro/packed/checkpoints"
packed_models="$repro/packed/models"
python -m experiments.step106_profile --output "$repro/packed-profile.json"
python -m experiments.step105_learning --condition dense-ce-mixer-top-one \
  --condition dense2-ce-full-bounded --epochs 1 --workers 2 --probes \
  --checkpoints-dir "$packed_checkpoints" --models-dir "$packed_models" \
  --output "$repro/packed-epochs.json.gz"
python -m experiments.step106_equivalence --baseline-checkpoints "$packed_checkpoints" \
  --output "$repro/equivalence.json"
python -m experiments.step106_kernel_probe --output "$repro/kernel-probe.json"
python -m experiments.step106_precision_probe --output "$repro/precision-probe.json.gz"
python -m experiments.step106_staleness --output "$repro/staleness.json"

array_run() {
  local name="$1" epochs="$2" workers="$3"
  shift 3
  python -m experiments.step106_learning "$@" --epochs "$epochs" --workers "$workers" \
    --probes --resume --checkpoints-dir "$repro/checkpoints/epoch$epochs" \
    --models-dir "$repro/models/epoch$epochs" --output "$repro/step106-$name.json.gz"
}

array_run depth-and-epoch 1 2 \
  --condition q16-mixer-top-one --condition q16-full-independent-dense2-bounded \
  --condition float64-full-independent-dense2-full --condition float64-full-independent-dense2-bounded
array_run precision 5 2 --stage precision
array_run q16-completion 5 2 --stage q16-completion
array_run reconciliation 5 3 --stage reconciliation
array_run full-controls 5 2 \
  --condition float64-full-independent --condition float64-full-top-one \
  --condition float64-full-greedy --condition float64-full-greedy-conditional
array_run full-reconciliation 5 2 \
  --condition float64-full-greedy-residual --condition float64-full-independent-decay
array_run cap-free-confirmation 5 2 --condition q16-mixer-greedy --seed 43 --seed 44
array_run reconciliation-confirmation 5 3 --seed 43 --seed 44 \
  --condition float64-mixer-independent --condition float64-mixer-independent-decay \
  --condition float64-mixer-greedy --condition float64-mixer-greedy-residual
array_run depth-transfer 5 2 --condition float64-full-greedy-dense2-bounded \
  --condition float64-full-top-one-dense2-bounded
python -m experiments.step105_learning --condition sparse2-hinge-consensus \
  --epochs 5 --workers 1 --probes --resume --checkpoints-dir "$repro/checkpoints/epoch5" \
  --models-dir "$repro/models/epoch5" --output "$repro/step106-sparse-reference.json.gz"

python -m experiments.step106_pressure_probe \
  --late "$repro/checkpoints/epoch5/float64-mixer-greedy-42.json.gz" \
  --output "$repro/matched-pressure.json"

python -m experiments.step106_representation --models "$repro/models/epoch5" \
  --condition q16-mixer-greedy --condition q16-full-greedy \
  --condition q16-full-greedy-conditional --condition q16-full-conditional \
  --condition float64-mixer-independent --condition float64-mixer-greedy \
  --condition float64-mixer-greedy-residual --condition float64-mixer-greedy-invalidation \
  --condition float64-mixer-independent-decay --condition float64-full-greedy-conditional \
  --condition float64-full-greedy-residual --condition float64-full-independent-decay \
  --condition float64-full-greedy-dense2-bounded --condition float64-full-top-one-dense2-bounded \
  --output "$repro/representation.json.gz"

MPLCONFIGDIR=/tmp/lrp-step106-mpl python -m experiments.step106_curves
python -m unittest discover -s tests
python3.12 -m unittest discover -s tests
```

The curve command renders the published archives by default. The
same CLI accepts explicit archive paths and output destinations.
A resumed run repeats any interrupted partial epoch and loads its
last complete executable and pressure state. Checkpoint validation
compares the exact configuration and completed data order. The
float64 checkpoint stores round-trippable float values alongside
the Boolean executable. Serializable timing and model restoration
do not alter the active training state.

Under single-threaded NumPy, 228 tests passed on CPython 3.14.
CPython 3.12 without NumPy ran 214 tests with ten array-related
skips. A separate one-versus-two-worker check on 20,480 fixed
training rows produced identical non-timing histories, executables,
and pressures for Q16 full greedy conditional and float64
independent decay. Worker-count determinism (archive path `experiments/results/step106-determinism.json`)

The five-epoch window establishes persistence over 540 updates.
Beyond that budget, neither convergence nor larger-scale
stability was tested. No additional architecture families,
datasets, or temperatures were screened. The modest two-stage
continuation used only greedy and top-one in float64 bounded
mode. Targeted invalidation was limited to the fixed-threshold
stage after its lower one-seed result. The fully programmable
reconciliation controls tested the minimal residual rule and
independent decay. The matched full activations were tested
on seed 42. Hardware wall time combines different shared-host
loads, and the memory figures are whole-process high-water
marks. CPU timing and within-workload parity are the basis
for the kernel speed comparison.

[Learning and diagnostic archive index](../../experiments/results/README.md),
machine-readable trajectories (archive path `experiments/results/step106-curves.json.gz`),
saved models (archive path `experiments/results/step106-models/README.md`),
complete pressure checkpoints (archive path `experiments/results/step106-checkpoints/README.md`)
