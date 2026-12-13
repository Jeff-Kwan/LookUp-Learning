# Step 10.5 — Graded supervision and coherent dense adaptation

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Graded cross-entropy made dense mixer learning productive in one
epoch. Capping mixer changes at one eligible bit per receiver kept
that learning stable through five epochs. Across three matched
seeds, the capped mixer-only runs reached 84.38%–85.48% validation
accuracy, compared with 9.94%–19.54% under independent edits.
With both dense families trainable, the capped model with conditional
activation fitting reached 85.88% on seed 42. The sparse reference
reached 87.74% with lower training CPU. All results use the same
held-out validation partition.

## A. Implementation

Step 10.5 keeps the dense Lookup → Count → Lookup receiver and isolates
three choices around it. The loss sets direct vote evidence, the
backward algebra combines downstream evidence, and the optimizer decides
which eligible changes to install. All comparisons use the same paired
threshold-initialized 784→32 body and 1,280 LUT-3 head votes unless a
two-stage dense or sparse reference is named. Mixer, activation, and
head entries use the same H=32. Encoded signed evidence uses Q=16 and
threshold 512.

### Graded direct evidence

Cross-entropy uses integer class scores as logits after multiplication
by \(\beta=1/32\). Ordinary cross-entropy is reported as a common
metric. The optimized CE column uses scaled CE, \(L_{CE}/\beta\),
so changing one Boolean vote can improve or worsen it by at most one
unit. The exact finite difference
\(\mathbf1[k=y]-\log(1+p_k^{(0)}(e^\beta-1))/\beta\)
is computed with stable exponentials and logarithms. Each example
needs two shared values per class, one for votes currently off and one
for votes currently on. The packed fitting weight is the signed
integer nearest \(16q\), with exact half ties rounded away from zero.
Each genuinely informative direct vote contributes one unit of mass
even when its fitting value rounds to zero. A zero exact hinge
difference has zero mass. Integer class scores, bit-plane sensitivities,
weighted popcounts, and the executable pressure transition are
discrete. Float arithmetic is confined to evaluating the objective
and forming direct evidence.

### Full and bounded backward evidence

The full graded algorithm accumulates signed encoded numerators and
separate unsigned path mass. It divides once at the fitting signal,
with the numerator already encoded in Q16. The bounded algorithm
transmits the rounded local fitted value. Its denominator includes
every immediately sensitive consumer, including a consumer with no
support or zero net credit, and a direct mass unit if present.
It avoids magnitude amplification by averaging, while intermediate
sums still need enough width for actual fan-out. Both algorithms
reuse the existing Boolean sensitivities, including joint repeated-source
interventions and shared dense adjacent-count cases. For training they
skip exporting wishes to exterior input signals after computing all
evidence needed by adjustable nodes. Frozen probes can include those
input signals.

For sensitivity \(s_{ji}=y_j(x_i=1)-y_j(x_i=0)\), encoded direct
numerator \(d_i\), and direct support mass \(m_i\), the full recursion
is \(N_i=d_i+\sum_j s_{ji}N_j\) and \(M_i=m_i+\sum_j |s_{ji}|M_j\).
The fitted value is \(\operatorname{round}(N_i/M_i)\), or zero when
\(M_i=0\). The bounded recursion is
\(W_i=\operatorname{round}((d_i+\sum_j s_{ji}W_j)/(m_i+\sum_j|s_{ji}|))\)
with the same zero-denominator convention. The integers \(W_i\)
remain in \([-16,16]\). A single signed contribution to a truth-table
entry adds the fitted evidence over the examples that visit it.
Separating numerator, support and the later pressure transition
preserves weak direct magnitudes without treating them as unit votes.

### Optimizer state

For an executable bit \(b\), encoded fitting evidence \(e\), and
stored pressure \(a\), the new opposition is \(g=(1-2b)e\) and
the provisional pressure is \(\max(0,a+g)\). Independent inertia
commits when this reaches 512 and resets that pressure to zero.
The top-one variant processes all mixer evidence exactly once per
batch. From eligible entries with
positive current opposition it chooses the greatest opposition, then the
largest old pressure, then the smallest index. It resets the accepted
pressure and caps deferred eligible pressure at 511. Ineligible retained
parameters update normally. A deferred entry needs positive new evidence
to become eligible again. Other parameter families still use ordinary
inertia.

Greedy local fitting starts from independently eligible mixer edits and
evaluates their current marginal gain under the frozen activation table.
For the set \(A\) of proposed edits its cost in encoded
units is \(C_i(\theta\oplus A)+\sum_{b\in A}(512-a_b)\), where
\(C_i\) is the frozen receiver's weighted disagreement. It accepts
strictly positive improvement, while independent inertia also
commits on equality. Packed masks increment or
decrement the proposed count state while the original global trace stays
fixed. The accepted sequence need only be locally improving. Conditional
activation fitting uses the selected mixer proposal's new counts with
the original downstream weights and old activation pressure. Every
resulting receiver proposal commits simultaneously with every other one.

### Data and continuation

The protocol uses the established 55,000/5,000 MNIST partition and binary
pixel threshold 128. Batches have nominal size 512 and the last 216
examples are used. The first epoch uses split seed 42 and order seed
4201. Subsequent epochs use 4202–4205. Every continuation keeps its
chosen executable and complete optimizer memory. The official test
partition remains reserved. Learning curves sample a fixed 2,048
training examples and the full validation set at updates
0, 27, 54, 81, and 108 of each epoch. Full end-of-epoch evaluation,
actual same-batch update loss, and frozen counterfactuals have separate
records.

## B. Loss investigation

At equal scores the max-rival hinge cost stays at 32, and one independently
forced incorrect vote can still incur a full unit of opposition.
With CE, an initially off correct vote contributes +0.898582 evidence
and an initially off rival vote contributes −0.101418 at this tie.
For initially on votes the values are +0.901395 and −0.098605.
The class sums of these independently finite alternatives are about
−0.014180 and +0.013946 respectively for ten equal-score classes.
The gradient identity of zero total class force does not apply to
these finite differences.

On the fixed 512-row probe, threshold-frozen initialization supplied
direct rival evidence on 11.08% of rival vote positions under hinge and
100% under CE. Mean absolute CE correct and rival evidence was 0.90091
and 0.10008, with mean absolute Q16 errors 0.01992 and 0.01965. The
archived collapsed mixer was tied on 99.80% of probe rows. Hinge supplied
direct evidence on just 0.0448% of its rival votes. CE distributed
it across all rival votes, with mean absolute rival magnitude 0.09859.
On the older, much higher-variance frozen-body classifier, 30.23% of
CE rival magnitudes rounded to zero. Their mass was retained. The
initial direct calculations took 4.37 ms for hinge and 22.59 ms for CE
on the same 512-row workload. This probe measures available evidence
before testing its effects on the executable.

The constructed score geometries show where these distributions
differ. In the strongly incorrect case, off-vote total rival
opposition was −1.000 for max hinge, −0.989 for CE, and −1.000
for all-rival hinge. In the weakly correct case it was −1.000,
−0.721, and −0.111. With three strong rivals the aggregate opposition on one
off-vote alternative per rival was −3.000 for max hinge, −0.888
for CE, and −1.000 for all-rival hinge. On the confidently
correct example it was 0, −0.274, and 0, respectively. At the
margin boundary it was −2.000, −0.656, and −0.222.

### Matched one-epoch results

The objective change improved frozen-body learning and unlocked
mixer learning under the same inertia. Activation-only training
lowered common CE while raising the hinge loss and lowering
accuracy. Loss and accuracy need to be read together in this case.
All four stored hinge executables exactly reproduced their Step 10
counterparts.

| Editable dense families | Hinge-trained ties | CE-trained ties | Hinge-trained score variance | CE-trained score variance |
| --- | ---: | ---: | ---: | ---: |
| Neither | 5.42% | 2.98% | 955.14 | 279.29 |
| Activation | 3.92% | 3.68% | 149.03 | 294.56 |
| Mixer | 99.04% | 1.40% | 0.15 | 427.68 |
| Both | 91.50% | 1.94% | 1.96 | 414.41 |

Hinge mixer-only made 4,687 contribution edits and collapsed
to 4,960 of 5,000 validation predictions in one class. CE made
455 mixer edits and its largest predicted class contained 687
examples. Its validation accuracy at successive checkpoints was
8.62%, 43.46%, 43.48%, 58.64%, and 68.10%. Up to update 27 its
accuracy matched the frozen CE model, and the first mixer change
occurred at update 37. The full CE arm executed 588 mixer and four
activation changes, compared with 28,607 and 1,146 with hinge. It
reached 67.48% and assigned at most 705 validation examples to
one class. At this checkpoint learning both CE families yielded
little evidence of an activation gain over mixer-only.

Mean validation score across classes began at 64.662 votes.
The hinge mixer-only and fully editable runs ended at 127.913
and 126.998 of 128. CE ended at 51.679 and 49.516. The
observed hinge collapse saturated near universal vote activation.
The all-zero tied calculation below describes a separate score
state and has negative direct total evidence under hinge.

The exact CE tie values above round to +14 encoded units for a
correct vote and −2 for each rival at Q16. Across one vote per
class their encoded sum is −4. An all-zero tied population
therefore has aggregate rounded direct evidence −32 in ordinary
units, versus about −1.82 for unrounded scaled CE and −1,024
for max-rival hinge. This quantization bias coexists with
the widespread weaker opposition under CE. The fixed precision
and scale were used across all trials.


The optional all-rival hinge control averaged loss and intervention
gains over the nine incorrect classes. With both dense families
editable it reached 64.70% in one epoch, above max hinge at
13.98% and below CE at 67.48%. Its common CE was 1.5661, max
hinge 26.3362, score variance 329.84, and mean score 39.062.
It installed 1,240 mixer and two activation edits. At an all-zero
tie its exact aggregate direct evidence is zero. Q16 makes it −16
in ordinary units over the head. The control supports a role for
broader rival allocation or weaker individual opposition, with
smoothness and margin saturation still intertwined.

![Train and validation objective curves](figures/step105-loss-curves.png)

## C. Backward propagation

The frozen cross-entropy comparisons at 128 fixed training rows
count how many independently forced hidden-signal directions were
predicted correctly. Precision includes all predicted nonzero
directions, including requests where exact forced values give equal
downstream loss. These measurements use exact CE reevaluation, with
a separate scalar arithmetic comparison for each propagation rule.

| Frozen circuit | Exact nonzero directions | Full correct | Bounded correct | Wrong full / bounded | Missing full / bounded |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-stage dense at initialization | 384 | 169 | 169 | 0 / 0 | 215 / 215 |
| Archived one-stage dense | 279 | 211 | 211 | 0 / 0 | 68 / 68 |
| Two-stage dense at initialization | 745 | 247 | 306 | 0 / 2 | 498 / 437 |
| Four-stage sparse at initialization | 1,484 | 668 | 870 | 1 / 43 | 815 / 571 |
| Archived four-stage sparse | 1,282 | 955 | 975 | 1 / 10 | 326 / 297 |

No sampled exact ties received false nonzero credit, so the differences
in precision came from requests in the incorrect direction.

For a single hidden bank under CE, each supervised head consumer sends
one unit of path mass. Full and bounded weights therefore agree at
every adjustable signal in the one-layer study. They can differ
when hidden consumers have unequal downstream support. They can
also differ in one hidden layer with hinge because terminal
zero-difference positions carry no full-path mass. The one-layer CE
training repeat is an executable parity control as well as a runtime
comparison.

In the initial sparse four-layer probe, first-layer mean absolute
fitting weight was 0.01192 for full and 0.03020 for bounded. The
unrounded reference means were 0.01841 and 0.01936. Rounding changed
weak propagated evidence differently in these rules. Bounded saw
35,328 supported zero, 9,934 exactly cancelling, and 2,977 unsupported
sensitive-consumer positions. Those positions were still included
when the defined denominator required them. Independent high-precision
paths in the archive distinguish direct quantization from errors
introduced by repeated normalization.

On a controlled fan-out-four depth-40 graph with batch 512, full
propagation required up to 82 transmitted magnitude planes and
bounded used at most five. Including sign, the latter fits six signed
bits per example. The full and bounded numerator accumulator widths
were 84 and six, and mass widths 81 and three, respectively.
The same paired timing gave 58.3 and 13.5 ms of CPU. On the
shorter frozen MNIST workloads the timing order was mixed.
The fixed transmitted range bounds one representational cost.
Sensitivity work and accumulation still scale with the graph.


A one-step merge with 512 sensitive consumers still needed ten
temporary mass planes and twelve numerator planes with either rule.
The frozen four-stage MNIST trace peaked at 152,016 bytes of pending
packed plane payload with either rule. Initial head supervision
dominated that peak. The payload figure excludes Python object
overhead.

### One-epoch learning under matched CE supervision

Validation follows the fixed schedule at updates 0, 27, 54, 81 and
108. The losses below give ordinary unscaled CE and the old max-rival
hinge in common units within each column.

| Model | Full / bounded final validation accuracy | Final ordinary CE | Final max hinge | Backward CPU, s | Whole-epoch training CPU, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| One dense stage, joint mixer and activation | 67.48 / 67.48% | 1.45462 / 1.45462 | 24.1588 / 24.1588 | 14.13 / 14.09 | 42.68 / 42.10 |
| One dense stage, activation only | 47.34 / 47.34% | 1.79913 / 1.79913 | 34.3874 / 34.3874 | 13.88 / 14.09 | 31.40 / 31.22 |
| Two sequential dense stages, both families | 45.66 / 41.10% | 1.70437 / 1.74579 | 37.5012 / 38.4240 | 15.99 / 15.26 | 45.05 / 44.53 |
| Four sparse LUT-5 stages | 38.78 / 39.38% | 1.94961 / 1.94993 | 34.6200 / 34.5498 | 30.00 / 24.73 | 52.20 / 46.82 |

Both single-layer comparisons had byte-identical executable JSON and exact archived final pressures on comparison of the
decoded checkpoints. The paired joint runs had 85,536 pressure entries,
36,905 positive at the endpoint. The activation-only pair had 35,360
entries, 5,043 positive. All 108 archived per-batch evidence, pressure,
eligibility, commitment and flip summaries and all five fixed-train and
validation records were equal after excluding timings. This agrees
with treating one-layer CE as a control for identical weights, not as
evidence that the two rules behave equivalently across depths.

The two-stage rules differed in nonzero entry counts from update one
(29,380 full vs 31,443 bounded), but reached identical accuracy and
CE at updates 27 and 54. The first difference in the number of flips
was at update 61. At update 81 bounded led 39.24 to 37.88% and had
lower CE, but it finished lower on both accuracy and CE. Fixed
training-subset CE also favored full at the endpoint (scaled 54.826
vs 56.124). Final tie rates were 2.56 vs 4.14%; bounded assigned
only 31 of 5,000 rows to digit 3. Both updates recruited mixer
parameters, with 253 vs 256 total mixer flips and 13 vs 11 activation
flips. The bounded run improved less in the final quarter. The arm that
recovered more frozen directions and gave more entries evidence ended
with lower held-out accuracy.

The four-stage sparse case had 4,782 total flips either way, with
slightly more nonzero entry evidence under bounded propagation
(20,038 vs 19,725 per update). Its validation accuracy was within
0.44 points at every intermediate checkpoint. The final 0.60-point
accuracy gain from bounding came with effectively identical CE and
training-subset loss. Backward CPU dropped by 17.6% and total CPU by
10.3% in this pair. The two deeper comparisons shared the same
forked sweep, with observed worker RSS of approximately 56.3 MiB and
55.7 MiB. These are whole-worker high-water marks carried across jobs,
not isolated credit buffers. The single-stage full runs came from a
different serial sweep with the prepared data in the worker, so
their RSS is not an algorithmic memory comparison. These single-seed
results establish bounded credit as a viable speed/width control for
some deep graphs while leaving its task-quality advantage unresolved.

## D. Redundant interventions

The local diagnostic treats rising and falling weighted disagreement
as exact costs of a receiver on its frozen inputs and wishes. A
second replay replaces the whole classifier to measure actual
multiclass change. The positive difference between summed isolated
mixer gains and joint gain quantifies overlap or destruction at
one receiver. Comparing only edit count or only independent
eligibility would miss this difference.

| Actual one-layer mixer-only update | Installed mixer edits at sampled receiver | Sum of isolated gains | Joint local gain | Redundant or destructive gain |
| --- | ---: | ---: | ---: | ---: |
| Hinge, update 4 | 228 | +1,171.0000 | −27.1875 | +1,198.1875 |
| CE, update 37 | 1 | +1.1875 | +1.1875 | 0 |
| CE, update 54 | 2 | +0.3750 | +0.0625 | +0.3125 |

The first two rows each contained a sample with up to 393 individually
helpful alternatives. On the hinge row, many became eligible together,
and actual full-classifier hinge loss increased by 3.88 per example.
For the CE row one became eligible at the selected receiver and the
full scaled CE decreased by 0.48 per example. At update 54 all ten helpful rows of the first edit overlapped
the 11 helpful rows of the second, and both harmed seven rows.
The second gain after the first was −0.1875. At update 108 the
second marginal was also negative, −0.125.
Changing the objective can reduce redundant eligibility without
eliminating it.

A separate count-space diagnostic finds the closest address giving
the desired output, breaking equidistant ties toward the lower count.
It records unreachable wishes when the activation table provides
no such address. In the hinge update-4 example its weighted
squared error grew from 2,044.125 to 10,482,778.625, indicating
extreme overcorrection. In the first CE mixer update the
surrogate improved from 353.0625 to 325.3125. At update 54 it
worsened from 280.5 to 403.1875 despite a small gain in exact
local Boolean disagreement. Count-space error can reveal
overshoot even where a single Boolean value already agrees.
It is used here as a diagnostic and has no training-state transition.
## E. Limiting and reconsidering eligible mixer edits

The constructed packed benchmark separates how much each edit helps
on the original state from how much the selected edits help together.
Each row below evaluates a single receiver with 784 inputs and 512
examples. Gain is the reduction in weighted disagreement. The
edit-penalized gain also deducts `H − old pressure` for every edit.

| Frozen activation and input effects | Independent edits / gain / penalized gain | Top-one edits / gain / penalized gain | Greedy edits / gain / penalized gain |
| --- | ---: | ---: | ---: |
| Threshold, one identical effect | 784 / 512 / −24,576 | 1 / 512 / 480 | 1 / 512 / 480 |
| Threshold, eight input groups | 784 / 512 / −49,664 | 1 / 448 / 416 | 2 / 512 / 448 |
| Exact-one activation, one identical effect | 784 / 0 / −25,088 | 1 / 512 / 480 | 1 / 512 / 480 |

With the threshold and one identical effect, independent edits move
the count by 784 on every example, while both restricted proposals
move it by one. With disjoint beneficial row sets, greedy accepts the
additional useful change and evaluates 4,701 marginals at a median
15.05 ms per proposal, compared with 3.02 ms for top-one. On the
single-effect threshold case it evaluates 1,567 marginals, taking
6.29 ms versus 2.44 ms for top-one and 1.34 ms for independent
inertia. These timings cover proposal formation on a frozen batch.
The exact-one case shows why large eligible sets can fail even to
improve the unpenalized disagreement. Packed benchmark (archive path `experiments/results/step105-adaptation-kernel.json`)

Under CE supervision the one-epoch MNIST trajectories already make
far fewer simultaneous edits than their hinge counterparts. Top-one
improves common CE for both editable-body scopes and slightly lowers
the mixer-only accuracy. Its benefit in the constructed workloads
does not translate into a large gain over independent adaptation
on these seed-42 MNIST trajectories.

| CE variant | Final validation accuracy | CE | Max hinge | Mixer edits | Activation edits | Training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen body | 40.24% | 1.86700 | 37.5128 | 0 | 0 | 28.09 s |
| Mixer-only independent | 68.10% | 1.44579 | 23.8732 | 455 | 0 | 39.07 s |
| Mixer-only top-one | 67.70% | 1.42509 | 23.4424 | 383 | 0 | 39.56 s |
| Full independent | 67.48% | 1.45462 | 24.1588 | 588 | 4 | 42.68 s |
| Full top-one | 67.80% | 1.42932 | 23.7822 | 370 | 7 | 43.17 s |

Both top-one arms first commit a mixer edit at update 37, the same
as the independent arms. Top-one defers and clips 1,296 mixer
eligibility events in the mixer-only arm and 1,348 in the full
arm. An event can recur for the same parameter on a later batch.
On the actual mixer-only update 54, independent commits two mixer
edits and lowers scaled CE by 0.1074 per example. Top-one commits
four and lowers it by 0.4750 at that update on its own trajectory,
consistent with the cap acting per receiver and eligibility evolving
along with executable state. Loss runs (archive path `experiments/results/step105-loss.json.gz`), top-one runs (archive path `experiments/results/step105-mixer.json.gz`)

Greedy produced 67.60% and CE 1.43321 in the mixer-only comparison,
with 372 mixer commits and 306 deferrals. The fully editable
greedy arm reached 68.44% and CE 1.41714, with 395 mixer commits,
six activation commits, and 794 mixer deferrals. Relative to full
top-one this was a 0.64-point improvement on this seed and duration.
Greedy measured 1,105 and 2,256 local marginal evaluations across
the mixer-only and full epoch, taking 0.041 and 0.050 CPU seconds
inside reconsideration. Total training CPU was 40.80 and 44.37
seconds, versus top-one's 39.56 and 43.17. The endpoint advantages
were small and depended on which families could change. The greedy
comparison established a working objective-determined alternative
and left its sustained benefit unresolved.
Greedy training runs (archive path `experiments/results/step105-greedy.json.gz`)


A read-only replay of the top-one mixer’s second epoch followed
individual deferred bit directions. Across 108 updates there were
8,609 eligibility events, of which 7,476 were deferred and 1,133
committed. Among 1,595 distinct deferred directions, 1,529 became
eligible again and 584 later committed, after a median of five
updates. The other 1,011 still had pressure at the endpoint and
253 were at the cap. The replay agreed with archived mixer
statistics at all 108 updates. The deferred population contained both
eventual executable edits and a pressure backlog. Replaying just
previously deferred commits on their original minibatches, with
all other edits including the head held fixed, lowered ordinary
CE on 107 updates and left one unchanged. The mean change was
−0.00723 CE per training example. The entire installed update
lowered same-batch CE by 0.01805 per example. Together with the
isolated receiver gains, this distinguishes deferred edits with
measured value from repeated eligibility alone.
Deferred-edit replay (archive path `experiments/results/step105-deferred-probe.json`)

## F. Conditional activation at the proposed mixer counts

The CE full comparisons hold downstream evidence fixed while testing
whether the activation should fit the current counts or the selected
proposal's counts. The first activation edit occurs at update 38
in all four full arms. For independent mixer fitting, recomputing
activation evidence on 273 receiver proposals produces the same
final executable and the same edit counts as ordinary full
adaptation, with 175 activation pressures differing
across 18 receivers at the checkpoint. Mixer and head pressures
agree exactly. With top-one, conditional fitting recomputes
407 receiver proposals and changes the executable trajectory. It
lowers CE by a further 0.00923 and accuracy by 0.06 percentage
points compared with full top-one. Monitor updates 37, 54 and 108
had no activation edits in these CE full arms, limiting the direct
evidence about interaction at those usual checkpoints.

| Full-body CE variant | Final validation accuracy | CE | Max hinge | Mixer edits | Activation edits | Training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 67.48% | 1.45462 | 24.1588 | 588 | 4 | 42.68 s |
| Independent mixer, conditional activation | 67.48% | 1.45462 | 24.1588 | 588 | 4 | 43.55 s |
| Top-one mixer | 67.80% | 1.42932 | 23.7822 | 370 | 7 | 43.17 s |
| Top-one mixer, conditional activation | 67.74% | 1.42009 | 23.7270 | 407 | 5 | 43.79 s |

The conditional top-one trajectory records 13,588 deferred and
clipped eligibility events, versus 1,348 for its independent
activation counterpart. Despite the larger pressure contention, its
validation accuracy remains close. Activation commits are rare with
either fitting geometry in this one-layer regime. Coherence runs (archive path `experiments/results/step105-coherence.json.gz`)

An exact replay of update 38 isolates installed mixer, activation, and
head changes on the same 512 examples. The one activation edit
occurs at a receiver whose mixer stays fixed. At receiver 798,
ordinary mixer fitting lowers weighted disagreement by 3.625.
A pressure-free conditional activation replay would gain 1.5625
in local agreement relative to pressure-free independent fitting,
while the pressure-bearing rule installs zero activation edits
there. The installed independent-mixer pairs have the same
joint mixer-and-activation loss delta, −322.848 scaled CE summed
over the batch. The separate drops are −301.132 and −19.740.
The remaining −1.976 is a small favorable interaction across
receivers. The top-one pairs are also identical at this update,
with joint body delta −239.036 and interaction −1.960. These
results separate potentially useful local refits from the small
set that actually cross the pressure threshold. Exact update-38 replay (archive path `experiments/results/step105-coherence-replay.json.gz`)

## G. Distributed offsets and centered threshold control

The earliest large hinge proposal in the fully editable ordinary
model, at update 4, changes 211 unary entries at one receiver.
Its bipolar count displacement decomposes into a constant +211 and
a mean input-dependent displacement of +204.586. The constant
term accounts for 50.77% of the summed absolute component shifts.
The mean squared cross term is +86,335.3, so the two components
reinforce each other in this proposal. They are comparable in size.
This measurement motivated a single paired hinge mixer-only control.
Early-offset probe (archive path `experiments/results/step105-early-offset.json`)

The centered arm retains the original unary instructions. Each unary
contribution becomes `U(x) − U(1−x)`, with zero for either constant
instruction. The initial offsets reduce to one frozen receiver
offset \(b=\sum_j[U_j(0)+U_j(1)]-n\) in the shifted count
coordinate. The fixed threshold reproduces the ordinary
initial hidden and head outputs. For fan-in \(n\) the lookup is
indexed by \(q=n+\sum_j w_j(2x_j-1)\) in \([0,2n]\). If the
ordinary threshold is \(\tau\) and the frozen offset is \(b\),
the lookup tests \(q\geq2\tau-b\). One unary bit edit shifts
the address by +1 on one input value and −1 on the other.
Changing a source while keeping its instruction fixed shifts an
active address by two. The evidence and sensitivity kernels
use their respective strides.

At initialization the cutoff and every reachable address have
the same parity. A reachable address below the cutoff is at
least two addresses away, so a single unary bit initially can
only disable an output. This parity constraint can disappear
after an edit. It accompanies the removal of the distributed
offset, so the matched control also changes the geometry of
attainable interventions. It holds the trainable bit count
fixed and adds 25,088 frozen lookup bits plus 32 serialized
offset scalars. Serialized executable size rises from 153,685
to 160,186 bytes.

| Hinge mixer-only at seed 42 | Ordinary | Centered |
| --- | ---: | ---: |
| First mixer edit update | 4 | 5 |
| Mixer edits during epoch | 4,687 | 9,988 |
| Batches with mixer edits | 24 / 108 | 68 / 108 |
| Validation accuracy at update 27 | 11.70% | 35.40% |
| Final validation accuracy | 10.38% | 15.40% |
| Final validation CE | 2.30123 | 2.24821 |
| Final validation max hinge | 32.0134 | 31.2032 |
| Final validation ties | 99.04% | 83.48% |
| Training CPU | 27.56 s | 34.58 s |

Centering delays the first threshold-changing mixer proposal by one
batch and reduces it from 228 edits to two. Validation accuracy
still falls from 35.40% at update 27 to 15.40% at epoch end, and
the largest predicted class contains 4,486 of 5,000 examples.
An exact replay confirms bitwise equality of the full initial traces
on the first 512 images. At the centered arm's first mixer update,
the sampled receiver's two edits sum to +12 in isolated weighted
gain and realize +6 jointly. The ordinary arm's first large
proposal realizes −27.1875 with an offset of +228. At update 54,
centering still permits reinforcing movement without an editable
offset. The most-edited receiver makes 87 changes, shifts mean
bipolar count by −73.35 and turns summed isolated gain of +250
into joint gain of −12.75. Only 7 of its 42 new dependencies are
sensitive on these examples, and the full update raises mean
hinge by 10.80. This trajectory supports an early contribution
from distributed offsets and exhibits destructive shifts from
the remaining input-dependent terms. Centered run (archive path `experiments/results/step105-centered.json.gz`), centered geometry replay (archive path `experiments/results/step105-centered-geometry.json`)

## H. Learning results

All tables use the full training and validation partitions at the stated endpoint. CE in the optimized-loss tables is scaled by 32. The separate common-metrics table uses ordinary CE. CPU is accumulated training CPU with replay time accounted separately. The archives give wall time, whole-worker peak RSS, all class counts and recalls, confusion matrices, and both loss definitions for every run.

### Seed 42 after one epoch

| Architecture | Objective | Credit | Adaptation | Trainable families | Epochs | Train loss | Validation loss | Validation accuracy | CPU, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense 32 | Max hinge | Full | independent | Head | 1 | 57.207 | 57.477 | 32.34% | 23.3 |
| Dense 32 | Max hinge | Full | independent | Activation + head | 1 | 27.914 | 28.355 | 56.22% | 27.5 |
| Dense 32 | Max hinge | Full | independent | Mixer + head | 1 | 32.006 | 32.013 | 10.38% | 27.6 |
| Dense 32 | Max hinge | Full | independent | Mixer + activation + head | 1 | 31.562 | 31.617 | 13.98% | 37.4 |
| Dense 32 | CE | Full | independent | Head | 1 | 59.486 | 59.744 | 40.24% | 28.1 |
| Dense 32 | CE | Full | independent | Activation + head | 1 | 57.395 | 57.572 | 47.34% | 31.4 |
| Dense 32 | CE | Full | independent | Mixer + head | 1 | 46.224 | 46.265 | 68.10% | 39.1 |
| Dense 32 | CE | Full | independent | Mixer + activation + head | 1 | 46.530 | 46.548 | 67.48% | 42.7 |
| Dense 32 | All-rival hinge | Full | independent | Mixer + activation + head | 1 | 8.705 | 8.775 | 64.70% | 42.7 |
| Dense 32 | CE | Bounded | independent | Mixer + activation + head | 1 | 46.530 | 46.548 | 67.48% | 42.1 |
| Dense 32 | CE | Bounded | independent | Activation + head | 1 | 57.395 | 57.572 | 47.34% | 31.2 |
| Dense 2 × 32 | CE | Full | independent | Mixer + activation + head | 1 | 54.273 | 54.540 | 45.66% | 45.1 |
| Dense 2 × 32 | CE | Bounded | independent | Mixer + activation + head | 1 | 55.495 | 55.865 | 41.10% | 44.5 |
| Sparse 4 × 128 | CE | Full | independent | LUTs + head | 1 | 62.130 | 62.388 | 38.78% | 52.2 |
| Sparse 4 × 128 | CE | Bounded | independent | LUTs + head | 1 | 62.109 | 62.398 | 39.38% | 46.8 |
| Dense 32 | CE | Full | top-one | Mixer + head | 1 | 45.682 | 45.603 | 67.70% | 39.6 |
| Dense 32 | CE | Full | top-one | Mixer + activation + head | 1 | 45.696 | 45.738 | 67.80% | 43.2 |
| Dense 32 | CE | Full | conditional | Mixer + activation + head | 1 | 46.530 | 46.548 | 67.48% | 43.5 |
| Dense 32 | CE | Full | top-one-conditional | Mixer + activation + head | 1 | 45.274 | 45.443 | 67.74% | 43.8 |
| Centered dense 32 | Max hinge | Full | independent | Mixer + head | 1 | 31.090 | 31.203 | 15.40% | 34.6 |
| Dense 32 | CE | Full | greedy | Mixer + head | 1 | 45.801 | 45.863 | 67.60% | 40.8 |
| Dense 32 | CE | Full | greedy | Mixer + activation + head | 1 | 45.327 | 45.348 | 68.44% | 44.4 |

### Seed 42 after five epochs

| Architecture | Objective | Credit | Adaptation | Trainable families | Epochs | Train loss | Validation loss | Validation accuracy | CPU, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sparse 2 × 128 | Max hinge | Consensus | independent | LUTs + head | 5 | 11.235 | 11.676 | 87.74% | 65.1 |
| Dense 32 | CE | Full | independent | Mixer + head | 5 | 114.129 | 114.120 | 9.94% | 172.4 |
| Dense 32 | CE | Full | independent | Activation + head | 5 | 52.193 | 52.291 | 56.68% | 153.6 |
| Dense 32 | Max hinge | Full | independent | Mixer + head | 5 | 31.982 | 31.987 | 10.28% | 127.6 |
| Dense 32 | CE | Full | independent | Mixer + activation + head | 5 | 41.376 | 41.510 | 74.30% | 215.0 |
| Dense 32 | CE | Full | top-one-conditional | Mixer + activation + head | 5 | 27.775 | 27.880 | 85.88% | 226.9 |
| Dense 32 | CE | Full | top-one | Mixer + head | 5 | 27.849 | 28.071 | 85.48% | 165.8 |
| Dense 32 | CE | Full | top-one | Mixer + activation + head | 5 | 28.330 | 28.693 | 84.18% | 223.7 |

### Common objective metrics at the endpoints

| Condition | Epochs | Train accuracy | Validation CE | Validation max hinge | Validation mean margin | Validation ties | Score variance | Largest predicted class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense-hinge-frozen | 1 | 32.05% | 2.3482 | 57.477 | -25.46 | 5.42% | 955.14 | 1338 |
| dense-hinge-activation | 1 | 56.69% | 1.8237 | 28.355 | +4.38 | 3.92% | 149.03 | 736 |
| dense-hinge-mixer | 1 | 10.33% | 2.3012 | 32.013 | -0.01 | 99.04% | 0.15 | 4960 |
| dense-hinge-full | 1 | 13.82% | 2.2815 | 31.617 | +0.38 | 91.50% | 1.96 | 4713 |
| dense-ce-frozen | 1 | 41.06% | 1.8670 | 37.513 | -5.08 | 2.98% | 279.29 | 1379 |
| dense-ce-activation | 1 | 47.62% | 1.7991 | 34.387 | -1.63 | 3.68% | 294.56 | 973 |
| dense-ce-mixer | 1 | 67.60% | 1.4458 | 23.873 | +10.35 | 1.40% | 427.68 | 687 |
| dense-ce-full | 1 | 66.77% | 1.4546 | 24.159 | +10.52 | 1.94% | 414.41 | 705 |
| dense-allrival-full | 1 | 64.53% | 1.5661 | 26.336 | +6.39 | 1.72% | 329.84 | 1153 |
| dense-ce-full-bounded | 1 | 66.77% | 1.4546 | 24.159 | +10.52 | 1.94% | 414.41 | 705 |
| dense-ce-activation-bounded | 1 | 47.62% | 1.7991 | 34.387 | -1.63 | 3.68% | 294.56 | 973 |
| dense2-ce-full | 1 | 46.15% | 1.7044 | 37.501 | -3.90 | 2.56% | 530.77 | 837 |
| dense2-ce-full-bounded | 1 | 41.48% | 1.7458 | 38.424 | -4.97 | 4.14% | 520.12 | 996 |
| sparse4-ce-full | 1 | 39.73% | 1.9496 | 34.620 | -1.19 | 5.34% | 171.81 | 717 |
| sparse4-ce-bounded | 1 | 39.67% | 1.9499 | 34.550 | -1.09 | 5.38% | 169.25 | 728 |
| dense-ce-mixer-top-one | 1 | 67.23% | 1.4251 | 23.442 | +11.17 | 2.16% | 439.78 | 682 |
| dense-ce-full-top-one | 1 | 67.51% | 1.4293 | 23.782 | +11.13 | 1.52% | 448.47 | 713 |
| dense-ce-full-conditional | 1 | 66.77% | 1.4546 | 24.159 | +10.52 | 1.94% | 414.41 | 705 |
| dense-ce-full-top-one-conditional | 1 | 67.50% | 1.4201 | 23.727 | +10.97 | 2.00% | 464.84 | 685 |
| dense-hinge-mixer-centered | 1 | 15.68% | 2.2482 | 31.203 | +0.80 | 83.48% | 8.91 | 4486 |
| dense-ce-mixer-greedy | 1 | 67.16% | 1.4332 | 23.884 | +10.70 | 1.96% | 448.03 | 697 |
| dense-ce-full-greedy | 1 | 68.10% | 1.4171 | 23.487 | +11.59 | 1.98% | 448.94 | 698 |
| sparse2-hinge-consensus | 5 | 88.53% | 1.3084 | 11.676 | +25.33 | 0.88% | 263.76 | 621 |
| dense-ce-mixer | 5 | 9.90% | 3.5662 | 94.039 | -62.04 | 99.86% | 4094.59 | 4991 |
| dense-ce-activation | 5 | 56.57% | 1.6341 | 29.628 | +3.71 | 2.58% | 355.49 | 866 |
| dense-hinge-mixer | 5 | 10.29% | 2.3017 | 31.987 | +0.01 | 99.28% | 0.07 | 4974 |
| dense-ce-full | 5 | 74.32% | 1.2972 | 21.287 | +14.86 | 1.18% | 528.51 | 720 |
| dense-ce-full-top-one-conditional | 5 | 85.63% | 0.8713 | 11.300 | +36.14 | 0.72% | 786.01 | 586 |
| dense-ce-mixer-top-one | 5 | 85.71% | 0.8772 | 11.589 | +35.96 | 0.66% | 777.63 | 579 |
| dense-ce-full-top-one | 5 | 85.08% | 0.8966 | 12.226 | +34.34 | 0.66% | 771.64 | 562 |

### Circuit-seed confirmation

Each seed uses the same data split and order. The circuit initialization is the only seed varied. Results below give validation accuracy and ordinary CE after one epoch.

| Condition | Seed 42 | Seed 43 | Seed 44 | Accuracy range |
| --- | --- | --- | --- | --- |
| dense-hinge-mixer | 10.38% / 2.3012 | 10.04% / 2.2989 | 12.12% / 2.2986 | 2.08 pp |
| dense-ce-mixer | 68.10% / 1.4458 | 62.88% / 1.4939 | 40.52% / 1.8960 | 27.58 pp |
| dense-ce-full | 67.48% / 1.4546 | 63.68% / 1.4958 | 48.02% / 1.8459 | 19.46 pp |
| dense-ce-mixer-top-one | 67.70% / 1.4251 | 68.50% / 1.3920 | 66.74% / 1.4629 | 1.76 pp |

### Five-epoch mixer confirmation

The fixed-activation arms pair circuit initialization and data order on every seed. Each cell is full validation accuracy at an epoch boundary.

| Seed | CE mixer adaptation | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | independent | 68.10% | 64.80% | 30.66% | 17.82% | 9.94% |
| 42 | top-one | 67.70% | 78.32% | 81.80% | 83.98% | 85.48% |
| 43 | independent | 62.88% | 47.04% | 37.36% | 11.38% | 10.16% |
| 43 | top-one | 68.50% | 79.60% | 82.56% | 83.54% | 84.38% |
| 44 | independent | 40.52% | 44.92% | 20.36% | 20.86% | 19.54% |
| 44 | top-one | 66.74% | 79.34% | 83.12% | 83.84% | 85.10% |

### Parameter budgets

Stored bits count Boolean tables and exclude fixed operand indices, serialization overhead and optimizer memory. Centered dense also stores one fixed offset per receiver. All dense heads have 10,240 trainable table bits.

| Architecture | Trainable families | Adjustable bits | Frozen table bits | Total table bits |
| --- | --- | --- | --- | --- |
| Dense 32 | Head | 10,240 | 75,296 | 85,536 |
| Dense 32 | Activation + head | 35,360 | 50,176 | 85,536 |
| Dense 32 | Mixer + head | 60,416 | 25,120 | 85,536 |
| Dense 32 | Mixer + activation + head | 85,536 | 0 | 85,536 |
| Dense 2 × 32 | Mixer + activation + head | 88,640 | 0 | 88,640 |
| Sparse 4 × 128 | LUTs + head | 26,624 | 0 | 26,624 |
| Centered dense 32 | Mixer + head | 60,416 | 50,208 | 110,624 |
| Sparse 2 × 128 | LUTs + head | 18,432 | 0 | 18,432 |

## I. Learning dynamics

The five-epoch selection used the mechanism revealed by the paired
runs. The CE mixer earned a continuation because both common losses
fell and its accuracy kept increasing after update 54. CE activation-only
supplies a comparison with the same loss and a different adjustable
family. The original hinge mixer provides a contrasting stalled state
with abundant parameter changes early in training. The established
sparse shallow trajectory fixes the separate reference. The choice of
combined editable-body continuation also considers actual local
coupling and functional perturbations.

The fixed-probe curves distinguish the stalled immediate hinge
trajectory from a CE mixer that learns useful computation and
subsequently loses it. Independent CE mixer-only reached 68.10% at
update 108 and 74.22% at update 135. It then fell to 64.80%,
30.66%, 17.82%, and 9.94% at the next four epoch boundaries.
From epoch one to epoch five, the same 512 images went from 466
distinct hidden representations and 7 constant coordinates to
one representation and 32 constants. Count-address visits per
receiver rose from 39.2 to 61.6 while occupied adjacent activation
transitions went from 25 to zero across the bank. The mixer was
still moving counts, but the thresholds were no longer producing
distinct outputs on those images. In epoch five the head recorded
126,104 commits, almost all reversals, and validation ties reached
99.86%. Ordinary CE rose from 1.446 to 3.566 while the shared
hinge rose from 23.873 to 94.039. The failure is visible in both
objectives and in the internal computation.

The fixed mixer and editable activation control continued to improve
under CE. Validation increased from 47.34% to 56.68%, with ordinary
CE falling from 1.799 to 1.634. Distinct representations rose from
496 to 512, and mean hidden bit entropy rose from 0.531 to 0.766.
The established sparse shallow reference reached 84.98% after the
first epoch and 87.74% after five. These regimes separate modest
sustained improvement, abrupt saturation, and early useful learning
followed by genuine deterioration.


In the second epoch of CE mixer-only, update 54 installed 38 mixer
edits. At one receiver 14 edits had a summed isolated gain of
19.625 and a joint gain of −0.625. The complete update still
lowered same-batch scaled CE by 0.676 per example. In the fully
editable independent trajectory, epoch three update 54 contained
120 mixer edits at one receiver with isolated gain +105 and
joint gain −11.5. The full objective increased by 3.884 scaled CE
per example, including unfavorable body–head interaction of 1.067
and mixer–activation interaction of 0.180. The monitored updates
show both local damage masked by other changes and harm that
survived global reevaluation.

In the fully editable runs, seed-42 validation finished at 74.30%
with independent edits, 84.18% with top-one mixer edits, and 85.88%
with top-one plus conditional activation fitting. The independent
model had reached 79.40% in epoch four. The two capped models
lowered both common objectives through epoch five. Ordinary CE
finished at 1.297, 0.897, and 0.871, respectively, and max hinge at
21.287, 12.226, and 11.300. In the fixed 512-row snapshot, the
independent, capped, and capped conditional arms retained 307,
377, and 358 distinct hidden representations, with 13, 7, and 7
constant coordinates. Accuracy and representational diversity
measure different properties of these classifiers.

The cap often deferred substantially more entries than it installed.
In the fifth full top-one epoch it committed 1,852 mixer edits and
deferred 195,616 eligibility events. The conditional top-one arm
committed 1,668 and deferred 184,391, with no activation changes
in that epoch. The independent full arm committed 4,690 mixer and
65 activation edits. These counts and the exact epoch-two replay
show selection from extensive supported proposals, alongside
saturation in pressure space. Rare activation commits limit what
the end-to-end comparison establishes about jointly learning both
parameter families.

Circuit seeds 43 and 44 reproduced the main fixed-activation
comparison. Their top-one mixer arms finished at 84.38% and
85.10%, compared with 10.16% and 19.54% using independent edits.
Seed 44 had already diverged by epoch one, at 66.74% versus
40.52%. Seed 42 required the longer continuation to reveal how
misleading its slightly higher independent epoch-one accuracy was.
The capped seed-42 mixer finished at 85.48% with common CE
0.877. Its final accuracy exceeded the corresponding
independent run by 75.54 percentage points.

![Five-epoch trajectories by updates, examples, and CPU](figures/step105-five-epoch-curves.png)

## J. Theoretical synthesis

### Exact evidence and local approximations

Consensus can confound an architectural comparison. It asks for no
opposing sensitive requests, so adding legitimate downstream
consumers makes usable credit harder to obtain. Step 10 found
that normalized signed evidence restored many hidden directions
without fixing the unstable hinge mixer. Step 10.5 changed CE while
holding full-path backward propagation and independent pressure
fixed. The first-epoch rescue therefore comes from different direct
supervision under the same local update machinery. The late
collapse under that pairing shows why first-epoch loss reductions
cannot establish stable dense learning.

Tied scores expose a difference between the supervised objective
and its backpropagated approximation. Max hinge can make most
rival positions individually irrelevant while attaching strong
opposition to a currently exceptional competitor. CE spreads
opposition across rivals in proportion to what an exact single
vote can change. Shared finite changes remain objective-correct
at the terminal votes, but multiplying one-bit effects along
paths does not compute the exact loss of a simultaneous hidden
intervention. Empirically this gives both missing and occasionally
wrong hidden wishes. Consider two sensitive consumers sending
encoded weights +2 and zero with one supporting path each.
The fitted mean is +1. Replacing each nonzero terminal weight
with its signed unit would turn +2 into +16 and give a mean of
+8. Using the magnitude of the weak evidence itself as the path
denominator likewise gives unit strength when it is the only
request. Signed magnitude and supporting path count capture
different information.

Full normalization retains multiplicity per path. For a source
with two positive-sensitivity consumers, suppose one sees three
+16 terminals and the other one −16 terminal. Full fits
\((48-16)/(3+1)=8\) encoded units. Bounded gives the two consumers
equal weight and the result is zero. On a different graph, an
encoded +4 passed through successive equal merges with sensitive
zero-credit branches becomes +2 and then +1. An average of +1 over
three sensitive consumers rounds to zero despite nonzero
unrounded evidence. These differences are useful only insofar as
they fit the exact downstream effects and learning task. Bounded
transmission controls numerical width and leaves architecture-dependent
sensitivity and accumulation work. Better direction recall in the
two-stage dense probe did not imply better validation.

### Allocate executable changes separately from evidence

At a receiver with an exact-one table and initial count zero, each
of three identical active unary edits independently yields the
desired one. Committing all three produces count three and no
gain. A cap protects this case without editing the underlying
credit. With two beneficial disjoint example groups, locally
reevaluating the marginal can reach a larger penalized gain than
a cap of one. Conversely, the single-receiver greedy proof says
only that each accepted step improves the stated local penalized
objective. Receivers share a downstream classifier, so linked
proposals can still interfere through later cells and the head.

For a count table that maps only address one to output one, use
two batch rows, one wished-one and one wished-zero. Start both
rows at count zero. Two proposed mixer edits affect only the
first row, giving it count two. Fitting the original address zero
to one would respond to the old wished-one row and, after the
mixer change, would turn on the wished-zero row. Fitting the new
counts instead can put a one at address two and leave zero alone.
This is the distinction exercised by the mixed-family fixture.
In the measured one-layer CE case, that mechanism competes with
a stronger empirical fact. Very few activation bits cross their
pressure threshold, even when allowed to refit.

An ordinary unary contribution has bipolar coefficient
\(w=U(1)-U(0)\) and offset \(a=U(1)+U(0)\). An ordinary count
therefore obeys \(2c=\sum_j a_j+\sum_j w_j(2x_j-1)\).
If 100 identical zero-valued inputs receive the same rising
active-entry edit, the offset and input-dependent terms each add
+100 to the bipolar count on those examples. Freezing the offset
removes the first term, while a batch concentrated on the same
input value can still move together. Centered MNIST confirms both
mechanisms in actual proposals.

### Relationships retained in the trained executable

Read-only validation replays restore the named entries to their
initial values while keeping all other entries and the trained
head fixed. A newly active dependency starts with a constant unary
table and ends with identity or negation. The restoration changes
the input dependence and the associated count operating point.
The measured effect belongs to the group of restored entries in
this trained circuit.

| Condition | Epoch | Newly active dependencies | Trained accuracy | Restore newly active | Restore all mixer | Restore activation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense-hinge-mixer | 1 | 2394 | 10.38% | 11.36% | 15.00% | Fixed |
| dense-ce-mixer | 1 | 220 | 68.10% | 58.72% | 37.44% | Fixed |
| dense-ce-mixer | 5 | 3694 | 9.94% | 9.94% | 23.44% | Fixed |
| dense-ce-full | 5 | 6475 | 74.30% | 54.48% | 35.88% | 70.34% |
| dense-ce-mixer-top-one | 5 | 2748 | 85.48% | 67.88% | 31.68% | Fixed |
| dense-ce-full-top-one | 5 | 2828 | 84.18% | 66.66% | 34.62% | 84.08% |
| dense-ce-full-top-one-conditional | 5 | 2712 | 85.88% | 62.14% | 33.48% | 85.80% |

The capped mixer acquired 2,748 input dependencies. Restoring
just those contributions reduced validation from 85.48% to 67.88%.
Restoring its entire mixer reduced it to 31.68%, with the trained
head fixed. In the collapsed independent mixer, restoring
3,694 newly active connections left accuracy at 9.94%. The large
dependency count there did not correspond to a useful executable
change in the same replay.

The full conditional model made four fewer correct validation
predictions after its original activation tables were restored,
dropping from 85.88% to 85.80%. The corresponding
drop in the independent full model was 3.96 points. The activation
effect therefore depended on the learned mixer regime. Its endpoint
ablation cannot determine which earlier pressure and executable
changes affected the training trajectory. The two-stage diagnostic
yielded weaker learning than the single-stage model. Useful
input contributions within one receiver bank leave useful
hierarchical computation unresolved.
Frozen representation and kernel probe (archive path `experiments/results/step105-representation-probe.json`)

### Where the packed CPU went

The following instrumented timings use the median of four fixed
512-row training batches from the initial seed-42 full CE model.
They measure separate packed kernel calls and exclude read-only
global replays. The epoch archives also store the observed nested
stage timings, including conditional fitting on active proposals.

| Timed operation | Median CPU per batch |
| --- | ---: |
| Unary masks | 1.241 ms |
| Packed count aggregation | 12.239 ms |
| Occupied-address construction | 0.700 ms |
| Activation lookup | 0.281 ms |
| Local backward sensitivities | 36.210 ms |
| Backward accumulation | 51.262 ms |
| Fixed-point normalization | 25.266 ms |
| Weighted entry evidence | 73.528 ms |
| Inertia processing | 53.587 ms |
| Mixer allocation | 0.183 ms |

Actual conditional fitting consumed 0.522 CPU seconds over 1,668
receiver proposals in the fifth combined epoch. Its full five-epoch
training took 226.9 CPU seconds and 885.0
seconds of accumulated batch wall time. The sparse reference took
65.1 CPU seconds and 147.9
seconds of batch wall time. Shared-host concurrency varied, so the
CPU times better isolate computational cost. The packed footprint
and worker RSS comparisons in Section C address different levels
of memory accounting.

## K. Hypothesis assessment

| Hypothesis | Assessment under these conditions | Evidence |
| --- | --- | --- |
| H10.5.1 Graded supervision | Supported | CE improved frozen-body and mixer-enabled learning with matched credit and pressure. The all-rival hinge control supports the value of broader supervision. CE activation-only lost accuracy even while lowering ordinary CE. |
| H10.5.2 Scalable backward credit | Supported for numerical width and some workloads. Quality at depth remains unresolved. | Fixed transmitted width held in the depth-40 comparison. One-layer training was exact, and the four-layer sparse pair had nearly identical CE at lower CPU. The two-layer dense degradation and mixed frozen precision limit a broader claim. |
| H10.5.3 Separation of credit and plasticity | Supported | A packed finite weight can survive fitting while a distinct proposal rule limits edits and retains pressure for eligible deferred entries. Controlled replay measures the resulting redistribution of executable changes. |
| H10.5.4 Coherent mixer adaptation | Supported | Top-one attained 84.38%–85.48% with the mixer-only body after five epochs. The independent pairs finished at 9.94%–19.54%. Exact replays show why simultaneous eligibility can overstate useful collective movement. |
| H10.5.5 Parameterization geometry | Supported for the displacement mechanism and transient benefit. A durable learning benefit is unresolved. | In the ordinary hinge proposal roughly half of the absolute component shift was offset. Centering delayed saturation while large input-dependent shifts continued, and changed initial crossing parity as well. |
| H10.5.6 Infrastructure synergy | Unresolved for consistent gains from jointly learning both families. | The full combined arm reached 85.88% on seed 42, 0.40 points above the capped fixed-threshold arm, and restoring its original activation gave 85.80%. The mixed readouts show useful adjustable contributions and leave the size and reliability of the activation benefit unresolved. |

## L. Minimal supported methodology

Use CE finite-intervention evidence, full signed path normalization,
and one eligible mixer edit per receiver with the original pressure
threshold. This combination sustained one-layer mixer learning across
three seeds with the original threshold activations fixed. When
activation must remain editable, ordinary activation pressure with the
capped mixer reached 84.18% at five epochs on seed 42. Conditional
activation remains an optional refit with a measured one-seed benefit.
The matched one-layer bounded control permits the same learned
executable where its weights agree with full normalization. At depth,
treat the bounded choice as a separate empirical comparison.

Retain greedy reconsideration and centered aggregation as diagnostics.
The strongest measured five-epoch sparse reference reached 87.74%
and used substantially less CPU. The dense result establishes that
Lookup → Count → Lookup can learn useful contribution structure
under this supervision and allocation policy.

## M. Reproduction and limitations

The Step 10 reference is preserved at repository tag `step10-research`
(commit `4dfd671`). The training process used CPython 3.14.7 on
Linux x86-64, kernel 6.8.0-1071-gcp, glibc 2.39, and four logical CPUs.
The implementation is Python. The main sweep outputs record the
actual worker count, process start method, order and validation hashes,
summed process CPU, wall-time measurements, and per-worker peak RSS.
A worker's process high-water mark can include earlier configurations.
Checkpoint replays and fixed monitoring evaluations are accounted for
separately from training. Different sweep concurrency affects wall
time. The learned executable and pressure state agreed in the
resume test and in the exact single-layer graded parity controls.

Run from the `step105-research` checkout with the four MNIST IDX gzip files in
`data/mnist`. The training runners read the original training
partition only. The official test images and labels were held out.
Python's standard library suffices for the learner and probes.
Matplotlib is used only for plotting.

```bash
set -e
repro=artifacts/step105-reproduction
mkdir -p "$repro/checkpoints/epoch1" "$repro/checkpoints/epoch5"

one() {
  local archive="$1"
  shift
  python -m experiments.step105_learning "$@" --epochs 1 --workers 2 \
    --probes --resume --checkpoints-dir "$repro/checkpoints/epoch1" \
    --models-dir "$repro/models/epoch1" --output "$repro/$archive.json.gz"
}
five() {
  local archive="$1"
  shift
  python -m experiments.step105_learning "$@" --epochs 5 --workers 2 \
    --probes --resume --checkpoints-dir "$repro/checkpoints/epoch5" \
    --models-dir "$repro/models/epoch5" --output "$repro/$archive.json.gz"
}

one loss --stage loss
one credit --stage credit
one mixer --stage mixer
one coherence --stage coherence
one allrival --condition dense-allrival-full
one centered --condition dense-hinge-mixer-centered
one greedy --condition dense-ce-mixer-greedy --condition dense-ce-full-greedy
one confirmation --seed 43 --seed 44 --condition dense-hinge-mixer \
  --condition dense-ce-mixer --condition dense-ce-full --condition dense-ce-mixer-top-one

for condition in dense-ce-mixer dense-ce-activation dense-hinge-mixer \
    dense-ce-full dense-ce-full-top-one-conditional dense-ce-mixer-top-one dense-ce-full-top-one
do
  cp "$repro/checkpoints/epoch1/$condition-42.json.gz" "$repro/checkpoints/epoch5/"
done
five sparse-reference --condition sparse2-hinge-consensus
five long-partial --condition dense-ce-mixer --condition dense-ce-activation --condition dense-hinge-mixer
five long-combined --condition dense-ce-full --condition dense-ce-full-top-one-conditional \
  --condition dense-ce-mixer-top-one
five long-top-one --condition dense-ce-full-top-one
for seed in 43 44
do
  for method in dense-ce-mixer dense-ce-mixer-top-one
  do
    cp "$repro/checkpoints/epoch1/$method-$seed.json.gz" "$repro/checkpoints/epoch5/"
  done
  five "long-confirmation$seed" --seed "$seed" --condition dense-ce-mixer \
    --condition dense-ce-mixer-top-one
done

python -m experiments.step105_objective_probe --output "$repro/objective-probe.json.gz"
python -m experiments.step105_credit_probe --output "$repro/credit-probe.json.gz"
python -m experiments.step105_adaptation_probe --output "$repro/adaptation-kernel.json"
python -m experiments.step105_offset_probe --output "$repro/early-offset.json"
python -m experiments.step105_centered_probe --output "$repro/centered-geometry.json"
python -m experiments.step105_coherence_probe --output "$repro/coherence-replay.json.gz"
python -m experiments.step105_deferred_probe \
  --checkpoint "$repro/checkpoints/epoch1/dense-ce-mixer-top-one-42.json.gz" \
  --compare-with "$repro/checkpoints/epoch5/dense-ce-mixer-top-one-42.json.gz" \
  --output "$repro/deferred-probe.json"
python -m experiments.step105_representation_probe --models "$repro/models" \
  --output "$repro/representation-probe.json"

python -m experiments.step105_curves "$repro"/{loss,credit,mixer,coherence,allrival,centered,greedy,confirmation}.json.gz \
  --kind loss --figure "$repro/loss-curves.png" --data-out "$repro/loss-curves.json"
python -m experiments.step105_curves "$repro"/{sparse-reference,long-partial,long-combined,long-top-one,long-confirmation43,long-confirmation44}.json.gz \
  --kind long --figure "$repro/five-epoch-curves.png" --data-out "$repro/five-epoch-curves.json"
python -m unittest discover -s tests
python3.12 -m unittest discover -s tests
```

The continuation command checks circuit, threshold, dataset, and prefix
order metadata when loading a checkpoint. Every complete minibatch
in the saved history contributes to the accumulated update and flip
records. To resume an interrupted continuation, rerun the same `five`
command with its existing checkpoint directory. One long sweep was
resumed from these saved epoch states after interruption. If interrupted
within an epoch, the runner repeats it from the last complete checkpoint.
A fresh comparison can use a new reproduction directory.

[Seed-42 and cross-seed measurements](../../experiments/results/README.md),
machine-readable one-epoch curves (archive path `experiments/results/step105-loss-curves.json`),
machine-readable five-epoch curves (archive path `experiments/results/step105-five-epoch-curves.json`),
saved executable models (archive path `experiments/results/step105-models/README.md`),
pressure-bearing training checkpoints (archive path `experiments/results/step105-checkpoints/README.md`)

All 204 unit tests passed on Python 3.14.7 and 3.12.3. They exercise
the old executable behavior and max-hinge values, scalar exact
finite differences and packed credit, support and rounding, centered
count coordinates and sensitivities, deferred pressure, greedy
marginals, frozen proposals and simultaneous commits, and
checkpoint resume with pressure and cumulative flip history.

The cost and agreement diagnostics sample fixed input rows and frozen
states. Exact replays override particular signals or executable
subsets with the remaining program fixed. They do not discover a
causal decomposition into individual learned edges or rule out
co-adaptation with a trained head. CE uses the same temperature and
Q16 rounding throughout. The controlled center changes intervention
address parity in addition to freezing offsets, and was run only for
ordinary hinge mixer learning. Step 10.5 added one two-stage dense
shape and used one existing deeper sparse shape to test propagation.
The brief's emphasis on controlled comparisons limits inferences
about additional architectures, data, β values, and domains.
The greedy and centered comparisons were one-epoch controls.
No combined greedy–conditional arm, varied temperature, alternate
pressure threshold, or additional depth family was needed to
compare the hypotheses tested here.
