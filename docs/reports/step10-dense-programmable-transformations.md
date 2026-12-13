# Step 10 — Dense programmable transformations

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Implementation

A dense receiver learns a unary Boolean function on each available source
and an independently programmable function of the resulting count:

\[
v_{ij}=U_{ij}(x_j),\qquad
s_i=\sum_j v_{ij},\qquad
y_i=T_i(s_i).
\]

The unary choices are constant zero, identity, negation, and constant
one. Equivalently, each receiver computes
\(s_i=b_i+\sum_j W_{ij}x_j\), with
\(W_{ij}=U_{ij}(1)-U_{ij}(0)\in\{-1,0,1\}\) and
\(b_i=\sum_j U_{ij}(0)\). The signed coefficients and the offset are
coupled by the two-bit encoding. The two constant choices remove
the source's functional dependency while keeping separate trainable
entry bits. In inference the same score is a masked Hamming match
against the active identity/negation prototype plus the count of
constant-one connections.

A receiver with fan-in \(n\) stores \(2n\) mixer bits and \(n+1\)
valid activation entries. At MNIST fan-in 784, widths 16, 32, and 64
store 37,648, 75,296, and 150,592 body bits. The common LUT-3 head
adds 10,240 bits. The adjustable word contains only the families
being trained. Frozen parameters stay executable and can transmit
credit. The version-5 model payload stores both executable families
and their adjustability flags. Inference uses the stored functions
and needs no pressure or backward cache.

### Packed execution and fitting

A receiver computes Boolean contributions from the input masks,
keeps constant-one votes as an integer offset, and adds all other
votes into batch-packed count planes. It traverses occupied count
addresses to form packed row masks. Those masks give the forward
lookup and entry-level activation evidence. The forward trace caches
the count state for fitting and backward propagation. It reconstructs
a connection's contribution from its input and unary code when
needed.

For a contribution currently equal to zero, its signed difference
is \(D^0=T(s+1)-T(s)\). For a contribution currently equal to one
it is \(D^1=T(s)-T(s-1)\). The two masks are constructed once per
receiver from the occupied count addresses. At the endpoints, the
impossible adjacent probe is empty. Multiplying the selected
difference by the unary sensitivity gives the exact local derivative
with respect to the source signal. The derivative is zero for constant
connections.

For a unary input pattern \(p\), the fitting evidence is
\(g_p=\sum_{x:x_j=p}w_i(x)D^{U_{ij}(p)}_i(x)\). Weighted or ordinary
packed popcounts calculate it without decoding every example. An
activation bit gets \(\sum_{x:s_i=k}w_i(x)\). A constant unary can
therefore establish a dependency even when it currently sends no
source credit. Conversely, locally flat activation regions can block
contribution evidence. Both families use the same existing integer
inertia, calculate all proposals from the same frozen executable,
and commit simultaneously. Exact isolated local evidence is a
surrogate for contribution to the downstream multiclass objective.

### Experimental protocol

The inputs are the existing 55,000/5,000 stratified MNIST split,
binarized at 128. Every epoch has 107 batches of 512 and a final
batch of 216 images. Split seed 42 and first order seed 4201 preserve
the historical first epoch. The five-epoch study uses shared
subsequent order seeds 4202–4205. It preserves all executable bits
and pressure across the boundaries. Quarter-epoch validation and
fixed training-probe measurements accompany full end-of-epoch train
and validation scores. The objective uses margin 32, ten class
populations of 128 votes, and the existing smallest-class-index
tie rule. The official test split remains reserved.

Primary runs use \(H=32\) for every adjustable parameter. Normalized
runs preserve the same scale under \(Q=16\), with encoded threshold
512. The immediate-update ablation uses strictly opposing evidence
with no pressure memory. Primary dense training omits exporting
credit to external inputs because there is no upstream trainable
node to fit. Full-input read-only probes and integration tests
verify this optional cutoff leaves all executable evidence unchanged.

<!-- The five-epoch selection rule was set before extending the dense runs. -->
### Five-epoch selection rule

The sparse shallow consensus and ordinary deep signed-normalized
controls were fixed before the dense screen. The dense panel retains
an activation-only condition with sustained early loss improvement,
a mixer-only condition to test the recovery of intrinsic dependencies,
and a fully programmable condition with bounded credit. Its deeper
sequential arm tests whether an early deficit persists with more
exposure. A contrasting skip architecture makes it possible to
separate that question from the effects of repeated information access.
The parity control represents a mechanism with nearly universal local
sensitivity and experimentally little executable response. These
roles and the direction and activity diagnostics determined the
panel. The validation rank at a single checkpoint was one observation
within those trajectories. All selected continuations retain their
original first-epoch pressure. The near-budget full sequential and
accumulating arms probe two distinct negative regimes. The residual
activation-only arm was added after its smaller vote perturbations
and consistent sampled loss reductions distinguished it from its
matched-width sequential control.

## B. Mixer and activation learning

The seed-42 screen used 32 hidden receivers, identical initial mixer
words across the activation families, and identical complete initial
executables within each four-way ablation. All heads remained adjustable.
Thresholds started at count 392, parity at odd counts, and random
activation entries were independent fair bits. The trainable versions
could reach every table over the valid count addresses.

| Initial activation | Frozen body | Mixer only | Activation only | Both families |
| --- | ---: | ---: | ---: | ---: |
| Threshold | 32.34% | 11.38% | 51.42% | 19.10% |
| Parity | 10.34% | 10.34% | 10.34% | 10.34% |
| Random | 11.54% | 11.54% | 13.16% | 12.94% |

Threshold activation-only steadily improved classification through the
first epoch. Its final validation loss was 30.39, compared with 57.48
for fully frozen threshold features. At the same time, the threshold
mixer-only arm reached loss 31.81 with 88.92% ties and 4,607 of 5,000
predictions assigned to a single class. Activation-only finished with
5.32% ties and no class receiving more than 770 predictions. Margin
loss near the tied-score baseline can therefore coexist with poor
recognition.

In the threshold ablations, mixer-only executed 3,366 mixer flips.
Activation-only executed 158 activation flips. Full learning executed
5,005 mixer flips and 99 activation flips. The ability to reach more
functions through simultaneous changes did not produce the strongest
representation in this screen.

None of the parity arms changed a dense bit. In full learning, an
average of 32,385 out of 50,176 mixer entries and 208 out of 25,120
activation addresses still received nonzero evidence per batch.
Roughly 3,214 mixer entries carried positive pressure on the
average batch, with evidence insufficiently persistent to reach the
threshold on any entry. The random mixer-only executable also matched
its frozen control despite a mean 27,490 mixer entries receiving
evidence. The parity case distinguishes high adjacent sensitivity
from useful temporal accumulation. The random case distinguishes
initial nonmonotonicity from a useful receiving geometry.

The early two-stage sequential tests finished at 9.84% for threshold
and 9.74% for random under consensus. The threshold run tied on
99.76% of validation rows, while the random run tied on 14.00%.
Both were weak classifiers with distinct failure signatures.

![One-epoch training-probe and validation loss](figures/step10-screening-curves.png)

Each panel uses the same fixed training probe at every checkpoint.
The margin loss of newly sampled training minibatches remains a
separate record.

## C. Backward credit

On a shared frozen batch of 512 images at initialization, strict
consensus frequently abstained where exact forced values had clear
effects. The exact directions below compare the end-to-end multiclass
loss after forcing a signal, contribution, or selected bit to either
value. Signal and contribution rows count example-level decisions.
Activation-entry rows compare evidence summed over the examples at
that address.

| Frozen start and sample | Exact nonzero | Consensus correct | Signed–normalized correct |
| --- | ---: | ---: | ---: |
| One-stage threshold, receiver signals | 908 | 2 | 843 |
| One-stage threshold, contribution values | 108 | 0 | 105 |
| One-stage threshold, activation entries | 35 | 0 | 32 |
| Two-stage threshold, receiver and upstream signals | 2,560 | 18 | 2,165 |
| Two-stage threshold, contribution values | 399 | 2 | 347 |
| Two-stage threshold, activation entries | 146 | 0 | 127 |

At initialization the one-stage signed–normalized signal precision
was 92.54%. It sent 911 nonzero wishes, including 45 wrong directions
and 23 false requests where the exact difference was zero. The 20
missing nonzero directions are distinct from wrong-direction
requests. The two-stage probe reached peak signed magnitude 131 and
active mass 291 across the packed backward pass. These multiplicities
include correlated computational paths. In the final collapsed
one-stage threshold consensus executable, signed normalization
recovered 94.50% of the sampled exact receiver directions, while
precision was only 61.05%. An approximate direction could agree or
disagree with the actual objective even if the local contribution
derivative was calculated exactly.

On the seed-42 activation-only run, normalized fitting improved
validation from 51.42% to 56.22% and loss from 30.39 to 28.36.
For threshold mixer-only and full training, the same rule produced
10.38% and 13.98%, compared with 11.38% and 19.10% under consensus.
On random full training, normalization raised validation from 12.94%
to 19.38% and reduced hinge loss from 41.08 to 34.92. The frozen
direction probe establishes that normalized evidence can reach
connections that consensus misses. The endpoint comparisons
separate this benefit from the compatibility of the resulting
simultaneous executable edits.

## D. Optimization geometry

Each actual replay below rescored one proposal several ways from the
same frozen executable and inputs. The reported differences are the
total downstream margin loss on that minibatch. Positive interaction
is excess loss relative to the sum of the separate exact effects.
The dense head is grouped with head edits in every such test.

| Actual consensus update | Mixer only | Activation only | Head only | Mixer and activation | Full update | Mixer–activation interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-stage threshold full, update 9 | −547 | −236 | +239 | −547 | −229 | +236 |
| Two-stage threshold full, update 4 | −15 | −1,115 | +1,160 | −1,012 | +970 | +118 |

On the first row, one receiver accounted for all 368 changed mixer
bits and two activation changes. On the old receiver inputs, the
mixer edits caused 166,163 changed contribution values across 512
rows, averaging 325 changes per row. All changes reinforced net
count displacement. The ratio of absolute displacement to the number
of changed contribution values was one. Their local weighted
mixer–activation interaction was +23 ordinary evidence units. An
unconstrained conditional fit of the activation on the proposed
counts could reduce that local cost by another 18 units. The
inertia-constrained refit produced zero additional improvement.
A read-only fit here illustrates how changed counts move examples
among addresses, altering the meaning of edits at the old addresses.

The two-stage example had +822 body–head interaction. A targeted set
of three final-hidden-stage receiver updates was 29 loss units
better together than the sum of its exact isolated effects. The
within-receiver, between-receiver, and body–head diagnostics
therefore measure different interactions. A reinforcing count move
can be useful or disruptive depending on the activation and
downstream state. Density alone supplies no bound that would make
the global commit smooth.

The focused immediate-fit ablation increased threshold mixer flips
from 3,366 to 15,049, including 86 consecutive reversals. Validation
fell to 9.88% with 99.98% ties. Its first batch made 166,578
reinforcing contribution changes in one sampled receiver and shifted
the count by as much as 392 on a row. Under normalized full threshold
training, mixer flips increased from 5,005 to 28,607, even though each
fitting wish was bounded to one ordinary unit. Recovering many
previously missing wishes can raise total pressure while individual
weights shrink.

The one focused centering control addressed initial threshold
saturation. On the first training batch, each mixer-only receiver
initialized its fixed threshold at the lower median of its count
distribution. With signed–normalized credit held fixed, the endpoint
increased from 10.38% to 16.18% and loss moved from 32.01 to 30.78.
It still assigned 4,656 of 5,000 validation predictions to one class.
Its quarter checkpoints after update 54 were effectively flat.
A predetermined count calibration opened some useful paths and
left the simultaneous mixer update problem substantially intact.

An exact replay at updates 54, 81, and 108 verified that the
threshold activation-only arm changed 2.61%, 1.03%, and 0.39%
of output vote positions. Those updates each lowered their own
batch loss, by 0.37, 0.47, and 0.64 per example. The full threshold
arm changed only 0.22%, 0.03%, and 0.005%, with class-loss changes
close to zero. The small perturbations of the full arm accompanied
stagnation. The activation-only arm retained productive small edits.

## E. Architectural composition

The sequential case exposes the immediately preceding bank. The
accumulating case exposes all earlier banks and raw inputs to each
receiver, with the same final-bank-only head. The residual case
combines each learned transform with its preceding bank by XOR at
blocks two through four. It preserves width. An XOR correction can
still cause distinct input states to collide.

All of the following composition comparisons used threshold
initialization and signed–normalized credit. The fixed head, batch
and objective were identical within each comparison.

| Composition | Trained families | Adjustable bits | Stored bits | Validation accuracy | Validation loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Sequential 2×32 | Both | 88,640 | 88,640 | 11.32% | 44.86 |
| Sequential 4×32 | Both | 94,848 | 94,848 | 10.54% | 49.25 |
| Accumulating 4×32 | Both | 329,856 | 329,856 | 9.50% | 32.02 |
| Accumulating 4×9 | Both | 96,406 | 96,406 | 9.84% | 32.01 |
| XOR residual 4×32 | Both | 94,848 | 94,848 | 23.44% | 36.51 |
| Sequential 2×32 | Activation | 36,416 | 88,640 | 9.68% | 51.59 |
| Sequential 4×32 | Activation | 38,528 | 94,848 | 10.06% | 56.58 |
| Accumulating 4×9 | Activation | 38,986 | 96,406 | 10.98% | 32.05 |
| XOR residual 4×32 | Activation | 38,528 | 94,848 | 25.70% | 34.36 |

Four fully programmable sequential stages changed 17,211
connections' active/inactive status between initialization and
the endpoint, while the net active count moved only from 14,052
to 14,031. In the width-32 accumulating final bank, the endpoint
had 12,591 nonconstant dependencies on the 25,088 potential raw
slots, and 515, 527, and 514 on its three 1,024-slot learned
banks. About 89% of nonconstant dependencies still came from raw
pixels. Its sampled updates 54 and 108 produced zero functional
output changes, despite substantial endpoint dependency turnover.

At nearly matched bits the activation-only accumulating and
sequential arms remained near chance through different dynamics.
The accumulating arm had 38 activation addresses ever modified and
no dense-output changes on its five sampled updates. At the end,
interventions on sampled earlier stages changed margin loss on
5 of 1,536, 5 of 2,048, and 1 of 2,048 signal–example positions.
The corresponding initial values were 102, 156, and 150. The
final-stage sample still changed loss at 844 of 1,024 positions.
Local sensitivity through some downstream path can survive while
the actual influence on the class margin fades. In the four-stage
activation-only sequential arm, a change on 1.04% of first-stage
output rows at update 54 grew to 29.19% at the fourth stage and
30.64% of head vote positions. Its exact batch loss rose by 200.

The residual arm improved the validation endpoint with either
parameter policy at the same depth and width as sequential.
In the residual activation-only run, all five monitored updates
reduced exact loss and each changed at most 2.52% of head vote
positions. The residual intermediate banks showed 451 distinct
probe representations with no constants both before and after
training. Their structural sensitive paths were already available
at initialization. In the full normalized residual arm, 31 of 32
final skip coordinates still had a union-sensitive depth of seven
operations, versus 32 at the start. This supports a useful shortcut
and leaves the formation of newly learned long chains unresolved.

The full width-32 accumulating model kept 490, 475, and 427
distinct early patterns while its last bank fell from 389 to seven
and ended with 28 constants. Locally sensitive edges from learned
banks to its last stage decreased from 1,213 to 215. Exact forced
early-feature margin effects fell from 1,828 to 197 of 6,144
sampled signal–example positions. In the 4×9 full accumulating
control none of the eleven sampled early signals affected final
margin loss after the epoch. The same accessible hierarchy can
support many potential edges with little confirmed downstream
use.
## F. Width and effective capacity

The full threshold-normalized one-layer arms increased receiver width
while holding raw fan-in at 784. The parameter counts include the
unchanged trainable classification-head budget.

| Dense width | Adjustable bits | Validation accuracy | Validation loss | Training CPU | Mixer flips in epoch 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 47,888 | 9.88% | 31.99 | 21.42 s | 6,400 |
| 32 | 85,536 | 13.98% | 31.62 | 32.51 s | 28,607 |
| 64 | 160,832 | 19.32% | 52.27 | 56.20 s | 150,299 |

At actual update 54, targeted receiver samples for widths 16, 32,
and 64 retained 100%, 88.87%, and 48.53% of changed contribution
values as net absolute count displacement. The complete executable
changes rewrote 0.037%, 1.086%, and 28.397% of the head's vote
positions, respectively. At width 64, the update-108 sample retained
92.92% of its sampled count changes and altered 20.71% of head vote
positions. Its update-81 class loss rose by 5.90 per example on the
observed minibatch. Width increased cancellation on one sampled
proposal while its full updates could remain large. Prediction
accuracy and hinge loss also ranked these widths differently. The
observations give no monotone scaling relation.

Sparse single-layer LUT-5 bodies reached 68.16% at matched width
32 with 11,264 bits and 9.93 training CPU seconds. At the dense
width-32 budget of 85,536 bits, the sparse width-2,353 body reached
72.14% in 57.31 CPU seconds. Its accuracy was 76.82% at update 81
while its validation hinge loss continued to improve through the
end. The strongest one-layer dense arm used 35,360 adjustable bits,
50,176 frozen unary bits, and 21.60 training CPU seconds to reach
56.22%. For a comparison that charges frozen executable storage,
that arm shares the same stored bit budget as the sparse
width-2,353 model. The width-matched sparse control used less
training CPU than this dense arm and surpassed its validation
accuracy. Receiver width, editable capacity, stored capacity, and
achieved compute are distinct axes in these comparisons.

At roughly 10 training CPU seconds, the width-32 sparse control
finished at 68.16% and loss 24.30. The dense normalized activation
arm had reached 54.96% and loss 28.73 by 10.76 seconds. The
parameter-matched sparse control reached 58.34% and loss 37.58
at 14.32 seconds, while the dense consensus activation-only
endpoint at 14.29 seconds was 51.42% and loss 30.39.
The near-CPU-matched data preserve the tradeoff between
accuracy and hinge loss early in training.

The dense-head trial replaced each of the 1,280 votes with a
receiver over the same width-16 hidden bank. Both readouts ended
at 9.88%. The sparse and dense heads used 47,888 and 100,368 total
bits, 21.42 and 37.95 training CPU seconds, and validation losses
31.99 and 32.02. The dense head and its body together executed
83,721 mixer and 27,329 activation flips. A dense readout supplied
more adjustable computation without rescuing this hidden
configuration. Its output representation on the frozen 512-row
probe fell from 264 distinct vote vectors to three, and 935
of 1,280 votes ended constant on that batch.

At the full normalized width-16, 32, and 64 endpoints, the number
of distinct hidden patterns in the 512-row probe was 4, 27, and
512. Wider hidden bodies could preserve information while their
updates and class losses remained mixed. This separates avoidance
of representation collapse from successful recognition.
## G. Five-epoch learning dynamics

The continued runs processed 275,000 labeled examples in 540
global updates, including the same first epoch as the short
screen. The curve figure shows validation and the same fixed
2,048 training examples at quarter-epoch checkpoints. The
machine-readable curves also carry cumulative examples and
training CPU. A loss on the current minibatch is a separate
per-update diagnostic.

![Five-epoch training and validation trajectories](figures/step10-five-epoch-curves.png)

| Circuit and learning control | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse-shallow | 84.98% | 87.18% | 87.64% | 87.60% | 87.74% | 11.68 |
| sparse-deep-normalized | 59.52% | 80.06% | 84.20% | 85.46% | 86.44% | 11.35 |
| threshold-activation-normalized | 56.22% | 61.58% | 61.20% | 63.66% | 62.62% | 25.67 |
| parity-full | 10.34% | 9.44% | 10.24% | 10.98% | 10.30% | 33.52 |
| random-full-normalized | 19.38% | 16.36% | 15.62% | 17.58% | 16.78% | 33.54 |
| threshold-mixer-centered-normalized | 16.18% | 16.18% | 16.16% | 16.16% | 16.16% | 30.70 |
| seq4-threshold-full-signed-normalized | 10.54% | 9.16% | 11.28% | 9.44% | 11.62% | 47.51 |
| accum4-budget-threshold-full-signed-normalized | 9.84% | 9.86% | 9.86% | 9.86% | 9.88% | 32.01 |
| res4-threshold-activation-signed-normalized | 25.70% | 23.26% | 25.00% | 25.92% | 25.18% | 33.31 |

The ordinary deep sparse control gained 20.54 percentage points
in its second epoch alone. After five epochs its loss was 11.35,
slightly below the shallow sparse control's 11.68, although its
86.44% accuracy remained below 87.74%. The shallow sparse control
used 71.84 training CPU seconds and the deep sparse control used
252.05. The one-epoch comparison had substantially understated
the learning potential of the normalized sparse deep reference.
The replayed deep sparse mean vote perturbations on monitored
updates in epochs one through five were 1.41%, 4.08%, 2.06%,
1.82%, and 1.05%. Mean same-batch loss changes per example
were −0.67, −0.84, −0.67, −0.56, and −0.34. By epoch five it
retained small and productive changes.

Dense threshold activation-only learning reached 62.62% at the
final update, with 63.07% training accuracy and validation loss
25.67. It had reached 63.66% at epoch four. The final loss continued
to improve despite that accuracy fluctuation. Approximately five
activation bits still changed per update in epoch five, and 406
distinct addresses were modified at least once across its
25,120 adjustable activation entries by the end. Its low rate of
table changes accompanied ongoing learning.

The centered threshold mixer-only arm finished at 16.16% and
30.70 loss. Mean mixer flips fell from 55.06 to 0.03 per batch,
while about 1,982 mixer entries still received nonzero evidence
on an average fifth-epoch update. None of the five monitored
fifth-epoch updates changed a vote or the exact batch loss.
This condition settled into a weak executable despite receiving
ongoing evidence. Parity also remained weak, with no changes to
its 75,296 body bits in 540 updates. Its improved margin loss came
from head learning.

The fully programmable random-initialized arm had a weaker
accuracy endpoint after continuation, 16.78% versus 19.38%, while
validation loss decreased from 34.92 to 33.54. Ties rose from
23.70% to 42.96%. Average epoch-one body turnover was 98.47 mixer
and 1.01 activation edits per update. The fifth epoch changed
neither family, despite approximately 41,133 mixer entries
receiving nonzero evidence on an average batch. The readout
still changed 5.50 table entries per update in that fifth epoch.

The matched-width residual activation-only arm ended at 25.18%,
close to its 25.70% first-epoch accuracy. Its validation loss
improved from 34.36 to 33.31, with a transient rise to 45.79 in
epoch two. The high reuse of its preserved state was therefore
compatible with a much weaker classifier than the one-layer
activation-only condition.

At similar executable budgets, the long fully programmable
sequential and accumulating four-stage arms ended at 11.62%
and 9.88%. On the sequential arm's five monitored epoch-five
updates, 40.60–43.84% of head vote positions changed. Three of
those five updates increased exact batch loss. Its mean mixer flips
rose from 799 to 1,414 per update. The accumulating arm changed no votes on its five monitored epoch-five
updates and assigned 4,998 validation rows to one class.
This repeats the contrast between an unstable sequential
executable and a largely inactive accumulating solution. Neither
regime was explained by too short an evaluation window alone.

## H. Activation and connection specialization

The loaded-model diagnostic uses the same 512 training rows for
initial and final representations. At threshold initialization,
7 of 32 receivers were constant on those examples. Only 3.03% of
row-valid adjacent count boundaries were sensitive. Half of the
unary connections were nonconstant, and 39.88% of all potential
connections were locally sensitive on at least one probe row.

| One-stage threshold consensus | Distinct representations | Constant receivers | Adjacent sensitivity | Activated / removed dependencies |
| --- | ---: | ---: | ---: | ---: |
| Shared initialization | 451 | 7 | 3.03% | |
| Mixer only, end of epoch | 16 | 23 | 0.14% | 1,722 / 1,638 |
| Full, end of epoch | 34 | 18 | 0.59% | 2,086 / 2,015 |
| Activation only, end of epoch | 511 | 1 | 13.82% | 0 / 0 |

The threshold activation-only table variation averaged 2.75
transitions after training, compared with one initially. Sixteen
final receiver tables differed from the nearest threshold on the
observed count support. Four of those matched an interval or its
complement exactly. Across the whole layer, the nearest threshold
disagreed on 35.97 probe rows per receiver on average, while the
nearest interval or complement disagreed on 15.78. Unvisited
addresses are treated separately from this empirical shape measure.
For random full activation tables, the closest interval or
complement still disagreed on 119.31 rows per receiver. A closest
shape label supplies little evidence of specialization when
its mismatch stays large.

Parity starts had 512 distinct representations, no constants and
about one bit of mean feature entropy. They retained these properties
while validation stayed near chance under consensus. The two-stage
random screen also preserved all 512 sampled distinctions in both
layers at chance accuracy. The two-stage threshold screen ended
with only four distinct representations and 29 constant outputs
in each 32-receiver layer. These probes demonstrate both
representational saturation and the limits of representation
uniqueness as an indicator of learning.

After five epochs, the normalized one-stage activation-only
arm still had 511 distinct representations and no constant
receivers on the frozen probe. Mean activation variation was
1.94 transitions. The unchanged projections visited a mean
32.84 out of 785 count addresses per receiver on those rows
throughout the probes. The centered mixer-only arm visited more
addresses, 49.75 per receiver at the endpoint, while its
representations shrank to eight distinct patterns and 27 constant
features. Address access alone cannot determine whether those
states have useful interpretations.

In the residual activation-only run, every activation bit in the
first three hidden transforms ended at its initialization.
Eighteen entries in the fourth transform differed. Mean adjacent
sensitivity in that final transform rose from 14.46% to 19.67%
on the fixed rows. The measured change was concentrated at the
end of an already available representation path.

## I. Computational efficiency

The kernel benchmark uses frozen uniform packed inputs and seeded
integer weights in ([-16,16]). Each number is a median of five CPU
measurements. The phase timings below run the modeled receiver
operations independently of MNIST class scoring and cross-receiver
credit aggregation.

| Rows | Fan-in | Width | Packed forward | Ternary backward and fitting | Weighted backward and fitting | Optimizer transition |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 4 | 0.080 ms | 0.116 ms | 0.522 ms | 0.153 ms |
| 216 | 128 | 4 | 0.362 ms | 0.586 ms | 2.506 ms | 1.101 ms |
| 512 | 128 | 4 | 0.413 ms | 0.368 ms | 1.615 ms | 0.634 ms |
| 512 | 784 | 4 | 1.696 ms | 2.042 ms | 8.226 ms | 4.071 ms |
| 512 | 784 | 16 | 6.969 ms | 9.193 ms | 45.334 ms | 25.414 ms |
| 512 | 784 | 32 | 13.834 ms | 18.997 ms | 108.160 ms | 53.087 ms |

Packed forward plus weighted fitting took 0.60 ms at the smallest
fixture and 2.87 ms at the 216-row fixture. The scalar references
took 2.08 and 33.03 ms on the same inputs. They checked exact
counts, outputs, sensitivities, and evidence. Within the width-32
weighted probe, 64 requests for sensitivity during backward
propagation and fitting produced 32 adjacent-count constructions.
These used 1.34 ms. The source masking took 5.90 ms, contribution
evidence 72.01 ms, and activation evidence 4.63 ms in the
instrumented pass. Ordinary forward/count construction remains
needed at every receiver. Weighted connection-level reduction and
the common inertia loop were the main costs at this size.

The width-32 probe stored 75,296 compact executable body bits and
one pressure slot per adjustable bit. It measured about 604 kB for
the pressure tuples and their pointer slots, 80.8 kB of packed input
objects and container slots, 30.9 kB of count planes, and 305.9 kB
of occupied-address records by shallow Python object size. These
include the immediate payloads and do not count a shared Python
integer as a separate allocation for every referencing slot. The
address records can include immediate objects counted more than once
across records. The actual forward trace retained zero connection
vectors. The instrumented benchmark isolated contribution evaluation
using a temporary tuple, with 394 active vectors per receiver on
average. The training path streams active contributions into the
count accumulator. The learning archives separately record worker
peak RSS and training wall time. Forked screening workers reported
41.6–46.2 MiB peaks. Single-process capacity and composition replays
reported approximately 145 MiB, including their packed-data setup.
Serialized source indices and
hexadecimal JSON words add file overhead to the mathematical
parameter budget.

The scalar unary and masked-Hamming references read the same
executable model. Their coordinate-packed representation is useful
for validating the static inference interpretation. The main
training benchmark uses the batch-packed representation, including
the same decoder for frozen and adjustable receivers.

Five archived screening executables matched every packed, scalar,
and masked-Hamming intermediate value as well as every prediction
on the same 64 reference rows. For the seed-42 trained one-stage
threshold-full model, the packed executable took 26.0 ms for
512 rows and 21.2 ms for the 64-row verification workload. The
scalar and Hamming references took 777 and 436 ms on those 64 rows.
These are Python reference timings. The masked-Hamming formulation
was used to validate the representation and was kept simple.

## J. Measured learning results

The first table includes the seed-42 one-epoch panel and controls.
Adjustable and frozen bits count stored executable entries. Fixed
XOR operations and architecture metadata use no trainable bits.
CPU sums training batches and their direct batch diagnostics,
with validation, frozen replays, and checkpoint I/O recorded
separately. Every final classification score uses the complete
executable at the last update.

| Architecture | Mixer | Activation | Credit | Adjustable bits | Frozen bits | Epochs | Train loss | Validation loss | Validation accuracy | CPU |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential 1×32 | Frozen | threshold (frozen) | Consensus | 10,240 | 75,296 | 1 | 57.21 | 57.48 | 32.34% | 11.81 s |
| Sequential 1×32 | Trainable | threshold (frozen) | Consensus | 60,416 | 25,120 | 1 | 31.77 | 31.81 | 11.38% | 17.72 s |
| Sequential 1×32 | Frozen | threshold (trainable) | Consensus | 35,360 | 50,176 | 1 | 29.90 | 30.39 | 51.42% | 14.29 s |
| Sequential 1×32 | Trainable | threshold (trainable) | Consensus | 85,536 | 0 | 1 | 31.40 | 31.47 | 19.10% | 21.20 s |
| Sequential 1×32 | Frozen | parity (frozen) | Consensus | 10,240 | 75,296 | 1 | 34.86 | 34.98 | 10.34% | 10.92 s |
| Sequential 1×32 | Trainable | parity (frozen) | Consensus | 60,416 | 25,120 | 1 | 34.86 | 34.98 | 10.34% | 18.37 s |
| Sequential 1×32 | Frozen | parity (trainable) | Consensus | 35,360 | 50,176 | 1 | 34.86 | 34.98 | 10.34% | 13.48 s |
| Sequential 1×32 | Trainable | parity (trainable) | Consensus | 85,536 | 0 | 1 | 34.86 | 34.98 | 10.34% | 21.38 s |
| Sequential 1×32 | Frozen | random (frozen) | Consensus | 10,240 | 75,296 | 1 | 37.36 | 37.52 | 11.54% | 11.07 s |
| Sequential 1×32 | Trainable | random (frozen) | Consensus | 60,416 | 25,120 | 1 | 37.36 | 37.52 | 11.54% | 18.65 s |
| Sequential 1×32 | Frozen | random (trainable) | Consensus | 35,360 | 50,176 | 1 | 37.75 | 37.85 | 13.16% | 13.95 s |
| Sequential 1×32 | Trainable | random (trainable) | Consensus | 85,536 | 0 | 1 | 41.03 | 41.08 | 12.94% | 21.60 s |
| Sequential 2×32 | Trainable | threshold (trainable) | Consensus | 88,640 | 0 | 1 | 32.05 | 32.05 | 9.84% | 21.96 s |
| Sequential 2×32 | Trainable | random (trainable) | Consensus | 88,640 | 0 | 1 | 49.54 | 49.71 | 9.74% | 23.24 s |
| Sequential 1×32 | Trainable | threshold (frozen) | Signed–normalized | 60,416 | 25,120 | 1 | 32.01 | 32.01 | 10.38% | 23.36 s |
| Sequential 1×32 | Frozen | threshold (trainable) | Signed–normalized | 35,360 | 50,176 | 1 | 27.91 | 28.36 | 56.22% | 21.60 s |
| Sequential 1×32 | Trainable | threshold (trainable) | Signed–normalized | 85,536 | 0 | 1 | 31.56 | 31.62 | 13.98% | 32.51 s |
| Sequential 1×32 | Trainable | random (trainable) | Signed–normalized | 85,536 | 0 | 1 | 34.71 | 34.92 | 19.38% | 38.28 s |
| Sequential 2×32 | Trainable | threshold (trainable) | Signed–normalized | 88,640 | 0 | 1 | 44.92 | 44.86 | 11.32% | 33.20 s |
| Sequential 1×32 | Trainable | threshold (frozen) | Consensus immediate | 60,416 | 25,120 | 1 | 32.00 | 32.00 | 9.88% | 15.63 s |
| Sequential 1×32 | Trainable | centered threshold (frozen) | Signed–normalized | 60,416 | 25,120 | 1 | 30.70 | 30.78 | 16.18% | 25.82 s |
| Sequential 4×32 | Trainable | threshold (trainable) | Signed–normalized | 94,848 | 0 | 1 | 49.31 | 49.25 | 10.54% | 39.72 s |
| Accumulating 4×32 | Trainable | threshold (trainable) | Signed–normalized | 329,856 | 0 | 1 | 32.00 | 32.02 | 9.50% | 84.44 s |
| Accumulating 4×9 | Trainable | threshold (trainable) | Signed–normalized | 96,406 | 0 | 1 | 32.00 | 32.01 | 9.84% | 26.45 s |
| XOR residual 4×32 | Trainable | threshold (trainable) | Signed–normalized | 94,848 | 0 | 1 | 36.12 | 36.51 | 23.44% | 43.00 s |
| Sequential 2×32 | Frozen | threshold (trainable) | Signed–normalized | 36,416 | 52,224 | 1 | 51.36 | 51.59 | 9.68% | 23.90 s |
| Sequential 4×32 | Frozen | threshold (trainable) | Signed–normalized | 38,528 | 56,320 | 1 | 56.42 | 56.58 | 10.06% | 28.12 s |
| Accumulating 4×9 | Frozen | threshold (trainable) | Signed–normalized | 38,986 | 57,420 | 1 | 32.05 | 32.05 | 10.98% | 20.85 s |
| XOR residual 4×32 | Frozen | threshold (trainable) | Signed–normalized | 38,528 | 56,320 | 1 | 33.76 | 34.36 | 25.70% | 28.81 s |
| Sequential 1×16 | Trainable | threshold (trainable) | Signed–normalized | 47,888 | 0 | 1 | 31.97 | 31.99 | 9.88% | 21.42 s |
| Sequential 1×64 | Trainable | threshold (trainable) | Signed–normalized | 160,832 | 0 | 1 | 52.26 | 52.27 | 19.32% | 56.20 s |
| Sequential 1×16, dense head | Trainable | threshold (trainable) | Signed–normalized | 100,368 | 0 | 1 | 32.01 | 32.02 | 9.88% | 37.95 s |
| Sparse 1×32 | — | LUT-5 | Consensus | 11,264 | 0 | 1 | 23.90 | 24.30 | 68.16% | 9.93 s |
| Sparse 1×2353 | — | LUT-5 | Consensus | 85,536 | 0 | 1 | 21.34 | 21.54 | 72.14% | 57.31 s |

### Three-seed confirmation

All conditions below share the same initial threshold executable at
each seed. Normalized activation-only improved accuracy over
consensus activation-only on every start. On seeds 43 and 44, it
changed 4.42% and 4.30% of head votes on the monitored minibatches,
against 7.41% and 10.16% with consensus. It still increased the
activation edits per batch from 1.57 and 1.82 to 6.49 and 5.78.
The movement of a small subset of useful body entries need not
increase perturbation of the entire classifier.

| Same initial threshold architecture | Seed 42 | Seed 43 | Seed 44 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Frozen body, consensus | 32.34% | 31.32% | 23.42% | 29.03% |
| Activation only, consensus | 51.42% | 49.40% | 48.22% | 49.68% |
| Activation only, signed–normalized | 56.22% | 59.14% | 56.68% | 57.35% |
| Full, signed–normalized | 13.98% | 11.28% | 10.06% | 11.77% |


### Five-epoch endpoints

| Architecture | Mixer | Activation | Credit | Adjustable bits | Frozen bits | Epochs | Train loss | Validation loss | Validation accuracy | CPU |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse 2×128 | — | LUT-5 | Consensus | 18,432 | 0 | 5 | 11.24 | 11.68 | 87.74% | 71.84 s |
| Sparse 4×128 | — | LUT-5 | Signed–normalized | 26,624 | 0 | 5 | 10.78 | 11.35 | 86.44% | 252.05 s |
| Sequential 1×32 | Frozen | threshold (trainable) | Signed–normalized | 35,360 | 50,176 | 5 | 25.39 | 25.67 | 62.62% | 110.73 s |
| Sequential 1×32 | Trainable | parity (trainable) | Consensus | 85,536 | 0 | 5 | 33.48 | 33.52 | 10.30% | 108.35 s |
| Sequential 1×32 | Trainable | random (trainable) | Signed–normalized | 85,536 | 0 | 5 | 33.41 | 33.54 | 16.78% | 189.04 s |
| Sequential 1×32 | Trainable | centered threshold (frozen) | Signed–normalized | 60,416 | 25,120 | 5 | 30.63 | 30.70 | 16.16% | 117.08 s |
| Sequential 4×32 | Trainable | threshold (trainable) | Signed–normalized | 94,848 | 0 | 5 | 47.57 | 47.51 | 11.62% | 201.72 s |
| Accumulating 4×9 | Trainable | threshold (trainable) | Signed–normalized | 96,406 | 0 | 5 | 32.00 | 32.01 | 9.88% | 119.59 s |
| XOR residual 4×32 | Frozen | threshold (trainable) | Signed–normalized | 38,528 | 56,320 | 5 | 32.83 | 33.31 | 25.18% | 140.85 s |

## K. Theoretical implications

**The dense receiver separates potential connectivity from the
function that actually uses it.** An affine unary contribution
can enter or leave the aggregate without selecting a route.
The local counterfactual evidence has the right algebraic
structure for doing this for every source. The learned dense
circuits did change many dependencies, yet simple mixer-only
training remained weak. At this scale, edge discovery, sensitive
count variation, and statistically useful readout learning were
separate outcomes. Intrinsic dependency learning is therefore
demonstrated at the executable level. A predictive or compute
advantage over explicit sparse routing remains unsupported in
these comparisons.

**Count interpretation was the tractable learning freedom.**
The strongest dense condition reused fixed random projections
and made discrete changes to the tables interpreting their
counts. This preserved the incoming count distributions while
letting a useful activation move beyond its threshold
initialization. It did not require choosing an independent
inertia or learning a continuous threshold. The parity control
also separates universal local sensitivity from persistent
evidence at individual entries. When both families learned,
changes to the mixer could move most rows away from the
activation addresses that had justified the independent
activation edit.

**Dense activation changed the conditions for progress under
agreement weighting.** Full signed paths make much more local
evidence available at high fan-out. The activation-only benefit
came with more executable activation edits and fewer sampled
head changes on the repeated seeds. With adjustable mixers,
more informative evidence sometimes unlocked correlated changes
to hundreds of contributions. Their net displacement could be
large even though each preference was bounded. The row-wise
count cancellation measured at wider receivers can coexist with
large exact changes at downstream voters. Useful global adaptation
still depends on how the edits compose.

**Depth and observation time answer different questions.** The
XOR shortcut improved a matched-depth comparison and kept
sensitive routes that were present before learning. The
accumulating cases showed how accessible early representations
can lose actual downstream margin influence. Neither result
shows that unrestricted sequential dense access is enough for
learned long chains. The five-epoch sparse control substantially
changed its learning regime without adding shortcuts or tuning H.
Longer training also exposed stable yet weak dense arms where
repeated evidence remained but executable progress faded.

## L. Hypothesis assessment

| Hypothesis | Assessment | Evidence |
| --- | --- | --- |
| H10.1 Dense learnable connectivity | Unresolved as a useful representation-learning advantage | Unary dependencies activated and deactivated through evidence with no selector search. Mixer-only endpoints remained weak, including after count centering and continuation. |
| H10.2 Programmable activation | Empirically supported | Threshold activation-only outperformed the paired frozen control at each of three starts. Learned responses included empirically nonthreshold tables. |
| H10.3 Learning synergy | Contradicted by the tested threshold cases | Full learning lagged activation-only. Exact replay showed that shifting counts could undo the separately useful activation edit. Random full learning under consensus also lagged its activation-only control. |
| H10.4 Efficient backward structure | Empirically supported | Shared adjacent sensitivity was constructed once per receiver, with exact scalar agreement and packed speedups on the controlled workloads. Weighted connection reduction remains a major CPU cost. |
| H10.5 Effective smoothness | Unresolved as a width-driven global benefit | Wider receivers showed more cancellation on a matched sampled update and much larger complete vote perturbations. Small late updates sometimes reflected inactivity. |
| H10.6 Architectural composition | Contradicted for ordinary sequential dense training in the tested geometries | Two- and four-stage sequential bodies remained weak. XOR residuals helped at equal width and bit budget. Accumulating access alone was insufficient in the tested cases. |
| H10.7 Agreement-dependent optimization | Empirically supported for activation-only learning | Signed–normalized fitting improved the shared threshold activation-only condition at all three starts. Its effect was mixed with trainable mixers and worse for the full threshold arm. |
| H10.8 Sustained learning | Empirically supported | The deep sparse control improved from 59.52% to 86.44%, the dense activation-only arm continued improving, and the mixer-only and parity controls remained weak. The random full control's hinge improvement outlasted executable body learning. |

## M. Minimal supported methodology

For the tested dense receiver, the simplest positive learning result
was fixed random unary projections followed by trainable,
threshold-initialized count tables and the existing sparse LUT-3
head. The threshold was an initialization. The table was free to
develop other responses. Consensus established the effect of
programmable activations, and signed–normalized credit improved it
at the same H on all three tested starts. The width-32 sparse
control still delivered stronger validation with less CPU in this
panel. The dense primitive is useful as a controlled model of
learnable count interpretation and connection-level evidence.
The evidence supports retaining sparse LUTs as the general learning
reference.

## N. Reproduction and limitations

Run from the `step10-research` checkout with Python 3.14.7, using the existing
training IDX files in `data/mnist`. The measurements used Linux
x86-64 on an AMD EPYC 7B13 machine with four visible logical CPUs.
The experiments overlapped in worker processes. Per-run CPU is the
useful compute measure for comparisons. Wall time includes host
sharing, and serial RSS can include data preparation that forked
workers share with their parent. The runner opens the training IDX
files and the predeclared validation partition only. Matplotlib is
used solely for the standalone curve artifacts.

The archives contain 42 one-epoch runs and nine five-epoch
trajectories. Seven longer runs resume from the same first-epoch
pressure states used in the screen. This is 8,640 distinct
training updates before the additional verification replays.
Both Python versions passed all 169 tests.

The following commands name the exact training conditions. The
one-epoch model directory and checkpoint directory may be created
by the runner. The stable initial reference is tagged
`step09-research`.

```sh
python -m unittest discover -s tests
python3.12 -m unittest discover -s tests
python -m experiments.step10_kernel --output experiments/results/step10-kernel.json.gz

models=experiments/results/step10-models/epoch1
ckpt=artifacts/step10-checkpoints
out=experiments/results

python -m experiments.step10_learning --screen --workers 3 \
  --checkpoints-dir "$ckpt" --models-dir "$models" --output "$out/step10-screen.json.gz"

python -m experiments.step10_learning --condition threshold-mixer-normalized \
  --condition threshold-activation-normalized --condition threshold-full-normalized \
  --condition random-full-normalized --condition seq2-threshold-full-normalized \
  --condition threshold-mixer-immediate --workers 2 --probes \
  --checkpoints-dir "$ckpt" --models-dir "$models" --output "$out/step10-credit.json.gz"
python -m experiments.step10_learning --condition threshold-mixer-centered-normalized \
  --workers 1 --probes --checkpoints-dir "$ckpt" --models-dir "$models" \
  --output "$out/step10-centered.json.gz"

python -m experiments.step10_learning --shape seq4 --shape accum4 \
  --shape accum4-budget --shape res4 --activation threshold --mode full \
  --credit signed-normalized --workers 1 --probes --resume \
  --checkpoints-dir "$ckpt" --models-dir "$models" --output "$out/step10-composition.json.gz"
python -m experiments.step10_learning --shape seq2 --shape seq4 \
  --shape accum4-budget --shape res4 --activation threshold --mode activation \
  --credit signed-normalized --workers 2 --probes --resume \
  --checkpoints-dir "$ckpt" --models-dir "$models" --output "$out/step10-composition-activation.json.gz"

python -m experiments.step10_learning --shape one16 --shape one64 --shape head16 \
  --activation threshold --mode full --credit signed-normalized --workers 1 \
  --probes --resume --checkpoints-dir "$ckpt" --models-dir "$models" --output "$out/step10-capacity.json.gz"
python -m experiments.step10_learning --condition sparse-width32 \
  --condition sparse-matched-bits --workers 1 --models-dir "$models" \
  --output "$out/step10-sparse-matching.json.gz"

python -m experiments.step10_learning --condition threshold-frozen \
  --condition threshold-activation --condition threshold-activation-normalized \
  --condition threshold-full-normalized --seed 43 --seed 44 --workers 2 \
  --models-dir "$models" --output "$out/step10-confirmation.json.gz"

python -m experiments.step10_diagnostics --archive "$out/step10-screen.json.gz" \
  --checkpoints-dir "$ckpt" --output "$out/step10-screen-diagnostics.json.gz"
python -m experiments.step10_replay --archive "$out/step10-screen.json.gz" \
  --output "$out/step10-screen-perturbation.json.gz" --workers 2
python -m experiments.step10_replay --archive "$out/step10-sparse-matching.json.gz" \
  --output "$out/step10-sparse-matching-perturbation.json.gz" --workers 1
```

The one-epoch commands for composition and capacity accept `--resume`
to recover completed conditions. Full executables saved by the
screen are separate from the pressure-bearing continuation states.
To repeat the five-epoch runs, copy the selected files from
`experiments/results/step10-checkpoints/after-epoch1` into a fresh
working directory before starting. The commands below use that
directory as `continue_dir`. Existing five-epoch results are
archived under a different path.

```sh
continue_dir=artifacts/step10-continue
mkdir -p "$continue_dir"
cp experiments/results/step10-checkpoints/after-epoch1/*.json.gz "$continue_dir/"
models=experiments/results/step10-models/epoch5

python -m experiments.step10_learning --condition sparse-shallow \
  --condition sparse-deep-normalized --epochs 5 --workers 1 --resume \
  --checkpoints-dir "$continue_dir" --models-dir "$models" --output "$out/step10-sparse-long.json.gz"
python -m experiments.step10_learning --condition threshold-activation-normalized \
  --condition parity-full --epochs 5 --workers 1 --probes --resume \
  --checkpoints-dir "$continue_dir" --models-dir "$models" --output "$out/step10-dense-long-a.json.gz"
python -m experiments.step10_learning --condition random-full-normalized \
  --epochs 5 --workers 1 --probes --resume --checkpoints-dir "$continue_dir" \
  --models-dir "$models" --output "$out/step10-dense-long-b.json.gz"
python -m experiments.step10_learning --condition threshold-mixer-centered-normalized \
  --epochs 5 --workers 1 --probes --resume --checkpoints-dir "$continue_dir" \
  --models-dir "$models" --output "$out/step10-dense-long-mixer.json.gz"
python -m experiments.step10_learning --shape seq4 --shape accum4-budget \
  --activation threshold --mode full --credit signed-normalized --epochs 5 --workers 1 \
  --probes --resume --checkpoints-dir "$continue_dir" --models-dir "$models" \
  --output "$out/step10-dense-long-topology.json.gz"
python -m experiments.step10_learning --shape res4 --activation threshold \
  --mode activation --credit signed-normalized --epochs 5 --workers 1 --probes \
  --resume --checkpoints-dir "$continue_dir" --models-dir "$models" \
  --output "$out/step10-dense-long-residual.json.gz"
python -m experiments.step10_replay --archive "$out/step10-sparse-long.json.gz" \
  --output "$out/step10-sparse-long-perturbation.json.gz" --workers 2 \
  --cache-dir /tmp/lrp10-sparse-long-replay

python -m experiments.step10_curves "$out/step10-screen.json.gz" --kind screening \
  --output docs/reports/figures/step10-screening-curves.png \
  --data-out "$out/step10-screen-curves.json" \
  --perturbations "$out/step10-screen-perturbation.json.gz"
python -m experiments.step10_curves "$out/step10-sparse-long.json.gz" \
  "$out/step10-dense-long-a.json.gz" "$out/step10-dense-long-b.json.gz" \
  "$out/step10-dense-long-mixer.json.gz" "$out/step10-dense-long-topology.json.gz" \
  "$out/step10-dense-long-residual.json.gz" --kind long --output docs/reports/figures/step10-five-epoch-curves.png \
  --data-out "$out/step10-five-epoch-curves.json" \
  --perturbations "$out/step10-sparse-long-perturbation.json.gz" \
  --perturbations "$out/step10-screen-perturbation.json.gz"
```

Layer and optimizer fixtures compare packed counts and adjacent
sensitivities to a separate scalar reference. An explicit
unary→population→LUT DAG reproduces the dense macro's ternary,
signed, and normalized backward and entry evidence on small
examples. Other fixtures cover constant dependencies learning a
new use, flat thresholds, parity cancellation, nonmonotonic table
fits, paired counterfactual edits, and JSON round trips. A
five-epoch CLI smoke matched a serial checkpoint resume against an
uninterrupted forked run on an actual MNIST subset. Executables,
pressures, completed data-order digests, and non-timing histories
were identical, with 4,720 nonzero final pressure entries. Four
actual 512-row updates of three sparse reference circuits also
matched the extracted Step 9 checkout in all frozen traces,
evidence, updates, and pressures. For the two longer sparse
references, independently replayed exact first-epoch losses and
layer perturbations matched the corresponding Step 9 archives at
all five measured minibatches.

The study uses paired factor changes where initial programs can
be matched, and reports the budget differences for the architecture
comparisons. Fine-grained count and credit diagnostics sample
training examples and, for exact replay, selected receivers or edits.
Visit statistics report occupied addresses in measured batches and
snapshots. Inference timings include Python reference overhead.
Five epochs establish a longer observed trajectory at fixed
inertia. The study omits a full width-by-activation factorial,
width 128, variable head vote budgets, multi-count or higher-order
receivers, and the optional residual identity initialization.
It uses no official-test examples.

[Machine-readable records](../../experiments/results/README.md) ·
Saved executables (archive path `experiments/results/step10-models/README.md`) ·
Optimizer checkpoints (archive path `experiments/results/step10-checkpoints/README.md`) ·
[Quest 2 synthesis](../quests/QUEST2.md)
