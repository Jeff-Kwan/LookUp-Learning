# Quest 2 — Can Boolean programs learn from real data?

Quest 2 begins at Step 5.5, when the investigation moves from synthetic Boolean teachers to MNIST. The first question is whether the learning rule developed on known programs can discover useful features in real observations with held-out examples. [Quest 1 covers Steps 1–5](QUEST1.md).

## Step 5.5 — Consolidation and MNIST migration

Step 5.5 changed the evidence source. Earlier runs revisited a fixed Boolean dataset drawn from a known teacher. On MNIST the teacher and its routing are unknown. Each minibatch contains fresh examples, and held-out validation measures statistical generalization. A repeated executable state can still carry pressure into a different minibatch, so repeating a state has a different meaning here. The protocol uses all 55,000 training examples once and keeps pressure across the entire epoch.

The learning path is packed consensus, popcount evidence, and unconditional simultaneous integer inertia. The Step 5 run replayed exactly after consolidation. Immediate fitting remains an ablation through threshold one. Robust one-vs-all carries forward the old objective, with nine negative populations for each positive one. Direct multiclass margin rewards the correct class relative to its strongest rival. Its per-vote credit is the exact integer loss change when that vote alone changes. Hidden credit still uses the same local approximation through reconvergent paths.

On the three paired MNIST starts, multiclass with weak inertia finished ahead of immediate fitting and robust one-vs-all. The seed-42 weak model reached 18.98% validation accuracy and 18.67% on the official test after selection. Its updates averaged roughly 1,087 table flips, compared with 2,895 under immediate fitting. One-vs-all cut its own margin deficit substantially and at one checkpoint predicted the same digit for all 5,000 validation examples. Even the strongest principal model concentrated its predictions on a few classes. Most hidden cells received requests during training, while fewer than half of their table entries received nonzero evidence on the average batch. That separates broad credit arrival from a useful, stable update at the parameter level.

A single wider model reached 25.62% validation after the epoch. It drew a new graph and initialization at that width and the seed-42 result supplies a starting point for a controlled architecture study. The teacher experiments' question about the advantage of redundancy at equal compute remains open. [Step 5.5 report](../reports/step05-5-consolidation-mnist.md)

### Decisions at Step 5.5

| Decision | Role in the next experiments |
| --- | --- |
| **Executable model** | Three-input LUTs, fixed routing, packed forward execution, and integer class populations. A plain layered network with uniform LUT tables gives an architecture reference for comparisons. |
| **Learning rule** | Use one frozen trace per minibatch, packed consensus and simultaneous entry updates. Compare weak inertia with threshold-one immediate fitting. Compare direct multiclass against robust one-vs-all on paired starts. |
| **Evaluation** | Start from the untrained model and a majority-class baseline. Record validation accuracy, margins, ties, and credit and flip dynamics across the epoch. Freeze a validation-based selection before opening the official test split. |
| **Research archive** | Use the Step 1–5 Git checkpoint for the activation oracles, guarded and layer-wise schedules, search baselines, and teacher replication experiments. |

## Step 6 — Separate local expressivity from dense information mixing

Step 5.5 left a structural question. A single output vote could see at most 27 input pixels, even when its class combined 128 votes. We compared two ways of expanding what a unit could use. The first increased the arity of sparse hidden LUTs while keeping the classification head fixed. The second partitioned the full input to a unit across many small programmable contributions and summed their votes. Both kept packed consensus, popcount evidence, and unconditional integer inertia at H=32.

### Larger sparse LUTs changed both representation and learning dynamics

At 18,432 executable bits, the seed-42 arity-5 model reached **84.98% validation** and arity 6 reached **77.28%**, compared with **18.98%** for the arity-3 model. The three paired starts averaged **85.12% for arity 5** and **17.24% for arity 3**. The equal-bit comparison used fewer hidden cells at higher arities. The separate equal-cell experiment improved as well, with arity 5 reaching **89.68%** on one seed at 43,008 bits. Individual votes covered more pixels, while the budget arity-5 model used fewer distinct pixels at the class level. Total coverage alone cannot explain the gain.

At the same bit budget, arity 5 flipped about a tenth as many entries per update as arity 3. Its layers became more diverse, it predicted every validation class, and 12 of 13 sampled simultaneous updates lowered the loss on their own minibatches. Frozen evidence signs agreed less often across minibatches. In this experiment, useful learning coincided with smaller per-entry evidence and fewer rewrites, even with weaker sign agreement. Holding the pressure threshold fixed leaves arity free to change how quickly individual entries reach it.

### A dense count worked better as a class readout than as a hidden encoding

Direct ternary mixing reached **67.62% validation** at seed 42. Each class drew from all 784 pixels, and each contribution learned with the same integer rule. Unary and pairwise mixing had the same executable bit count as each other and reached 34.40% and 29.98% on that seed. Across three seeds, ternary averaged 62.21% and led unary every time. Pairwise beat ternary on the third seed. Ternary uses more bits and changes the number of votes and the integer margin. That comparison leaves open how much of the gain comes from nonlinear grouping alone.

Encoding a dense score for another learned layer introduced a different bottleneck. Four or eight central cutoffs initially distinguished every example in a 512-image probe. By the end, the four-cut model had 62 constant encoded bits out of 64 and only three distinct embeddings, even though its integer scores still varied across images. With two eight-cut blocks, 499 distinct first-block embeddings narrowed to two at the second block. For almost every contribution and example, flipping that vote could not move a threshold across its cutoff. The measured loss of pivotal credit connects the representation collapse to the learning path.

The strongest result is the sparse arity improvement under a fixed executable bit budget. Direct ternary mixing establishes that small learned contributions can also support a useful global class count. The experiments leave the composition of those counts unresolved, with concrete evidence that fixed threshold encodings can erase the variation and backward credit the next layer needs. [Step 6 report](../reports/step06-dense-programmable-mixing.md)

## Step 7 — Separate communication geometry, preservation, and learning

### The apparent arity advantage included an optimizer effect

Step 6 kept H fixed while changing LUT arity. Step 7 tested whether fewer
examples per table entry made the larger LUTs behave as if they had
stronger inertia. At the same 18,432-bit budget, raising H from 32 to
128 moved the seed-42 LUT-3 model from 18.98% to **80.64% validation**.
LUT-4 at H=64 reached **84.00%**, close to LUT-5 at H=32 with **84.98%**. Across three paired circuit seeds,
the tuned LUT-3 reached **81.99%** and LUT-5 reached **85.12%**.
LUT-5 failed at H=8, and LUT-6 failed at H=16 despite the simple
uniform-visitation formula suggesting that setting. The earlier
expressivity result survives as a useful configuration choice. A
substantial part of the originally observed gap also depends on how
quickly evidence can rewrite a bit.

### Which bits meet early mattered more than global reach

At two stages and the same 61,440 bits, equally wide independent and
random-grouped bodies reached **90.60%** and **90.30%** on seed 42.
A mixed-radix butterfly with row-major pixels reached **32.94%**. Moving
only the pixel aliases through a fixed permutation raised it to
**89.50%**. Across three seeds the independent, grouped and shuffled
butterfly bodies averaged 90.65%, 90.30%, and 89.81%. The shuffled and
row-major butterfly fields covered the same numbers of pixels. The full
butterfly eventually reached every pixel
through a unique path to each body coordinate, yet its accuracy was
11.60%. All five-stage ordinary bodies still distinguished the full
sample of input rows. Structural reach and preserved distinctions
were both compatible with poor statistical learning.

### Preserving a state and making it usable were separate outcomes

Every reversible arm reconstructed every probe image from its learned
state at initialization, halfway and completion. Its strongest seed-42
arm reached 57.06%. The identity-initialized ordinary grouping control
reached 90.26%, which demonstrates that learning from an identity start
was possible under this protocol. Input anchoring exposed the original
coordinates directly and finished at 54.06%. The measured advantage
came from shallow random mixing rather than from a preservation guarantee.

Binary and Gray encoders carried all 512 distinct count vectors in the
frozen probe, where nine thresholds collapsed them to one representation.
Gray also avoided the conflicts that binary could create among encoded
bits. The two repairs finished around 14% on seed 42. Across three seeds,
Gray averaged 18.31% and binary 11.24%. XOR supplied exact local sensitivity for every contribution, but the
head issued conflicting wishes on nearly every XOR-coordinate and
example position. Those contradictions removed almost all learning
credit before it reached the mixing tables. The experiment separates
four properties that can fail independently: information in the
representation, sensitivity of an operation, an informative downstream
wish, and executable changes that improve classification.

The narrow sparse LUT-5 model remains the efficient reference. Shallow
random wiring and random grouping remain useful higher-budget cases.
The depth trials leave open whether longer programmable stages can
be made trainable under the same global update rule. [Step 7 report](../reports/step07-programmable-communication.md)

## Step 8 — Broaden credit and let instructions reuse earlier computation

### A better local wish can still produce a worse update

Consensus used to cancel every disagreement, even when several consumers
requested one value and only one requested its opposite. Packed majority
kept those multiplicities until the final merge and then propagated
one ternary wish per signal and example. Exact downstream interventions
on frozen programs showed that the sign could improve. On the final
consensus-trained deep LUT-5 program, agreement rose from 57.68% to
76.43% of sampled examples with nonzero exact credit.

The trained deep model moved in the opposite direction. Its mean
validation accuracy across three seeds was 26.71% with consensus and
10.17% with majority. Majority rewrote more than three times as many
entries per update on seed 42. In the XOR control, majority restored
wishes on 7,052 of 8,192 final feature–example positions and the model
still finished around 10%. Credit starvation was real. Relieving it
did not make the resulting simultaneous edits useful under the fixed
H=32 rule.

### Wider access inside the body helped more than a broader readout

Keeping the head tied to the final stage and widening only the hidden
operand pools changed four-layer learning. At the same 26,624 table
bits, seed-42 validation went from 28.76% with layered routing to
87.46% with body accumulation. The fourth stage could combine raw
pixels with earlier learned results. A sampled first-stage signal
affected all three later hidden banks and the head, so some learned
results were functionally reused. Many head votes used shorter paths,
and 161 of 512 learned body instructions still had no selected path
to an output.

An all-state head saw more earlier features and more raw pixels. In
the four-stage model, raw coordinates filled about 61% of its head
slots. It finished at 59.86% on seed 42 despite putting more features
on selected output paths. The distinction became sharper at eight
stages. At the same 43,008 table bits, the layered, accumulating
body, and all-state-head models reached 10.10%, 86.92%, and 71.18%.
Accumulation supported a larger nominal layout without proving that
longer learned chains caused the gain.

### Learning dependencies helped in the weaker readout

Two fixed candidates per port made operand selection a trainable
Boolean parameter. The optimizer compared an alternative operand
under frozen output wishes, carried its pressure, and committed
route and table changes together. Frozen controls used the same
banks and initially selected routes. Learned dependencies raised
mean all-state validation from **57.55% to 67.87%** over three
paired seeds. Under the better final-stage readout the same addition
moved mean validation from **87.07% to 87.70%**, with training CPU
rising from 17.69 to 31.71 seconds on average.

In the seed-42 all-state model, the sampled route edits alone lowered
the same-batch margin by 4.05 units per example on average, while
the actual joint table-and-route changes lowered it by 0.66.
Functional route changes and exact useful isolated edits did not
guarantee that the joint proposal would keep their gains. Resolved
executables retained only the chosen operands and reproduced all
5,000 validation predictions exactly.

### The packed 2:1 extension

A stricter merge accepts a conflicted request only when one side has
at least twice the other's count. It uses the same packed count
planes as majority and keeps unanimity and empty requests on the
fast path. The extension tests whether abstaining on close
disagreements preserves useful direction while reducing simultaneous
rewrites.

The 2:1 rule was tested on the same 16 architecture–seed combinations
as majority. In the frozen four-stage accumulating body it raised
mean validation from **78.29% to 86.17%**, close to consensus at
**87.07%**. With adaptive selectors it reached **87.03%**, versus
**85.68%** for majority and **87.70%** for consensus. It preserved
most of majority's exact-direction agreement on frozen LUT-5
programs. Ordinary deep LUT-5 and XOR still ended near chance.
In XOR, 2:1 recovered many wishes and the final executable was
identical to consensus. The result sharpened the distinction
between a useful local request and changes that survive pressure
and improve the whole program.

The working architecture from Step 8 is a fixed accumulating
body with a final-stage head under consensus. Earlier computation
can contribute through explicit references, while the head still
reads a concentrated learned representation. The present evidence
supports making previous results accessible and does not yet show
that learning creates progressively longer useful chains.

[Step 8 report](../reports/step08-generalized-credit.md)

## Step 9 — Preserve evidence, then resolve coupled edits locally

### Magnitude is useful in transit and risky at the point of execution

Step 8 showed that rescuing correct directions from consensus could
make the optimizer less productive. Step 9 asked which information
should survive a backward merge and how strongly it should influence
an executable edit. Packed positive and negative path counts keep
multiplicity through the whole DAG. They can then be interpreted as a
unit sign, a raw magnitude, or signed agreement divided by active
path mass. The last option gives every example at most the original
unit strength. Local agreement is a separate control that still sends
only a sign to the preceding stage.

The exact direction probes found more useful signs in the layered
networks. In the deep frozen circuit, majority recovered 77.2% of
nonzero exact directions and signed propagation recovered 86.7%.
Unit sign fitting nevertheless finished near chance, while raw
weights rewrote roughly 972 entries per update and also learned poorly.
The same propagated paths with bounded agreement reached **57.31%
mean validation versus 26.71% with consensus** over three paired starts.
On seed 42, bounded agreement supplied evidence to more table entries
while cutting the fraction of perturbed head votes from 20.0% to 1.8%
on sampled same-batch updates. Local normalization reached 19.18%
on that start. Preserving signed information and controlling what
reaches inertia were distinct contributors in the tested deep geometry.
On the shallow and accumulating references, the effect was smaller
and varied with the comparison.

### The function and its operands form one exact local problem

Step 8 learned routes by measuring an alternative with the original
truth table. That test cannot see a route's value when the instruction
needs a different function to use it. Conditioning on each candidate
route makes the best LUT a separable fit of its input patterns.
Representing remaining inertia as an edit cost turns the conditional
fit into the actual table proposal. For the two fixed alternatives of
one port, the same rule selects the route and its table together.

In two Step 8 executables, ideal refitting exposed 378 and 253
alternatives that were tied or worse under the existing table. Few
could supply enough gain under executable edit costs. On matched
starting states across three circuit seeds, coherence avoided the
destructive dual edits produced by independent table and route
proposals. Between-instruction interference remained in exact
replays. In the accumulating body, consensus with coherent routing
averaged **87.00%**, versus **86.87%** with independent routing and
**87.07%** with frozen routing. Resetting old table pressure on changed
routes reduced turnover and helped early on seed 42. The normalized
coherent arm improved over its normalized independent control on
that seed, with additional CPU cost.

### More usable intermediate signals did not establish better hierarchy

Accumulation makes older signals available. Bank balance makes them
likely to be selected even when raw pixels greatly outnumber any
learned stage. In the four-stage fixed body, varying earlier LUTs
with multiple path-sensitive consumers rose from 57 to 222 after
training when moving from signal to bank sampling. Forcing sampled
earlier outputs changed more head votes and margin-loss values under
bank balance. A large reuse advantage was already present before
learning, and extra reuse did not translate into higher validation
accuracy in the tested four- and eight-stage pairs. Whether the
learner can create increasingly useful long chains is still open.

The fixed accumulating body with a final-stage head and consensus
remains the inexpensive reference. Full-path normalization is the
promising bounded credit mechanism for the ordinary deep geometry.
Conditional fitting gives a verifiable way to assess an operand and
a precise tool for locating one source of edit interference. The
next conceptual question is when independently useful instruction
updates remain useful after they are composed.

[Step 9 report](../reports/step09-coherent-programmable-learning.md)

## Step 10 — Make the transformation itself dense and programmable

### Let each connection choose its contribution

Earlier steps controlled which signals could meet through sparse
edges, fixed groups, or learned candidate selectors. Step 10 gave
each receiver a unary LUT on every source, added their Boolean
contributions, and indexed a second programmable table by the count.
Identity and negation make a source relevant to the count. Either
constant removes that dependency while leaving both connection bits
adjustable. The construction is exactly a ternary-weight integer
affine calculation with a constrained offset and a programmable
finite activation. Two adjacent-count sensitivities per receiver
suffice to form connection-specific evidence. Independent scalar
and masked-Hamming execution agreed with packed execution.

### Separate how a receiver mixes from how it interprets its count

The Step 9 result about improving credit directions without necessarily
improving optimization returned at dense fan-out. On one frozen
threshold start, consensus captured 2 of 908 useful sampled receiver
directions and normalized signed paths captured 843. This produced
a positive learning result when only activation tables could change.
The threshold activation-only arm reached 51.42% on seed 42 with
consensus and 56.22% with normalized evidence. Full threshold
normalization produced much more mixer turnover and ended at 13.98%.

Universal sensitivity did not rescue parity. The consensus parity
arms all finished at 10.34% and made no dense edits in the first
epoch despite widespread nonzero entry evidence. With threshold
mixer learning, many dependencies appeared or disappeared while
representation diversity collapsed. In one actual full update,
hundreds of individually fitted mixer edits all reinforced count
displacement. The movement across count addresses erased the benefit
from editing the activation at the old addresses. This coupling is
different from evaluating the function and route choices in Step 9.
Here a single table receives the sum of many independently
adjustable connection values.

### Architecture and duration remained independent tests

Dense access alone did not restore two- or four-stage sequential
learning. Accumulation supplied every earlier signal as a candidate,
yet the tested architectures remained weak even with many
parameter bits. XOR residual composition at the same width and
stored budget improved the seed-42 four-stage threshold
activation-only control from 10.06% to 25.70% in one epoch. It also
damped the observed head perturbations substantially. The
comparison supplies evidence for the shortcut and leaves the role
of learned long chains open.

Five epochs clarified contrasting outcomes. The ordinary deep sparse
signed-normalized model rose from **59.52% to 86.44%**, much closer to the
shallow sparse reference at **87.74%**. The one-layer dense
threshold activation-only arm finished at **62.62%**, while the
centered mixer-only control remained near 16%. The random
fully programmable body's edits eventually stopped even though
the head kept lowering the hinge loss. Frozen parity kept its
distinct, sensitive representations and stayed near chance.

The simplest supported dense arm learns how to interpret the
counts of fixed random projections. It can discover useful
nonmonotonic receiving functions. The dense alternating roles of
connection choice and count interpretation remain difficult to
learn simultaneously. Sparse LUTs still lead the comparable
classification results and remain the inexpensive reference.
The next question is whether locally coherent receiver edits can
keep their benefits when many contributions move the same count.

[Step 10 report](../reports/step10-dense-programmable-transformations.md)

## Step 10.5 — Keep the credit and control what the executable changes

### Graded vote supervision made the mixer learn

Step 10 had already located two different failures. Consensus removed
much of the backward evidence in dense fan-out. Full signed path
normalization recovered useful hidden directions, yet independently
fitting enough unary entries at once could still drive a threshold
receiver into saturation. Step 10.5 separated the terminal objective,
how the evidence travels backward, and the executable's response.

The new objective attaches the exact one-vote finite difference of
cross-entropy to each vote. It uses integer class scores, a fixed scale,
and packed Q16 fitting magnitudes. On the previously collapsed mixer,
max-rival hinge supplied direct evidence to about 0.045% of incorrect
class vote positions. Cross-entropy supplied smaller graded evidence on
all of them. The first result depended on what could change. Frozen-body
validation rose from **32.34% to 40.24%**. Activation-only CE achieved
lower common CE and lower accuracy, **47.34% versus 56.22%** under hinge.
The mixer-only result changed from **10.38% to 68.10%** with the same
executable optimizer, and the full CE body reached **67.48%** while
making just four activation flips. Broadening hinge supervision to all
competitors also rescued much of the first-epoch learning.

### Look at several updates and at the resulting computation

One receiver in the original hinge mixer accepted 228 edits whose
isolated gains totaled **+1,171**. Applied together, they yielded
**−27.19** in weighted local gain. Many entries offered overlapping
ways to cross the same threshold. More accurate credit does not
assign each desired change to one of those alternatives. Centering
the mixer removed the distributed offset, which accounted for about
half the component displacement in one large early proposal. That
control learned briefly and then declined. Edits could still align
through the input-dependent part of the count.

Five epochs changed the interpretation of independent CE learning.
Mixer-only validation reached **74.22%** in the second epoch before
falling to **9.94%** in the fifth. The bank collapsed from 466 distinct
representations on 512 fixed images at epoch one to a single
representation. All 32 outputs became constant on that sample. The
activation-only CE model kept improving more slowly, from **47.34%**
to **56.68%**.

Limiting edits to one per receiver preserved the backward requests
and clipped deferred pressure below the threshold. Later batches
could still confirm a deferred change. In the seed-42 replay more
than a third of the deferred edit directions eventually committed.
Across seeds 42–44, capped mixer-only runs reached **84.38%–85.48%**
after five epochs. Independent updates finished at **9.94%–19.54%**.
The same cap raised the seed-42 fully programmable run from
**74.30% to 84.18%**. Fitting activations at the proposed mixer counts
raised that result to **85.88%** in the matched run. Restoring only
the newly activated input contributions in the capped mixer reduced
accuracy from **85.48% to 67.88%** with the trained head fixed. The
new dependencies were doing measurable work in the final circuit.

### Keep the simpler claims about scalable credit and coherence

A bounded backward rule can average downstream consumers using fixed
transmitted precision. It reproduced the one-layer CE executables
and their pressure states exactly. In deeper models it changed the
weight given to uneven downstream support. On the two-stage dense
network it found more useful directions in a frozen comparison,
then achieved lower one-epoch accuracy than full normalization.
In the four-stage sparse comparison it roughly matched learning
and reduced backward CPU. Fixed numerical width is a property of
the rule. Task quality and end-to-end memory still depend on how
information is distributed through the graph.

Recomputing activation evidence after a proposed mixer change remains
a precise local intervention. For the CE body most activation
proposals stayed below the edit threshold. The full independent
and conditional versions produced identical first-epoch
executables while leaving different pressures at 175 activation
entries. In the five-epoch capped conditional model, restoring the
initial activations cost four correct predictions out of 5,000.
Greedy mixer allocation found multiple worthwhile edits in
constructed cases. Its one-epoch MNIST advantage varied by parameter
family. The sparse shallow reference reached **87.74%** by epoch
five.

The supported dense learner now combines graded terminal evidence
with a separate control on simultaneous executable changes. Full
signed normalization remains the reliable reference. Open questions
are whether activation refitting reliably adds value and whether
several dense stages can preserve useful learning together. The
key progression was from recovering hidden credit to managing
competition among ways of acting on that credit.

[Step 10.5 report](../reports/step10-5-dense-graded-adaptation.md)

## Step 10.6 — Separate the cost of learning from the rules of learning

### Make the same learner faster before replacing its arithmetic

Step 10.5 had established useful dense mixer learning with graded
supervision and a one-edit cap. The older packed learner now serves
as the executable reference. Step 10.6 recognized that the dense
receiver bank has regular matrix structure even though its
computation is Boolean. Counts, adjacent sensitivities, and
connection evidence became array operations. Small sparse circuits
kept their packed path. The array learner reproduced complete Q16
training epochs including final pressure. On the matched one-layer
run, training CPU went from **37.20 to 2.52 seconds**. Reported
worker memory rose, in part because array batches are unpacked.
The speed comparison no longer required changing the learner.

Float64 then made evidence more faithful to the same exact vote
intervention. Q16 had erased over half of the weak initial hidden
credit in the frozen single-bank assay. Even so, the float64
independent mixer still collapsed. With a cap, float64 stayed
productive but ended slightly below its paired Q16 run on seed 42.
On the two-stage one-epoch check, float64 helped both full and
bounded normalization. Their different weighting of computational
paths remained visible. The precision question and the optimization
question could now be tested independently.

### Let the marginal objective determine the number of edits

Greedy fitting assigns an eligible edit its remaining pressure
requirement and recomputes the gain after each accepted change.
When one edit already satisfies a local requirement, the next
edit may cease to be worthwhile. When several effects are
complementary, the same rule can install all of them. In the
fixed-threshold model, Q16 greedy reached **83.86%–84.94%** over
five epochs across three seeds, with growing mixer turnover.
The older top-one range was **84.38%–85.48%**. A fixed count cap
had been a useful control, and an objective-determined step
now produced comparable sustained learning.

This also made a stricter test of learned dependency utility
possible. Restoring just the newly active contributions in the
seed-42 Q16 greedy mixer lowered accuracy from **84.94% to
72.20%** with the trained head fixed. Restoring all mixer entries
lowered it to **32.78%**. The collapsed float64 independent
mixer activated thousands of connections, yet restoring those
connections left accuracy near chance. Greedy transferred to two
dense stages and reached **71.30%**, while the matched top-one
arm reached **74.56%**. Useful single-bank learning therefore
extends partially to composition, with a different stability
profile.

### Historical evidence can become irrelevant and then useful again

At a late frozen state, a greedy proposal took away the positive
local gain of many high-pressure alternatives. Almost a fifth
of retained mixer pressure was attached to that group. Global
recredit and later examples could revive some of those alternatives.
Eighteen of 24 sampled locally obsolete directions eventually
committed, and each improved isolated same-batch cross-entropy
at that later commit. Local staleness is measurable without
making it a reliable signal for discarding history.

Replacing the current batch's original fitting increment with a
residual increment reduced edits. Resetting specifically
invalidated pressure reduced them further. Both finished below
ordinary greedy in the tested fixed-threshold comparisons.
A one-epoch pressure half-life rescued otherwise collapsing
independent float64 mixers across seeds, while ordinary greedy
learned better. Decay constrains how much history can accumulate.
Greedy fitting addresses overlap among edits that are useful on
the present batch.

The simplest supported cap-free learner now uses ordinary
pressure retention and greedy marginal fitting on the regular
array path. Q16 bounded credit is sufficient for the single bank.
Float64 and alternative weighting remain meaningful at depth.
The sparse reference still reached **87.74%**, while the
accelerated dense greedy model used less training CPU in this
comparison. Longer computational chains and a reliable benefit
from jointly learning activations remain open.

[Step 10.6 report](../reports/step10-6-computational-consolidation.md)

## Step 10.7 — Choose a standard learner and preserve the route for credit

### Narrow the choices without changing what the executable computes

Step 10.6 separated floating-point learning evidence from exact
Boolean execution. Step 10.7 narrowed that choice to FP32 for the
active learner. On frozen states, FP32 preserved the forward counts,
credit signs, eligible edits, and selected proposals checked against
FP64. The paired single-bank runs averaged **84.66% in FP32** and
**84.70% in FP64** over three seeds. FP32 used less training CPU on
each pair. Small numerical differences could still change later
executable decisions, so the argument for FP32 comes from both the
frozen checks and the sustained trajectories.

Greedy fitting had already shown how to choose an edit set without
a fixed cap. Ranked-prefix fitting kept the same local objective and
pressure, then scored a sequence of cumulative executable changes
without needing to choose each preceding operation on the fly. It
reduced sequential decisions and bounded scratch memory under heavy
contention. It still used more CPU and finished slightly below
greedy on each of three matched seeds. Greedy remains the standard
allocator. The prefix experiment also sharpened a distinction:
one solver can skip a redundant candidate, and the other can score a
longer group even if its shorter prefix is weak. Both omit useful
coordinated rewrites when all constituent edits start outside the
eligible set.

### Depth exposed a failure in sensitivity that reweighting alone could not fix

Bounded credit and full signed normalization both learned useful
two-bank classifiers. With either rule, restoring the trained second
bank substantially reduced validation accuracy. At four random
sequential banks, both rules instead collapsed. A useful first-bank
representation could coexist with a nearly constant later bank.
At the end of the bounded run the fixed probe still contained
432 distinct first-bank vectors, followed by 34, four, and one.
Almost all third-bank positions lacked a sensitive downstream
consumer. This located the late failure in the available route for
credit, alongside the earlier magnitude and sign differences
between bounded and full weighting.

### Preserving a pathway recovered trainability, with different kinds of learned change

Exact initial identity in each later sequential bank kept the
initial representations and the source sensitivities intact.
That raised the four-bank validation result on every seed. The
bounded identity model reached **78.24%** on seed 42. Restoring
all its later banks to identity lowered accuracy to **62.94%**
with the trained first bank and head fixed. In that circuit the
later banks learned consequential changes.

A residual branch initialized just below its threshold produced
zero correction while remaining able to learn. The XOR shortcut
carried the initial representation and the finite backward signal
even before the branch learned a useful input dependence. This
version reached **80.36%–83.96%** across three seeds. On seed 42,
restoring every later branch to zero correction kept accuracy
near 84% and worsened cross-entropy. The strongest four-bank
classifier largely used its persistent path, with some learned
corrections to scored confidence. The randomly initialized XOR
arm learned more consequential later changes and reached
lower overall accuracy.

The consolidated learner uses FP32 finite-intervention evidence,
bounded graded credit, greedy fitting, ordinary retained pressure,
and a fixed midpoint threshold. Its default is one dense bank.
The tested deeper option uses explicit zero-correction XOR
blocks. Useful sequential identity computation, FP64 verification,
full-path credit, and ranked-prefix allocation remain reproducible
comparisons. The next scaling question is how to make added stages
consistently useful while preserving the paths through which they
learn.

[Step 10.7 report](../reports/step10-7-methodological-consolidation.md)

## Step 11 — Judge the computation a receiver could replace

### Move from searching eligible edits to testing executable behavior

Step 10.7 left us with an efficient and reproducible discrete learner.
Its later banks could train when identity or shortcut paths preserved
credit, yet the strongest four-bank configuration mostly used the
persistent path. Starting another architecture comparison would have
left a more basic question unanswered. Given a receiver's existing
inputs and signed downstream evidence, what useful changes can the
learner discover and act on?

We kept the previous learner as a tagged reference, reduced the active
code to its FP32 bounded-credit path, and reproduced the three
five-epoch baseline executables and pressures exactly. We then used one
frozen behavioral objective for every candidate. A truth-table edit,
a coordinated change to several unary tables, or a threshold refit is
scored by the change in Boolean receiver outputs weighted by the same
signed credit. The weights express what the downstream circuit asks the
receiver to do. Whether those requests will improve the full classifier
remains a question for intervention replay and subsequent learning.

### Separate search, eligibility, and the price of an encoding

The old learner pays the remaining inertia cost per editable entry
and only considers entries that already have enough isolated support.
There are at least three ways this can miss a replacement. Greedy can
choose poorly among eligible edits. Eligibility can exclude an entry
needed for a worthwhile group. The full group can also be too expensive
despite having useful behavior. The exact eight-input oracle separated
those cases on identical frozen subspaces.

Across 72 groups sampled from fresh, trained, and deeper MNIST states,
48 had a replacement with positive unpenalized gain. Additive bit cost
eliminated positive utility in 35 of those groups. Eligibility hid four
more positive penalized optima, all near the head of a collapsed
four-bank network. Greedy search among eligible edits had measurable
regret in two groups. The experiment shifted the diagnosis away from
the order of ordinary greedy choices toward affordability and the
available route for credit. It also showed that context matters. Later
receivers in the collapsed circuit could still receive strong wishes
while upstream receivers received almost no evidence.

### Distinguish a small edit from a small change in computation

Some multi-entry alternatives changed fewer outputs than single-entry
edits. On the frozen probes, the number of changed receiver outputs
predicted downstream vote movement on a separate batch better than
parameter Hamming distance. Positive local gain itself transferred
less reliably. Of 48 free optima with positive local gain, 45 lowered
the full classifier's cross-entropy on the synthesis batch and only 21
lowered it on the independent batch. One combination of six individually
useful alternatives improved synthesis CE and worsened independent CE.
This gives separate roles to functional distance, exact local gain and
the empirical value of a composed update.

Count-directed generation exploited continuous variation in the
integer count while keeping proposals and execution discrete. A step
toward the requested side of a threshold can count as progress for
generating a proposal when the Boolean output is still insensitive.
The selected prefix must then earn its gain using the actual thresholded
outputs. With the old bit cost this recovered a useful coordinated
change in the collapsed model and gave little improvement to ordinary
shallow runs. Dropping the cost accelerated all three shallow runs
at first. All three later lost accuracy in at least one epoch. A fixed
movement penalty restrained the turnover in the matched seed-42 control
and did not yield a better final CE than ordinary greedy.

### Change the operating point and test what deeper computation contributes

The threshold is the part of this synthesis problem we can solve
analytically. Grouping signed evidence by count gives the exact score
for every threshold from one suffix scan. Fitting the threshold alone
could recover sensitivity in a frozen saturated bank with useful
downstream wishes. It was also a weak training system with fixed mixers.
Pairing the refit with ordinary greedy mixing gave the most reliable
learning benefit in this step. Across three shallow seeds it reduced
mean five-epoch validation cross-entropy from 0.9103 to 0.8861. The
comparison at width 128 produced only a small CE improvement and a
slight loss in accuracy for about twice the training CPU.

The two-bank identity pair sharpened what we mean by useful depth.
Greedy plus threshold raised seed-42 validation accuracy from 82.54%
to 85.14%. Restoring the second bank to its initial behavior lowered
the combined learner's accuracy by 0.28 points, compared with 3.90
points in the greedy control. Changing the operating point helped
the complete learner while reducing its reliance on learned changes
in the second bank. This extends the earlier distinction between
maintaining a usable pathway and synthesizing useful computation
along it.

### Keep history attached to a specific proposal and measure the cost of doing so

Step 10.6 taught us that discarding history hurts. Step 11 found a
case where the same coordinated proposal improved the full classifier
over eight later batches while its individual entries remained below
the ordinary inertia threshold. The tested proposal-memory control
therefore retained one anchored rewrite per receiver until its repeated
gain justified commitment or fell to zero. On the shallow learning
task it held almost 29 of 32 receivers pending on an average batch and
finished at 76.78%, below 84.14% for immediate count rewriting. A
persistent function can be worth recognizing. Holding an unproductive
proposal can also consume the receiver's opportunity to adapt as
the rest of the circuit learns.

We consolidate on ordinary FP32 bounded credit and greedy pressure
as the default, with operating-point refitting as the supported
extension. The Programmable Lottery Hypothesis now has to account
for reachable computations as well as representable ones. A useful
subprogram needs a route for evidence, an affordable synthesis
procedure, and replacements whose benefits transfer to the rest of
the circuit and to new examples. Maintaining those conditions together
is still the central difficulty in scaling the learner.

[Step 11 report](../reports/step11-computational-rewrite-synthesis.md)

## Step 12 — Make the receiving LUT learn and simplify the readout

### Put programmability back where the count is interpreted

Step 11 treated a learning update as a replacement of observed Boolean
behavior. Its most practical new replacement moved a threshold. Step 12
returned to the broader lookup–count–lookup design. A threshold is a
useful starting program for a receiving LUT. After initialization, each
count address can learn its own response. Given the signed wishes for
its output, the table groups the evidence by count and considers each
address separately. If the mixer also learns, the receiving table sees
the counts produced by the mixer's proposed edits and still uses the
original frozen evidence. This keeps the two operations coordinated
and processes historical support once per batch.

We also replaced the inherited sparse LUT-3 population head in the main
experiment. At width 128, every final hidden feature contributes one
programmable unary response to every class. The resulting 0–128 class
scores retain the same cross-entropy scale. The head uses 2,560
executable bits, a quarter of the inherited head's 10,240. Its static
structure allows us to force one hidden feature and evaluate the
simultaneous change to all class scores directly. Dividing the exact
scaled loss difference by its mathematical bound of two provides the
signed bounded wish for that feature. The earlier banks still propagate
bounded credit through their sensitive connections.

### Measure what the restored freedom actually buys

With the unary head, changing from a fixed threshold to a learnable
receiving LUT reduced mean validation CE from 1.3163 to 1.1358 in three
paired runs and improved each seed's accuracy. The programmable dense
head trained faster and averaged 87.37% versus 85.50% for the matched
inherited-head models. Their CE comparison went the other way, from
0.9696 for the inherited head to 1.1358 for the dense projection. The
simpler readout uses the hidden representation differently and learns
with stronger terminal wishes. The experiments do not isolate the
effect of exact intervention credit from those differences.

What the receiving LUT learned depended on the available readout. The
inherited head's programmable single bank changed only 22 receiving
entries on seed 42. The corresponding unary-head model changed 946.
Replacing the ordinary unary models' receiving functions with the
closest upward thresholds raised CE on every seed. Allowing a closest
step in either direction removed most of that loss. It still raised
CE by 0.0055–0.0210 across the three seeds and had little effect on
accuracy. The learned operating points and polarities account for most
of the gap to upward thresholds. The remaining nonmonotonic functions
provide a smaller reproducible increment, and some are visited on
substantial parts of the probe.

### Give weak repeated evidence a way to count

Ordinary pressure makes a consistent weak wish wait for enough absolute
mass. The statistical receiving control tracks a one-sided episode of
signed evidence and divides its sum by the square root of summed
squares. A fixed positive rescaling cancels. Four equally supportive
observations reach the test threshold regardless of their scale within
the tested numerical range. In the frozen MNIST assay, statistical
commitments agreed exactly at quarter, unit and fourfold evidence.
Ordinary edit counts varied sharply.

That mechanism gave a narrow improvement in mean shallow joint CE
from 1.1358 to 1.1224 and mixed accuracy. With the mixer fixed, it made
far more receiving edits with a slightly worse final result. It also
underperformed ordinary inertia in the paired two-bank run. This
extends Step 11's lesson on historical evidence. Repeated local support
can make a latent repair accessible. Its statistical value depends on
how reliably it helps the evolving executable and transfers to other
examples. We retain ordinary entry pressure as the default and the
self-normalized rule as a bounded experiment on receiving addresses.

### Verify that the second bank does useful work

Step 11's threshold extension raised one two-bank result while reducing
reliance on the second bank. Step 12's ordinary identity-initialized
two-bank learner improved CE and accuracy on all three seeds. Across
those fitted models, restoring the second bank to its starting identity
reduced accuracy by 30.94–56.36 points with the trained first bank and
readout held fixed. More than 2,100 newly active second-bank dependencies
learned on each seed. The bank's receiving functions stayed close to
their initialized thresholds. The added computation was useful and lay
principally in the learned mixer.

The simplest supported Step 12 learner combines dense unary
communication, freely editable receiving LUTs, exact bounded terminal
evidence, conditional receiving fits, and ordinary retained pressure.
We can now show where a learned program uses new dependency structure,
where changing count interpretation helps, and which advantages survive
when the receiving functions are compressed back to simple steps.

[Step 12 report](../reports/step12-programmable-lut-learning.md)

## Step 12.1 — Consolidate the learner as Lookup–Count–Lookup

Step 12 made the classifier a dense unary projection and showed that
receiving tables and later mixers could learn useful changes. The new
name reflects the computation itself. Each hidden layer looks up unary
contributions, counts them exactly, and interprets each count with a
programmable LUT. The output keeps only the unary lookup and count.
The active implementation keeps one sequential architecture. The older
routing, nonlinear readout, and rewrite studies are reproducible at
their original tags.

The cleanup first established exact equivalence with Step 12 while
retaining its numerical conventions. Then it put cross-entropy directly
on the integer counts and gave the exact final-feature intervention to
the backward pass without another scale adjustment. The mathematical
credit bound is now two for a final feature. The bounded average carries
that bound backward. Raw logits exposed FP32 saturation on a small
verification run, so Step 12's learning comparisons cannot establish
the effect of the new numerical convention.

The receiving-statistics experiment also changed its meaning. It now
accumulates individual examples' first and second moments at each
address. The same frozen evidence stream can be repartitioned without
a change to the mathematical moments. Commitment can still depend on
batch boundaries, since the executable changes the later evidence it
receives. The ordinary learner still provides a reference for those
future investigations. Step 12.1 verified execution, arithmetic, and
continuation without starting a new training comparison.

[Step 12.1 engineering report](../reports/step12-1-lcl-consolidation.md)

## Step 12.2 — Let statistical support govern executable edits

### Change the meaning of a count before changing the optimizer

Step 12.1 made integer counts the raw inputs to a softmax and exposed
a sharp change in the size of learning evidence. Step 12.2 asked
whether an LCL classifier could use those counts directly as class
evidence. Add-one smoothing gives every class positive probability,
even when every vote is zero. A hidden-feature intervention still
changes all affected classes together. Its exact loss difference is
the terminal wish.

The same frozen network made the numerical change visible. True-class
output wishes were much smaller under count normalization, and the
historical pressure threshold admitted no edit on the first 512-image
probe. A frozen pooled calibration restored early eligibility, then
the sustained run exposed almost the opposite problem. Many edits
became affordable at once. The ordinary probabilistic control kept
changing the mixer on a large scale and lost accuracy after a promising
first epoch. Absolute pressure can require a different setting when
the units change, and an accessible setting can still admit a set
that interacts destructively.

### Tie evidence to examples across the whole executable

We expanded the corrected first and second moments from receiving
tables to every programmable family. The mixer, receiving LUTs, and
output all use the same criterion. A supported entry can commit when its
current wish is favorable. The two moments retain direction and scale
information even after many weak observations. Retaining them was
consequential both ways. In a frozen assay, long history sustained
opportunities that a fresh accumulator missed and blocked other
candidates whose recent evidence was already strong.

Fixed fan-out addition preserves the relative strength of additive
wishes across the rows of a bank. In a matched two-bank run, its
first-bank wishes were exactly one 128th of the raw additive ones.
After rescaling, statistical eligibility and the sampled commitments
were identical through 16 updates. This validates the numerical
relationship on a safe sequential workload. It also clarifies why
a fixed factor and per-example sensitive-consumer averaging answer
different questions.

### Separate a useful edit from a useful commitment schedule

Thinning an eligible set reduces expected edit count and the probability
that many particular edits land together. It did not resolve the
calibrated absolute arm's large candidate populations. In one frozen
replay, isolated changes helped the separate batch while their joint
replacement harmed it.

The statistical learner started with smaller eligible populations.
On seed 42, deterministic support reached 84.62% after five epochs.
One-in-64 commitment reached 82.02% with nearly the same cumulative
edit count. What changed most was when the edits arrived. At batch
512, increasing the probability to match nominal opportunities per
example recovered most of the difference from batch 128 while using
only 540 updates. This separates the example-level unit of evidence
from the minibatch-level opportunity to install a change.

A two-bank model with fixed fan-out relied materially on its second
bank. Restoring its initial identity reduced validation accuracy from
82.12% to 24.74%. Depth still changes the character of useful learning:
the restored run exposes reliance on the fitted second bank even when
the gain over an independently trained one-bank model is small.

Across three circuit seeds, the deterministic statistical learner
averaged 84.98%, compared with 82.06% at one-in-64 and 83.52% for the
raw-softmax greedy reference. Count CE and raw CE scored the same
learned programs differently. At fifteen epochs the selected
deterministic run kept refining and reached 86.24% while the
calibrated absolute-pressure run finished at 44.62%. Correlated
random runs also gave a promising one-seed initialization outcome,
with a final visited sensitivity close to midpoint despite many more
transitions in the full table.

Our current minimal learner therefore uses normalized count
supervision, fixed fan-out evidence, and shared example-level
statistical support. Deterministic commitment is the simplest tested
rule with sustained results. Probabilistic commitment is still a
way to change the timing of executable adaptation. Its value depends
on how many changes qualify and how those changes interact.

[Step 12.2 report](../reports/step12-2-minimal-lcl-learning.md)

## Step 12.3 — Separate the cost of statistics from the behavior they induce

Step 12.2 settled on example-level signed and squared evidence and a simple test before installing an executable edit. Step 12.3 began by asking whether that method was slow in principle. Replaying the tagged model on the same five MNIST epochs located the practical cost in address grouping and moment alignment. Faster binary scaling, an equivalent squared eligibility test with boundary checks, and less rebuilding of moment arrays cut training CPU from 52.34 to 27.72 seconds on the matched host. The entry-level decisions, program, and stored moments agreed. Fixed or unscaled FP32 worked on the narrower probes. Raw softmax exercised the much wider exponent range, so the main learner retained per-entry scaling.

With the numerical method fixed, we could finally compare the two objectives under the same exact statistical rule. Count supervision turned off most of the class votes and learned to suppress rivals. Raw supervision retained more evidence-bearing votes and large constant offsets, creating a relative-score classifier with a different kind of readout. Both relied on learned relationships in the hidden mixer. The loss choice shaped the program even with the same intervention algebra. On the other hand, replacing magnitude history by counts of signs retained that algebra but lost much of its learning behavior. Frozen sign counts admitted many candidates absent under magnitude support. Along their own trajectory, however, they committed fewer useful changes and had worse transfer. Wide counters and an extra grouping pass also made the tested implementation larger and slower.

The batch and support experiments separated the reliability of evidence from when the model can act on it. Lower support let the first bank adapt sooner and more extensively. That behavior helped the shallow model even though sampled gains were often subadditive. At fixed support four, batches of 512 gave similar five-epoch validation performance with one quarter the update opportunities. The examples entering the sums were the same. Each batch size changed which current evidence was positive and which later examples saw newly installed bits.

Midpoint and correlated random runs produced different count interpretations and diversity across seeds, with mixed performance rankings. A stronger controlled lesson came from the two-bank latent comparison. Three programs initially copied exactly the same signals with the same mixers and matching exact source interventions. The unused receiving bits changed what a trial mixer edit could reach. The first moments and eligibility diverged before any program edits, and the fitted second banks learned different dependencies. Restoring them showed that useful later computation grew out of initially identical execution.

Depth then separated three regimes. Two random banks learned, and their useful second-bank receiving functions became largely threshold-like on occupied addresses. Four random banks showed wide approximate credit coverage and diverse features near chance performance. Their earlier-bank wishes agreed much less often with independent end-to-end interventions. Four identity banks learned early, then their representation narrowed as the first bank accumulated many edits. Raw addition reproduced that collapse exactly after accounting for the constant fan-out units. The experiment linked one reason for architectural difficulty to how local changes compose, alongside initialization and eligibility.

The connected controls used the same underlying Lookup–Count–Lookup operation. Accumulating banks added earlier hidden features at greater parameter and propagation cost. XOR provided a fixed path and a correction pathway whose joint source intervention was derived locally. Both pathways were important in the fitted program. Adding an identity bit to the receiving count seeded the same initial execution, but learning could lose sensitivity to that bit, especially near the output. Exact replay caught collective reversals in the failing four-bank chain. That failure motivated the single calibrated comparison of evidence-dependent and uniform stochastic commitments.

The priority rule finished ahead of the matched uniform rule but both forms of stochastic commitment declined, as did the deterministic four-bank chain. A separate frozen history assay found genuinely useful isolated flips held back by older negative evidence, alongside useful edits enabled by continued accumulation. One epoch of exposure as a forgetting half-life recovered many of those candidates on the frozen executable. Trained end to end, the same rule made more edits, narrowed the final representation, and performed worse. Local eligibility and exact isolated gain helped diagnose the failures without predicting the benefit of a new mechanism.

The consolidation is an efficient exact magnitude learner with deterministic commitment and the original programmable operations. Across three circuit seeds the shallow count learner improved with lower support, and batch 512 preserved much of its learning at lower CPU cost. With fifteen epochs and seed 42, support two reached 88.20%. Four-bank XOR improved from 81.30% to 84.94% at the same seed and outscored matched deep sequential models across all three seeds. One XOR confirmation dropped appreciably in the fifth epoch. Its continued performance and the restoration probes establish useful composition in this architecture, alongside the stronger predictive performance of the shallow count learner in this task. Future comparisons inherit the exact statistical reference and the distinction between local edits, jointly installed changes, and independently learned programs.

Pairing full-training and validation accuracy exposed two different failures. Four identity banks fell from 75.65% training and 75.06% validation at epoch two to 41.41% and 41.42% at epoch five. The collapse occurs on seen examples as well. Four random banks and sign history had poor training fit throughout. Raw softmax ended with about the same training accuracy as the shallow count reference after fifteen epochs, but validation lagged by 2.44 points. Its own train–validation gap widened even as both sets improved. This distinguishes the main deep learning failure from the weaker generalization of the raw-trained head on seed 42.

[Step 12.3 report](../reports/step12-3-efficient-learning-and-composition.md)

## Step 12.4 — Grow the shallow reference and test the geometry of individual edits

The lower support threshold and larger batch from Step 12.3 worked together. At width 128, support two with batch 512 retained the same example-level moments while installing changes on a different schedule. It reached 87.50% validation in 13.03 training CPU seconds. The same learning rule benefited from width 256 and width 512, which both improved full-training and validation fit. The wider head read more useful features, although feature covariance did not scale in proportion to the number of bits. The shallow width-512 reference crossed 90% validation on the selected seed in five epochs. Its later count loss kept improving as accuracy largely plateaued.

Boolean receiving bases separated what the program can compute from which transformations are easy to propose. All four codecs began with identical decoded tables and identical upstream wishes. The algebraic basis showed why full expressivity alone does not make an edit useful. On the first batch, its 2,402 supported receiving coefficients were partitioned into even-multiplicity classes on the occupied addresses. Collectively they changed unvisited table entries and left every observed receiving output in place. Hierarchical predicates shared evidence with less cancellation and were the strongest alternative, but point edits fitted better on all three matched seeds. The shared-history reconstruction worked on a frozen function with common history. Independent coefficient resets and changes in the decoded table broke the equivalence.

Persistent accumulating state and reversible coupling tested preservation at two different points in the computation. Persistent state kept earlier features visible to the head and later banks. Both tested widths had poor training fit, despite retaining codes and despite intervention evidence that some learned later banks mattered indirectly. Raw additive indirect credit could overwhelm small direct wishes while agreeing only weakly with exact forcing in early banks. Reversible coupling exactly retained a fixed state's information and initially gave better fits than the other deep structures. It still lost training fit on some trajectories, and longer training on seed 42 fell to 51.66% validation. A model can preserve its codes while degrading the class geometry that makes them useful.

The statistical mechanisms behaved differently on healthy shallow runs than on the failing chain in Step 12.3. Evidence priority improved on rate-matched uniform stochastic commitment on width 512. The deterministic reference remained cheaper and had better count CE. In the algebraic arm, both stochastic rules broke the opening cancellation and improved validation accuracy. The point learner still had the strongest overall fit at the same width. Starting with identical healthy width-512 histories after epoch five, a one-epoch half-life improved final validation from 90.04% to 90.56% and lowered count CE. It also increased turnover and CPU, and the short frozen test did not trace that gain to useful stale opposition alone.

The simplest supported default is a shallow point-basis program with deterministic magnitude history and count supervision. Width is a useful capacity knob. Equal expressive capacity across bases and exact information preservation across blocks establish mathematical properties, while train and validation trajectories establish whether the learner actually discovers stable predictive computation. The healthy continuation supports testing exposure weighting further as a specific refinement, with its current benefit measured on one circuit seed.

[Step 12.4 report](../reports/step12-4-boolean-learning-geometry.md)
