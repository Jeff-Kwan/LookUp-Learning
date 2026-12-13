# Step 9 — Coherent programmable learning

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Implementation

Step 8 established that a more accurate backward direction can produce worse
learning, that an accumulating body can train when a layered body struggles,
and that separately useful truth-table and route changes can interfere when
committed together. Step 9 isolates three responses to those findings. It
preserves signed information during backward propagation, conditions the
truth-table proposal on a candidate operand, and redistributes access to
earlier learned stages.

All learning runs use one pass over 55,000 binarized MNIST images, 5,000
validation images, and all 108 updates, including the final 216-example batch.
The dataset split seed is 42 and the training order seed is 4201. Each hidden
unit is a LUT-5. The final-stage head has ten populations of 128 LUT-3 votes,
with multiclass margin 32. Every LUT entry and enabled selector uses the
same inertia \(H=32\). The official test split was reserved.

### Packed signed paths and weighted LUT fitting

For each signal and example, the backward pass keeps arbitrary-width
nonnegative counts \(P,N\) on packed integer bit planes. A direct positive
or negative observation adds a unit to the corresponding count. Each
consumer's local Boolean derivative masks, preserves, or swaps the two
counts. Repeated source slots use a single derivative that changes all
occurrences together. Thus \(c=P-N\) and \(m=P+N\) give signed credit and
active path mass. The backward traversal propagates both counts until they
are consumed. They remain available even if \(c=0\) locally. Signed credit
is a path-wise surrogate for a simultaneous downstream intervention.

For a pattern mask \(M_p\), evidence is the weighted sum of the signed
preferences on its rows. Each weight plane adds
\(2^b \operatorname{popcount}(M_p\land P_b)\) or subtracts the corresponding
negative-plane count. The fitting planes encode the selected weight
\(w\), which may differ from the raw path counts.

| Method | Backward information | Fitting weight per example |
| --- | --- | --- |
| Consensus | Ternary unanimity | Ternary ±1 or 0 |
| 2:1 supermajority | Ternary 2:1 rule | Ternary ±1 or 0 |
| Majority | Ternary net direction | Ternary ±1 or 0 |
| Signed–sign | Full signed paths | \(\operatorname{sign}(c)\) |
| Signed–raw | Full signed paths | \(c\) |
| Signed–normalized | Full signed paths and mass | \(\operatorname{round}(16c/m)\) |
| Local–normalized | Ternary net direction | \(\operatorname{round}(16(N^+-N^-)/(N^++N^-))\) using local ternary request counts |

The packed normalization uses bit-sliced comparisons and subtraction.
Nearest integers win, with ties away from zero. Empty or perfectly
cancelling positions have zero fitting weight. Local normalization sends
the unquantized ternary direction upstream. Both normalized methods use
\(H_{\mathrm{encoded}}=512\), so a weight of 16 contributes one ordinary
unit to inertia. Raw fitting uses \(H=32\) directly, exposing path
amplification to the existing optimizer.

### Coherent one-selector optimization

The adaptive comparison enables only port zero of each LUT, including
the head votes. The frozen and adaptive controls share the same two
references, selected initial routes, and tables within each circuit seed.
Each candidate route partitions the frozen batch into its own input
patterns. The ideal bit follows the sign of its pattern evidence \(g_p\),
retaining the old bit if \(g_p=0\). Its minimum weighted disagreement is
\((\sum_x |w_x|-\sum_p |g_p|)/2\).

For the executable proposal, each edit pays its remaining inertia
\(H-a\). On either route a table bit flips exactly when
\((1-2T_p)g_p\ge H-a_p\). The minimized table objective
\(J_T^*(r)\) is disagreement plus the chosen table edits' costs.
The selector receives evidence \(J_T^*(0)-J_T^*(1)\) and uses ordinary
inertia. This solves the two-route joint objective with the existing
flip-on-equality rule. The chosen route determines both the executable
table and the pressure transition. In the invalidation control, only
the alternate candidate starts with zero table pressure, in both
scoring and the committed transition. Selector pressure follows the
same rule in both modes.

All instructions read one trace and the old optimizer state and commit
simultaneously. Because the original instruction remains feasible and
edit costs are nonnegative, the chosen instruction cannot increase its
own frozen weighted disagreement. The downstream objective can still
increase after a global commit.

## B. Backward evidence

The first read-only probe used the same 512 training examples and direct
objective wishes for all seven merge rules. It sampled three signals per
hidden stage, stratified by selected fanout, and compared an approximate
direction to the exact margin-loss difference from forcing each signal to
zero and one. Exact recall divides correct approximate directions by all
nonzero exact directions. Precision divides correct directions by all
nonzero approximate directions, including positions where the exact
direction is zero.

| Archived frozen circuit | Consensus exact recall | 2:1 | Majority | Signed–sign | Signed–normalized | Local–normalized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow width 128 | 56.4% | 80.1% | 82.9% | 92.0% | 92.0% | 82.9% |
| Four-stage layered | 56.6% | 75.2% | 77.2% | 86.7% | 86.2% | 77.2% |
| Four-stage accumulating | 63.4% | 88.5% | 93.2% | 93.2% | 93.2% | 93.2% |
| Shallow width 512 | 85.0% | 91.9% | 91.9% | 97.1% | 97.1% | 91.9% |

Signed–raw has the same nonzero directions as signed–sign. On the ordinary
deep circuit, missing-credit positions dropped by 401 from majority to signed–sign
(616 to 215). Wrong-sign positions rose from 320 to 331 and false
nonzero positions rose from 343 to 350. Precision moved
from 82.7% to 84.0% and coverage from 62.5% to 69.1%. Full normalization
rounded away 40 of the sampled deep positions on which raw signed credit
was nonzero (0.94%). That removed 20 correct, 17 wrong, and three
false directions. Precision reached 84.3% and coverage 68.5%. Mean
absolute agreement before rounding was 0.511 on correct and 0.236 on
wrong directions in the layered sample, 0.654 and 0.401 in the shallow
sample, and 0.806 and 0.727 in the accumulating sample. These conditional
means show some separation alongside high-agreement errors. The
criterion is a correlated path vote, without a calibration guarantee.

Path multiplicity can raise the effect on pressure without providing
independent evidence. The all-positive reconvergent regression propagates
\(3^{42}=109{,}418{,}989{,}131{,}512{,}359{,}209\) to an input with an
exact output effect of one. In the MNIST layered circuit, large
multiplicity also appeared at realistic widths. Whole-pass peak signed
magnitude and path mass were 103 and 147, with 313,096 positions receiving
both signs and 44,843 exactly cancelling. The maximum sampled signed
magnitude by hidden stage was 55, 23, 11, and 8 in upstream-to-downstream
order. The normalized sample's mean absolute quantization error was
0.0097 on the unit agreement scale. Average absolute table-entry evidence
was 2.52 for consensus, 2.70 for signed–sign, 7.67 for signed–raw, 2.33 for
full normalization, and 2.55 for local normalization in ordinary
evidence units. The machine-readable probe retains the path mass, signed magnitude, cancellation, fixed-point
error, and direction-conditional agreement for every sampled signal,
together with whole-pass peak storage and backward timing.

### From direction quality to executable changes

The ordinary deep model isolates the main difference. Preserving magnitude
during the backward pass improved frozen exact-direction recovery. With
unit sign fitting, the same geometry averaged 363 table-entry rewrites
per update and finished at 10.18% validation. Raw fitting made 972 rewrites
per update and finished at 13.40%. Full normalization averaged 72 rewrites
and reached 59.52%. Consensus averaged 105 and reached 28.76%. The
normalized arm still supplied nonzero evidence to 74.0% of table
entries per update, compared with 68.5% for consensus. The average
pressure in equivalent units fell from 5.59 to 4.53, and consecutive
rewrites fell from 1.6 to 0.1 per update. On the 13 monitored
minibatches, 12 improved under both rules, with mean exact update
loss changes of −0.73 and −0.51 per example for normalized and
consensus respectively. The fraction of head votes changed in those
updates fell from 20.0% to 1.8%. This arm was learning with smaller
executable perturbations and more broadly distributed evidence.

Local normalization averaged 174 rewrites and reached 19.18% in the
same deep circuit. The distinction between local vote agreement and
full-path agreement mattered at this depth. In the shallow circuit local
normalization led the new variants on seed 42 at 86.56%. Signed–sign
started much more slowly than consensus and nearly caught it by the final
update. The shallow raw arm averaged 972 rewrites, changed 42.6% of votes
in the monitored updates, and ended with 45.2% of predictions on one class.

The four-stage accumulating control was already trainable. Full
normalization reached 78.74% at update 27 versus 64.66% under consensus.
It finished slightly behind consensus, 86.86% versus 87.46%, with 113
versus 175 average rewrites. Raw weighting rewrote 888 entries per update,
with 73 consecutive reversals, and finished at 41.16%. Its mean sampled
training-batch loss delta was still −0.90 per example, close to consensus
at −0.83, because large gains on some batches offset regressions on other
batches. The number of improvements and the subsequent validation path
give context that a mean exact same-batch delta alone misses.

## C. Conditional dependency usefulness

The first diagnostic held current selected routes and learned tables fixed
in two Step 8 executables. It retained port-zero candidate metadata and
used zero pressure, since the serialized programs contain no optimizer
memory. It scored all 1,792 alternatives per program on the same
512-image batch under consensus. A route was counted as newly attractive
when it was tied or worse under the current table but strictly better
than the current route under the indicated conditional fit.

| Frozen seed-42 program | Zero old-table route evidence | Alternate preference changed after ideal fit | Newly attractive after ideal fit | Newly attractive after table costs | Coherent routes committed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four-stage body, adaptive majority | 601 | 617 | 378 | 0 | 0 |
| Four-stage all-state, adaptive consensus | 604 | 582 | 253 | 31 | 5 |

Of the 378 newly attractive alternatives in the body, 127 had been tied
under the current table and 251 had been worse. In the all-state
executable those counts were 92 and 161. None of the 31 all-state routes
newly attractive after table costs cleared the selector cost. Only
one of 353 ideally favored alternatives was selected. The opportunity
diagnostic therefore measures a change in the information available to
dependency learning. Most of the ideal opportunity was outside the
executable changes the fixed inertia admitted on this batch.

The synthetic ignored-port control gives both routes a cost of two under
the existing LUT, and the ideal alternate cost is zero. At the fixture's
inertia the alternate with its fitted table lowers exact classification
loss by two and the baseline optimizers leave the executable unchanged.
This verifies that a newly useful route can be committed when the
conditional gain clears the relevant edit costs.

## D. Coherent instruction optimization

The archived All4 executable demonstrates both interaction levels. The
frozen baseline margin loss on 512 examples was 12,583. The four proposed
changes were always scored from that same executable.

| All4 proposal | Frozen local disagreement Δ | Exact classification loss Δ | Changed instructions |
| --- | ---: | ---: | ---: |
| Tables only | −4,135 | −1,827 | 100 |
| Routes only | −300 | −272 | 8 |
| Independent combined | −4,221 | −1,841 | 102 |
| Coherent | −4,211 | −1,845 | 102 |

Adding the local executable edit costs changes the comparison. The joint
local objective fell by 947 with coherence and by 765 with independent
updates. All six independent same-instruction dual edits were destructive,
with an interaction of +214 in weighted local disagreement and +214 in
the sum of their exact isolated classification interactions. Coherence
selected one parameter family on each of those six instructions. A
deliberately selected eight-instruction subset containing all six dual
edits still showed a positive between-instruction interaction of +26
independent and +25 coherent. These sums describe that subset. The
complete-executable improvement remained similar across optimizers.

### Paired accumulating-body training

At the shared seed-42 initial state, the exact batch-loss deltas were
−105 for the table-only proposal, −742 for routes only, −185 for
independent combined, and −367 for coherent. Independent dual edits
had weighted same-instruction interaction +607 across 12 instructions.
The one coherent dual edit had interaction −35. Diagnostic samples from
the trained states changed much less on the same fixed probe batch.
In the retained-pressure final checkpoint only one instruction had
both edits in each replay, with local interactions +7 independent and
−3 coherent. The conditional opportunity counts from 96 port-zero
samples across start, halfway, and finish were 15, 13, and 27 newly
attractive after ideal fitting. The numbers fell to 1, 0, and 0 after
table edit costs. The first probe would commit one selector overall and
neither later probe would commit any. Those are frozen replay counts.
Actual training used fresh batches and accumulating pressure across
all 108 updates. On the targeted six-edit subset of the common
initial state, the sum of exact isolated within-instruction
interactions fell from +312 to −35. The between-instruction effects
were +75 and +77 on the respective subsets.

| Seed-42 optimizer, consensus | Table flips/update | Selector flips/update | Exact joint Δ per example | Exact table-only Δ | Exact route-only Δ | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 174.7 | 0 | −0.83 | | | |
| Independent | 174.9 | 25.00 | −0.62 | −0.60 | −0.86 | +0.85 |
| Coherent, retain | 159.1 | 25.10 | −0.79 | −0.79 | −0.91 | +0.90 |
| Coherent, invalidate | 86.8 | 11.19 | −1.02 | −0.89 | −0.38 | +0.25 |

The edit counts average all 108 updates. The objective columns average
13 sampled minibatches. Each separate edit family is rescored from the
frozen pre-update state. These interactions combine within- and
between-instruction effects for actual global commits. The coherent
and independent runs visited different optimizer states after their
first update. The table therefore describes on-policy behavior,
whereas the replay above compares both estimators on the same state.

Retained-pressure coherence modestly improved the seed-42 endpoint
over independent updates, 86.86% versus 85.90%, and still trailed the
87.46% frozen control. Invalidation cut table flips almost in half
relative to retained-pressure coherence and selector flips from 25.10 to
11.19. It produced the best early trajectory among these optimizers
and the largest mean same-batch decrease, then finished at 86.20%.
A smaller interaction on the actual update can reflect fewer simultaneous
changes as well as better coordination.

The common update-zero probes for seeds 43 and 44 also gave positive
local interactions for every independent dual edit and negative
interactions for every coherent dual edit. Summed within-instruction
interactions were +775 versus −48 and +2,772 versus −305. Exact
full-batch loss rose by +1,001 independent and +755 coherent at seed
43 and by +131 with both methods at seed 44. Their targeted
between-instruction interactions remained positive under both methods.
Together with the shared seed-42 result, this reproduces the local
effect and separates it from an exact global objective guarantee.

### Repeating the optimizer comparison with signed–normalized credit

Full normalization was selected for this repeat because it changed the
deep learning dynamics substantially and gave the four-stage
accumulating body a faster initial trajectory with fewer rewrites.
The seed-42 fixed, independent, and retained-pressure coherent arms
finished at 86.86%, 86.24%, and 87.36%. The independently fitted arm
averaged 111 table and 16.49 selector flips per update, versus 131
and 20.12 under coherence. Both reduced exact loss on all 13 monitored
batches. Their mean update deltas were −0.95 and −0.85 per example.
At validation the coherent arm's mean loss was 12.31 versus 13.59
independent, on the same 28,416-bit budget. It used 64.35 CPU seconds
versus 47.90. This provides a positive one-seed interaction between
bounded credit and coherent fits. At their common initial state
independence produced 13 destructive dual edits with summed local
interaction +645.44 in ordinary evidence units. Coherence produced
one beneficial dual edit at −35. The exact full-batch loss delta
improved from −283 to −452 on that state. On-policy interaction across
the separate edit-family rescoring increased from +0.35 to +0.55
per sampled example under coherence. The separately trained fixed
consensus reference reached 87.46% at much lower CPU cost.

## E. Computational accessibility

The available references were identical within each architectural
budget. At hidden stage four, the 784 raw pixels and three learned
banks of 128 gave raw pixels 67.1% nominal probability under
uniform-signal access and 25% under bank sampling. The bank policy
draws among nonempty banks before drawing among eligible signals.
It applies to the body and to the alternate candidate of an enabled
body port. The head still reads the last hidden stage. The two access
policies share tables and a circuit seed while drawing different
selected body graphs.

| Seed-42 fixed body | Raw slots in final hidden stage | Active hidden LUTs | Selected nonadjacent learned slots | Longest selected path |
| --- | ---: | ---: | ---: | ---: |
| Four-stage, uniform signals | 430/640 | 351 | 237 | 5 |
| Four-stage, uniform banks | 172/640 | 466 | 536 | 5 |
| Eight-stage, uniform signals | 284/640 | 686 | 1,222 | 8 |
| Eight-stage, uniform banks | 86/640 | 858 | 2,296 | 9 |

At the end of the four-stage fixed run, the final stage's learned-bank
counts were 70, 77, and 63 with uniform signals and 151, 153, and 164
with bank access. Selected dependencies of fixed executables were
unchanged during training by construction. With adaptive coherence
the uniform stage-four raw share went from 67.19% to 67.81% of
selected slots, and from 64.84% to 61.72% of its port-zero alternate
slots. The bank-balanced shares went from 26.88% to 27.34% selected
and from 27.34% to 25.00% alternate. Under bank balance 244 body
selectors flipped at least once and 167 of 512 ended on their alternate.
The final graph had 539 nonadjacent learned selected slots, up from 536.
Uniform coherent routing finished with 230, down from 237.

### Functional access

A distinct consumer counts as path-sensitive on rows where it responds
to the intermediate signal and a sensitive path continues to a head
vote. The following measurements exclude the last hidden stage, whose
inputs flow directly to the head. A varying reused signal must take
both values on sensitive rows and have at least two sensitive active
consumers. Exact effects are independently measured by forcing each
sampled signal to zero and one and rerunning its downstream graph.
Multiple effects on one image can appear in the totals across sampled
signals.

| Seed-42 final body | Earlier varying reused LUTs | Earlier LUTs with multiple sensitive consumers on one row | Changed output vote rows | Changed margin-loss rows |
| --- | ---: | ---: | ---: | ---: |
| Four-stage fixed, uniform | 57 | 58 | 1,966 / 6,144 | 1,231 / 6,144 |
| Four-stage fixed, banks | 222 | 227 | 3,763 / 6,144 | 2,169 / 6,144 |
| Eight-stage fixed, uniform | 180 | 169 | 3,418 / 14,336 | 1,967 / 14,336 |
| Eight-stage fixed, banks | 461 | 447 | 4,743 / 14,336 | 2,873 / 14,336 |
| Four-stage coherent, uniform | 56 | 50 | 1,362 / 6,144 | 818 / 6,144 |
| Four-stage coherent, banks | 203 | 227 | 3,659 / 6,144 | 2,146 / 6,144 |

The fixed banks began with 242 versus 69 varying reused earlier LUTs at
four stages and 522 versus 239 at eight stages. The mechanism had an
immediate effect on functional access in randomly initialized circuits.
The advantage remained after learning, with more actual output and
margin changes from frozen interventions. However, the route learners
changed the number of selected nonadjacent references only modestly,
and the fixed bank runs had fewer varying reused LUTs at the endpoint
than at initialization. A forcing probe establishes influence on
output behavior. It can reveal either beneficial or harmful effects
and can travel through short or long paths in the same circuit.

The four-stage fixed bank result on seed 42 was 87.16% versus 87.46%
with uniform signals, with smaller validation margin loss of 12.54
versus 12.95. The eight-stage bank control fell from 86.92% to 84.94%
with larger loss. In the coherent four-stage arm, bank balance
increased functional access while validation moved from 86.86% to
86.42%. The available evidence establishes use of earlier
intermediates and leaves the gain attributable to learning longer
useful chains unresolved.

## F. Learning results

These seed-42 results use the final executable at update 108. The
clock column records training CPU including batch diagnostics, with
evaluation and frozen study time accounted for separately in the
archives. The fixed rows count executable table parameters. The
explicit one-port frozen consensus replay used
26,624 table bits and gave identical predictions and checkpoints to
the fixed four-stage accumulating consensus row in 17.86 CPU seconds.

| Architecture | Credit | Instruction optimizer | Parameter bits | Final train | Final validation | Training CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2×128 layered | Consensus | Fixed | 18,432 | 85.48% | 84.98% | 14.83 s |
| 2×128 layered | Signed–sign | Fixed | 18,432 | 85.42% | 84.96% | 20.35 s |
| 2×128 layered | Signed–raw | Fixed | 18,432 | 12.60% | 12.26% | 26.37 s |
| 2×128 layered | Signed–normalized | Fixed | 18,432 | 85.72% | 85.22% | 34.38 s |
| 2×128 layered | Local–normalized | Fixed | 18,432 | 86.70% | 86.56% | 27.58 s |
| 4×128 layered | Consensus | Fixed | 26,624 | 30.08% | 28.76% | 20.88 s |
| 4×128 layered | Signed–sign | Fixed | 26,624 | 9.86% | 10.18% | 29.03 s |
| 4×128 layered | Signed–raw | Fixed | 26,624 | 13.96% | 13.40% | 39.39 s |
| 4×128 layered | Signed–normalized | Fixed | 26,624 | 59.92% | 59.52% | 50.41 s |
| 4×128 layered | Local–normalized | Fixed | 26,624 | 19.49% | 19.18% | 40.00 s |
| 4×128 accumulating | Consensus | Fixed | 26,624 | 87.63% | 87.46% | 17.58 s |
| 4×128 accumulating | Signed–sign | Fixed | 26,624 | 85.34% | 85.20% | 23.64 s |
| 4×128 accumulating | Signed–raw | Fixed | 26,624 | 40.54% | 41.16% | 30.75 s |
| 4×128 accumulating | Signed–normalized | Fixed | 26,624 | 86.93% | 86.86% | 39.77 s |
| 4×128 accumulating | Local–normalized | Fixed | 26,624 | 86.15% | 86.26% | 31.86 s |
| 4×128 accumulating | Consensus | Independent | 28,416 | 86.13% | 85.90% | 24.92 s |
| 4×128 accumulating | Consensus | Coherent, retain | 28,416 | 87.37% | 86.86% | 44.46 s |
| 4×128 accumulating | Consensus | Coherent, invalidate | 28,416 | 86.44% | 86.20% | 45.37 s |
| 4×128 accumulating | Signed–normalized | Independent | 28,416 | 86.94% | 86.24% | 47.90 s |
| 4×128 accumulating | Signed–normalized | Coherent, retain | 28,416 | 87.58% | 87.36% | 64.35 s |
| 4×128 accumulating, banks | Consensus | Fixed | 26,624 | 87.05% | 87.16% | 19.84 s |
| 8×128 accumulating | Consensus | Fixed | 43,008 | 86.62% | 86.92% | 26.98 s |
| 8×128 accumulating, banks | Consensus | Fixed | 43,008 | 84.61% | 84.94% | 30.35 s |
| 4×128 accumulating, banks | Consensus | Coherent, retain | 28,416 | 87.18% | 86.42% | 49.95 s |

For measured continuity, the two layered consensus executables and the
fixed accumulating consensus executable match the Step 8 selected
operands and tables after the complete epoch. The eight-stage fixed
control also reproduced 86.92%. The archived majority and supermajority
seed-42 endpoints give the same-control comparisons below. The wider
Step 8 archive distinguishes width-512 consensus at 90.60% from
width-512 majority at 89.68%.

| Seed-42 fixed architecture | Consensus | Majority | 2:1 supermajority |
| --- | ---: | ---: | ---: |
| Two-stage layered width 128 | 84.98% | 86.00% | 84.10% |
| Four-stage layered width 128 | 28.76% | 9.72% | 10.70% |
| Four-stage accumulating width 128 | 87.46% | 63.36% | 86.88% |

Validation accuracy curves are shown at the five fixed checkpoints.
Loss is the final hinge-margin loss per example. Class margin is the
correct class score minus its strongest competitor.

| Condition | 0 | 27 | 54 | 81 | 108 | Final loss | Mean class margin | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shallow-consensus | 10.36% | 70.38% | 81.74% | 83.78% | 84.98% | 13.50 | +22.90 | 1.18% |
| shallow-signed-raw | 10.36% | 14.94% | 15.08% | 13.42% | 12.26% | 47.93 | -15.93 | 7.40% |
| shallow-local-normalized | 10.36% | 69.86% | 83.62% | 85.94% | 86.56% | 12.84 | +23.27 | 1.38% |
| deep-consensus | 9.44% | 12.24% | 12.38% | 27.24% | 28.76% | 34.34 | -1.56 | 13.12% |
| deep-signed-normalized | 9.44% | 26.38% | 39.88% | 49.78% | 59.52% | 26.39 | +6.72 | 4.82% |
| deep-local-normalized | 9.44% | 11.90% | 9.88% | 11.40% | 19.18% | 34.22 | -2.20 | 23.40% |
| body4-consensus | 9.72% | 64.66% | 82.18% | 86.78% | 87.46% | 12.95 | +21.92 | 1.14% |
| body4-signed-normalized | 9.72% | 78.74% | 84.40% | 85.64% | 86.86% | 13.37 | +21.71 | 1.32% |
| body4-independent-consensus | 9.72% | 55.58% | 82.46% | 84.98% | 85.90% | 13.55 | +21.65 | 1.14% |
| body4-coherent-consensus | 9.72% | 44.26% | 82.12% | 86.24% | 86.86% | 13.14 | +22.13 | 1.32% |
| body4-invalidate-consensus | 9.72% | 78.96% | 83.06% | 85.58% | 86.20% | 13.75 | +21.00 | 1.20% |
| body4-independent-signed-normalized | 9.72% | 77.98% | 82.98% | 85.82% | 86.24% | 13.59 | +21.29 | 1.38% |
| body4-coherent-signed-normalized | 9.72% | 65.68% | 85.26% | 86.94% | 87.36% | 12.31 | +23.64 | 1.06% |
| body4-banks | 9.82% | 73.10% | 83.54% | 86.00% | 87.16% | 12.54 | +23.39 | 1.54% |
| body8-consensus | 9.84% | 77.00% | 83.64% | 86.54% | 86.92% | 13.21 | +21.89 | 1.48% |
| body8-banks | 9.94% | 55.50% | 75.30% | 81.18% | 84.94% | 14.79 | +20.24 | 1.68% |
| body4-banks-coherent | 9.82% | 67.94% | 82.20% | 85.32% | 86.42% | 12.91 | +22.98 | 1.36% |

The layered consensus endpoint never predicted digit **2** and put
25.32% of predictions on digit **6**. The full normalized model predicted
all ten classes, and its largest class accounted for 14.94% of
predictions. Recall for digit **2** rose from zero to 39.72% on seed 42.
Its weakest recall was 16.59% for digit **5**, which remained far below
its 95.02% recall for digit **1**. The raw shallow endpoint never
predicted four classes and put 45.22% of predictions on digit **5**.
The result archives retain all per-class recalls, precision, and
prediction counts at every checkpoint.

### Three-seed confirmation

| Condition | Seed 42 | Seed 43 | Seed 44 | Mean validation |
| --- | ---: | ---: | ---: | ---: |
| Shallow consensus | 84.98% | 85.22% | 85.16% | 85.12% |
| Shallow local–normalized | 86.56% | 84.60% | 85.80% | 85.65% |
| Layered four-stage consensus | 28.76% | 25.06% | 26.32% | 26.71% |
| Layered four-stage signed–normalized | 59.52% | 55.44% | 56.98% | 57.31% |
| Accumulating fixed consensus | 87.46% | 87.44% | 86.32% | 87.07% |
| Accumulating one-port independent consensus | 85.90% | 87.56% | 87.16% | 86.87% |
| Accumulating one-port coherent consensus | 86.86% | 86.42% | 87.72% | 87.00% |
| Accumulating fixed bank-balanced consensus | 87.16% | 86.00% | 86.14% | 86.43% |

The controls for seeds 43 and 44 come from Step 8, using the same
construction, data, objective, and H. Full normalization gained 30.76,
30.38, and 30.66 percentage points in the ordinary deep circuit. Local
normalization's shallow improvement varied by seed. Coherent routing
beat independent routing on two seeds and was behind on the third.
The fixed accumulating reference had the highest mean among the
four-stage consensus controls. Bank balance improved access on the
probed models while its four-stage validation endpoint was slightly
lower on every paired seed.

## G. Computational performance

The kernel benchmark uses frozen all-zero OR DAGs with known positive
local sensitivities. Each packed signed score was checked against the
independent scalar recurrence outside the timed section. The same
27 configurations vary batch size from 128 to 1,024, fanout from 1 to
32, and depth from 1 to 8. Graph width grows with the input fanout in
this fixture. Timings are medians of five CPU measurements.

| Examples | Input fanout | Depth | Scalar signed CPU | Packed signed CPU | Packed normalized CPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32 | 8 | 8.20 ms | 16.21 ms | 34.75 ms |
| 512 | 32 | 8 | 36.18 ms | 18.88 ms | 43.00 ms |
| 1,024 | 32 | 8 | 76.63 ms | 18.05 ms | 41.44 ms |

The largest fixture had path mass 69,984 and needed up to 32
positive-plus-negative count planes for one signal. Packed raw arithmetic
was 4.25 times faster than the scalar signed recurrence there. At 128
rows the packed overhead dominated. The normalized timing includes
fixed-point conversion. The scalar column measures signed credit only.
The controlled cases establish representation costs at these sizes.

On the frozen layered MNIST circuit, the uninstrumented backward pass
took 87.8 ms for consensus, 150.8 ms for signed–sign, 167.8 ms for raw,
277.0 ms for full normalization, and 186.7 ms for local normalization.
Table-entry fitting then took 24.4, 24.3, 97.4, 102.6, and 100.8 ms,
respectively. In a separate instrumented full-normalization pass,
sensitivity, signed count aggregation, and normalization consumed
106.9, 63.4, and 122.0 ms. Accumulating \(P,N\) represents path mass
and signed credit in one operation. Materializing \(P+N\) for division
is included in normalization. Phase instrumentation has overhead and
is reported separately from the uninstrumented backward medians.

This circuit's normalized pass had at most 14 count planes per signal,
7,057 live count planes at its peak frontier, and 22,594 packed fitting
planes returned. At one fixed 64-byte payload per 512 example bits the
last two counts correspond to 441 and 1,412 KiB. These separate payload
estimates exclude Python object overhead and do not describe a combined
live peak. The epoch archives also give the Linux worker process peak
resident set. A worker reused by a sweep can carry the high-water mark
from an earlier condition.

On the four-stage body, independent consensus training evaluated 171,561
old-LUT alternatives and used 24.92 CPU seconds. Retained-pressure
coherence evaluated 174,469 alternative routes and constructed 348,938
candidate profiles including current routes. It took 44.46 CPU seconds,
including 2.82 s for route-pattern construction, 14.64 s for weighted
conditional profiles, and 5.44 s for optimizer transitions. Invalidation
used 45.37 CPU seconds and constructed 349,726 profiles. These counts
include the head. Cells without nonzero fitting evidence skip pattern
construction. The batch-level optimizer also accounts for traversal,
operand effects, allocation, and diagnostics. Overall training wall time
depends on concurrent runs and is recorded separately from CPU time.
For example, the seed-42 deep consensus and full normalized outcomes
used 20.88 and 50.41 training CPU seconds and 43.62 and 88.44 training
wall seconds. The MNIST worker high-water marks in the three-worker
credit sweep ranged from 45.6 to 53.1 MiB. The serial consensus
routing process reached 144.4 MiB, including the process that
prepared MNIST and its diagnostic working state. The two RSS settings
therefore describe different worker lifetimes.

## H. Theoretical implications

**Credit recovery and plasticity are separable.** Full signed propagation
keeps signed path contributions from disappearing at intermediate
junctions. This raises exact isolated direction recall on the layered
models. Training with the resulting sign is sufficient to produce extra
turnover and, on the deep circuit, lose usable computation. Changing
only the magnitude supplied to fitting, with the same signed recurrence,
made the difference there. Raw magnitude sometimes gave very large
edit evidence to redundant paths. Bounded magnitude let conflicting
positions contribute fractional evidence while unanimous positions
retained full unit strength.

**The magnitude of directional agreement is a useful control signal in
some geometries.** The deep normalized run still offered evidence to
more entries than consensus, while changing many fewer downstream
signals. Its advantage therefore has a falsifiable joint signature:
broad weak evidence, fewer rapidly reversed table edits, and increasingly
useful fit across the full epoch. The local variant can be effective
in a shallow geometry and the full ratio is more informative for the
tested deep one. Normalization changes the relative weights on examples
that share a LUT pattern. It can change a pattern's fitted majority even
when every example's credit direction is preserved. Strong agreement
can still be wrong under reconvergence or a coupled classification loss.

**The instruction is a natural exact local optimization unit.** The
meaning of a LUT entry changes when a selected operand changes. Profiling
the actual table proposal under each route addresses that coupling in
a single frozen subproblem, with the same numerical threshold and
existing pressure rule. The ideal table diagnostic asks what a route
could compute given a free fit. The executable profile asks what can
be reached on this batch under remaining inertia. The difference is
large in these experiments. It makes conditional gain a diagnostic of
unrealized capacity as well as a tool for proposing edits.

**Effective smoothness depends on edit composition.** Jointly optimizing
a table and route controls one source of local incompatibility. It leaves
other instructions' output wishes and operand traces frozen. Separate
joint optima can invalidate each other when all edits are executed,
and the exact classification distance from the additive prediction
remains measurable. Pressure invalidation improved some short-term
metrics while reducing edit opportunities and changing later behavior.
Across the observed runs, locally productive changes, loss reductions
on a frozen batch, and validation learning each require their own
measurement.

**Computational access can create real reuse before the optimizer acts.**
Uniform-by-bank access puts earlier values on more sensitive paths
and makes their forced values consequential deeper downstream. The
strongest structural change is already present at initialization.
Under the tested fixed and one-port geometries the final readout can
use a wide variety of earlier computations, while stronger aggregate
accuracy and causal evidence for learning progressively longer chains
remain separate questions.

## I. Hypothesis assessment

| Hypothesis | Assessment | Evidence |
| --- | --- | --- |
| H9.1 Magnitude preservation | Supported | On three of the four frozen circuits, full signed paths recovered more exact directions than ternary majority. Direct sign fitting still struggled in the layered deep network. |
| H9.2 Agreement-dependent plasticity | Supported in the ordinary four-stage layered circuit | At fixed H, full normalization reached 57.31% versus 26.71% mean over three starts, with fewer and smaller executable rewrites. Benefits were limited or mixed on the shallow and accumulating controls. |
| H9.3 Computational efficiency | Supported at the tested sizes | Packed signed arithmetic matched the scalar reference and used 4.25 times less CPU at the largest controlled workload. Full normalization completed all MNIST runs with a measurable CPU premium for these tested networks and was slower than scalar signed arithmetic on some small workloads. |
| H9.4 Conditional dependency evaluation | Supported | Conditional fitting exposed routes unattractive under the current LUT. Only a small fraction passed table and selector edit costs in frozen replay. |
| H9.5 Coherent instruction optimization | Supported for within-instruction coupling | Under the same frozen start at each of three seeds, joint proposals removed destructive local dual edits. Exact whole-program improvement and validation advantage were mixed. |
| H9.6 Hierarchical accessibility | Unresolved for increasingly useful learned chains | Bank sampling increased structural and functional reuse, including exact effects on head votes and margin loss. Most of the reuse advantage was already accessible at initialization and stronger validation or progressive useful chain formation remains open. |

## J. Reproduction and limitations

Run from the `step09-research` checkout. The measured machine was Linux x86-64 with
four logical AMD EPYC 7B13 CPUs. The experiments used Python 3.14.7 and
the standard-library packed integer kernels. Linux RSS is reported per
worker process. Core correctness was checked with the same 142-test
suite on Python 3.14.7 and 3.12.3.

```sh
python -m unittest discover -s tests -v
python3.12 -m unittest discover -s tests
python -m experiments.step09_probe --synthetic --frozen-models \
  experiments/results/step08-models/shallow-consensus-42.json \
  experiments/results/step09-models/frozen-step08-deep-consensus-42.json \
  experiments/results/step09-models/frozen-step08-wide-consensus-42.json \
  experiments/results/step08-models/body4-fixed-42.json \
  --output experiments/results/step09-credit-probe.json.gz
python -m experiments.step09_probe --conditional-models \
  experiments/results/step08-models/body4-adaptive-majority-42.json \
  experiments/results/step08-models/all4-adaptive-42.json \
  --output experiments/results/step09-opportunities.json.gz
python -m experiments.step09_learning --stage credit --workers 3 \
  --models-dir experiments/results/step09-models \
  --output experiments/results/step09-credit.json.gz
python -m experiments.step09_learning --stage coherent --workers 1 \
  --models-dir experiments/results/step09-models \
  --output experiments/results/step09-coherent.json.gz
python -m experiments.step09_learning \
  --condition body4-banks --condition body8-consensus --condition body8-banks \
  --workers 1 --models-dir experiments/results/step09-models \
  --output experiments/results/step09-access-fixed.json.gz
python -m experiments.step09_learning --condition body4-banks-coherent \
  --workers 1 --models-dir experiments/results/step09-models \
  --output experiments/results/step09-access-coherent.json.gz
python -m experiments.step09_learning --condition body4-independent-consensus \
  --condition body4-coherent-consensus --condition body4-banks --seed 43 --seed 44 \
  --workers 2 --models-dir experiments/results/step09-models \
  --output experiments/results/step09-confirmation.json.gz
python -m experiments.step09_learning --condition body4-independent-signed-normalized \
  --condition body4-coherent-signed-normalized --workers 2 \
  --models-dir experiments/results/step09-models \
  --output experiments/results/step09-coherent-graded.json.gz
python -m experiments.step09_learning --condition deep-signed-normalized \
  --condition shallow-local-normalized --seed 43 --seed 44 --workers 2 \
  --models-dir experiments/results/step09-models \
  --output experiments/results/step09-credit-confirmation.json.gz
python -m experiments.step09_probe --hierarchy-initial \
  --output experiments/results/step09-hierarchy-initial.json.gz
python -m experiments.step09_probe --hierarchy-models \
  experiments/results/step09-models/body4-consensus-42.json \
  experiments/results/step09-models/body4-banks-42.json \
  experiments/results/step09-models/body8-consensus-42.json \
  experiments/results/step09-models/body8-banks-42.json \
  experiments/results/step09-models/body4-coherent-consensus-42.json \
  experiments/results/step09-models/body4-banks-coherent-42.json \
  --output experiments/results/step09-hierarchy.json.gz
python -m experiments.step08_inference \
  --model experiments/results/step09-models/body4-coherent-consensus-42.json \
  --resolved experiments/results/step09-models/body4-coherent-consensus-42-resolved.json \
  --output experiments/results/step09-inference.json
```

The read-only inference check loaded both models from JSON. Removing the
candidate metadata reduced the executable file from 135,823 to 60,127
bytes and reproduced every internal signal and prediction on all 5,000
validation examples.

Use the established MNIST files in `data/mnist`. The default arguments
select split 42, order 4201, minibatches of 512, and circuit seed 42.
There are 35 full one-epoch Step 9 runs. A preliminary smoke run used
1,025 training and 256 validation images and is outside the reported
learning comparisons. The baseline archive is preserved at
`step08-research`. A separate four-minibatch replay against that Git
revision matched frozen traces, credit and conflict masks, evidence,
executable bits, and pressure on six archived layered and accumulating
circuits with 128 examples per batch and H=8 to exercise flips.

The compact fixtures check signed arithmetic against a separate scalar
reference on masked mixed DAGs, including repeated operands, cancellation,
fixed-point ties, and magnitude beyond a machine word. Exhaustive
small-table checks verify route-conditioned analytical and inertia fits,
the joint minimizer, fixed-route replay, and both pressure policies.
Constructed joint-edit cases cover both levels of interference. The
scope is one supervised MNIST epoch with a single batch size and inertia.
The results characterize these geometries, budget, and fixed-point
precision. Archived conditional fits use zeroed pressure, and trained
checkpoint samples include actual pressure. Functional hierarchy uses a
single training batch and four forced interventions per hidden stage.
The study used one-port optimization and an eight-stage accessibility
scale check. It omitted alternating global parameter families,
multi-selector enumeration and training, and new wider training. The
width-512 archive was used in the frozen backward probe. The official
test remains reserved.

[Experiment archive index](../../experiments/results/README.md) ·
Executable models (archive path `experiments/results/step09-models/README.md`) ·
[Quest 2 synthesis](../quests/QUEST2.md)
