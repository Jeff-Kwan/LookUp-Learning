# Step 10.7 — Methodological consolidation, parallel optimization, and deep credit

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

The selected learner uses **FP32 bounded graded credit, ordinary
pressure, and greedy mixer fitting** with exact Boolean execution.
FP32 matched FP64 sampling decisions and sustained comparable
learning at lower CPU. Ranked prefix reduced sequential proposal
dependencies but took more CPU than greedy. Both backward rules
failed with four random sequential banks. Exact identity
initialization recovered learning, and zero-correction XOR reached
80.36%–83.96% across three seeds. Its high accuracy largely
survived restoring the later blocks, identifying a persistent
pathway over the tested horizon.

The frozen implementation and records from Step 10.6 remain at
`step106-research` (`ecafa7a`). The script uses the existing stratified
MNIST 55,000/5,000 partition, pixel threshold 128, split seed 42,
training orders 4201–4205, and nominal 512-row batches with the
216-row tail. Each substantive run trains five epochs. Mixer entries
and the 1,280 sparse LUT-3 head votes are editable, while midpoint
threshold activations stay fixed. The 784→32 first bank and the
classification head use shared seeded initialization. Width stays 32.
All experiments hold the CE finite-difference scale at 1/32 and
inertia at 32. The official test partition remains reserved.

## A. Numerical representation

The float32 implementation keeps direct CE cases, signed backward numerators, local fitted credit, weighted mixer and head entry evidence, and retained pressure in binary32. The direct finite difference uses stable `expm1` and `log1p` formulas with shared class cases. The correct-class complement sums the rival exponentials directly. Exact discrete forward counts, sign sensitivities, and path masses remain integer-valued. A float32 weighted histogram uses float32 scatter accumulation. The documented diagnostic error calculations and the 52-digit Decimal verification use higher precision. Executable decisions still use the ordinary threshold and comparison rules.

Five frozen states covered initialization, the first-epoch top-one checkpoint converted to ordinary pressure, mature single-bank and two-bank greedy learners, and a four-bank initialization. Full and bounded were both measured on the deep cases. All forward traces, fitted-credit signs, threshold eligibility and selected edits agreed between floating representations on the 512 matched rows per case. The maximal absolute fitted-credit difference was 2.24 × 10⁻⁷. The independently forced Decimal sample gave absolute errors at most 2.01 × 10⁻⁷ for float32 and 2.50 × 10⁻¹⁶ for float64. Mixer entry errors stayed below 2.87 × 10⁻⁶, and head entry errors below 2.08 × 10⁻⁵. The mature single bank had 489 eligible and eight accepted mixer entries in both formats. At the mature two-bank state, six lower ranking positions differed among 4,496 bounded candidates. The first-ranked candidates and 53 accepted mixer entries agreed. Full gave the same six-position ranking effect with 4,500 candidates and 52 accepted. The checkpoint roundtrip fixture resumed exactly with binary32 pressure.

| Diagnostic complete update | FP32 CPU | FP64 CPU |
| --- | ---: | ---: |
| Initial single bank, bounded | 19.13 ms | 21.65 ms |
| Mature single bank, bounded | 21.06 ms | 22.91 ms |
| Initial four banks, bounded | 25.00 ms | 32.70 ms |
| Mature two banks, bounded | 33.27 ms | 40.22 ms |
| Mature two banks, full | 34.60 ms | 39.54 ms |

These are five-repeat medians after warmup. At the mature single-bank state, the array backing stores for the frozen trace and returned audited update occupied 6.24 MB in binary32 and 10.28 MB in binary64. Resident parameter-plus-pressure arrays occupied 327,200 and 568,864 bytes, respectively. Those counts cover visible NumPy buffers, with transient scratch allocations and process memory measured elsewhere. Frozen precision archive (archive path `experiments/results/step107-precision-probe.json.gz`)

| Greedy bounded, seed 42 | FP32 validation | FP64 validation | FP32 validation CE | FP64 validation CE | FP32 training CPU | FP64 training CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One bank, five epochs | 84.88% | 85.00% | 0.88875 | 0.89119 | 12.56 s | 14.31 s |
| Two banks, five epochs | 74.56% | 75.20% | 1.03280 | 1.02946 | 14.70 s | 16.13 s |

The one-bank endpoints agreed through epoch two at the displayed precision. Their later small divergence is consistent with executable threshold and tie decisions responding to tiny arithmetic differences. The two-bank endpoint gap was 0.64 percentage points, with both precisions retaining useful learning throughout the run. Five-epoch mixer turnover was comparable, 7,516 versus 7,490 committed entries for one bank and 11,317 versus 11,449 for two. At one bank, worker wall was 29.83 versus 33.60 s and process high-water memory was 165,516 versus 175,160 KiB. At two banks, wall was 35.88 versus 27.76 s and peak memory was 165,984 versus 179,872 KiB. Wall includes experiment-worker scheduling and evaluation, with one worker finishing earlier and handling a subsequent condition. Paired computation and summed training CPU favor binary32. The saved checkpoints and precision comparison retain binary64 as the accuracy reference. Precision trajectories (archive path `experiments/results/step107-precision.json.gz`)

With seeds 42–44 the single-bank FP32 mean was 84.66%, versus
84.70% in FP64. FP32 used less training CPU on every matched seed
(12.56–12.88 s versus 14.31–16.47 s). Five-epoch FP64 single-bank
executables and complete optimizer pressures were checked against
the archived Step 10.6 references. Exact numerical continuity
applies to FP64 here. The FP32 change was intentionally tested as a
separate trajectory. FP32 is the active default at the investigated
depths, and FP64 remains the numerical reference.
Precision confirmations (archive path `experiments/results/step107-precision-confirmation.json.gz`)

## B. Parallel executable adaptation

The ranked-prefix solver gathers every independently eligible bit
and orders it by decreasing pre-edit opposition less the remaining
pressure cost. The smallest flat bit index resolves ranking ties, as
in the reference greedy selector. Since the frozen inputs stay fixed,
the selected unary-entry displacements add exactly in integer counts.
For each prefix, the solver measures the signed change in the actual
receiver output, then subtracts the cumulative pressure costs. This
difference is the reduction in (J) relative to the empty proposal.
The empty proposal starts at zero, a comparison replaces it only with
strictly larger gain, and equality retains the earlier, shorter prefix.

A fixed chunk scratch budget bounds the example-by-prefix work for
one receiver at a time, without limiting the longest evaluated prefix.
Counts carry across chunks and all prefixes are scored. Chunks do not
depend on previous selection decisions. This leaves one terminal
selection round per receiver, while greedy has successive dependent
marginal recomputations. Both use original frozen evidence for
pressure. Accepted bits reset and otherwise eligible deferred
edits retain the usual ceiling.

The fixtures exposed different proposal neighborhoods. Four
sufficient threshold-crossing edits with the same affected rows
select one. Three entries with row sets (A,A,B) can favor the
third prefix even when the second loses value. Greedy can omit the
redundant second entry while taking the third. A more expensive
third entry makes the best prefix stop at the first edit while
greedy still adds it. In a threshold-two fixture, neither selector
can propose the useful pair of increment edits when each alone
does nothing and both start below the eligibility test. The
receiver can express the rewrite, and the current neighborhood
prevents either optimizer from discovering it.

| Shared FP32 frozen workload | Eligible edits | Greedy / prefix accepted | Greedy / prefix evaluations | Decision rounds | Proposal CPU, ms | Traced peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial 784 inputs | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.012 / 0.013 | 0.111 / 0.111 |
| Early 784 inputs | 21 | 13 / 14 | 32 / 32 | 3 / 1 | 1.333 / 1.969 | 0.144 / 0.146 |
| Mature 784 inputs | 489 | 9 / 8 | 1,131 / 496 | 3 / 1 | 1.785 / 5.677 | 0.555 / 0.949 |
| Synthetic 1,568 inputs | 6,851 | 54 / 48 | 25,673 / 6,875 | 8 / 1 | 16.152 / 65.945 | 2.822 / 1.741 |
| Synthetic 3,136 inputs | 19,562 | 58 / 45 | 82,210 / 19,586 | 10 / 1 | 33.228 / 183.167 | 7.387 / 1.880 |

The synthetic workloads append constant unary contributions and
adjust the threshold table to preserve the frozen mature outputs.
The new constant entries start with near-threshold pressure.
These frozen matrix workloads preserve the mature input trace
and extend its candidate contention synthetically. All selected count displacements matched a fresh forward
execution. Timings are median CPU over five single-thread repetitions;
traced allocations exclude untracked native workspace. The same
selection pattern was observed in FP64.

On the actual mature workload prefix differed from greedy by one
edit, with penalized gain 1.507 versus 1.362. With the downstream head
held fixed, it reduced ordinary CE by 0.00526 per example versus
0.00481 for greedy. In the synthetic 3,136-input case selections
differed by 55 edits, and greedy had the better measured CE
reduction, 0.05351 versus 0.04746. Less decision dependency and
fewer scored candidates are distinct from lower CPU: prefix scores
the receiver at every cumulative count while the greedy kernel
shares local marginal computations. The chunking reduced memory at
the largest tested candidate counts.

Matched frozen optimizer archive (archive path `experiments/results/step107-prefix-probe.json`)

In the seed-42 five-epoch learner, greedy and prefix reached 84.88%
and 84.86%. Their validation CE was 0.88875 and 0.89589. Greedy
used 12.56 s of training CPU and prefix used 13.91 s. The local
proposal work accounted for 1.29 and 3.10 s. The respective
proposal counts were 818,709 local marginal evaluations and
271,479 prefix evaluations. Greedy made 7,516 mixer commits, and
prefix made 7,773. Across updates of this run, the median was 15
mixer commits for either policy, with interquartile ranges
10.75–18 and 10–20 and maxima 30 and 40.

On seeds 43 and 44, prefix finished at 84.14% and 83.54%, and
greedy finished at 84.80% and 84.30%. Both sustained useful
learning. Under the current NumPy kernels, fewer sequential
dependencies did not produce a faster training step, and the
greedy endpoint was higher on all three seeds. Greedy is the
active choice. Prefix remains a reference with bounded scratch
at large candidate counts and an independently useful search
neighborhood. The comparison did not require a prefix-length
cutoff, a change to the pressure rule, or another edit-budget
parameter.
Matched allocation runs (archive path `experiments/results/step107-prefix.json.gz`),
allocation confirmations (archive path `experiments/results/step107-prefix-confirmation.json.gz`)

![Precision and allocation trajectories](figures/step107-precision-allocation.png)

## C. Deep backward credit

At a trainable signal the full rule fits the signed numerator
divided by downstream path mass. The bounded rule instead
averages fitted values across immediate sensitive consumers.
Zero downstream fitted evidence still contributes to the bounded
denominator through a sensitive edge. Both studies used FP32
numerators and fitted weights, exact integer masses, ordinary
pressure and the same greedy local selector. The elementary
single-bank CE learner cannot identify a difference between the
two rules because its head votes each contribute unit mass.

| Random sequential case, seed 42 | Credit rule | E1 | E2 | E3 | E4 | E5 | E5 validation CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two banks | Bounded | 47.30% | 69.00% | 68.86% | 71.16% | 74.56% | 1.0328 |
| Two banks | Full | 47.12% | 70.70% | 74.04% | 72.54% | 74.36% | 1.0248 |
| Four banks | Bounded | 20.92% | 9.96% | 11.24% | 9.74% | 9.88% | 3.8582 |
| Four banks | Full | 17.24% | 21.54% | 9.92% | 11.24% | 11.24% | 3.6212 |

At two banks, bounded also led on seeds 43 and 44, with 73.40%
and 71.06% accuracy versus 72.32% and 67.04% for full. The seed-42
full endpoint yielded slightly better CE. At that endpoint,
restoring just the second bank to initialization, holding the
trained head and first bank fixed, reduced validation accuracy
from 74.56% to 37.38% for bounded and from 74.36% to 44.88% for
full. Over 30% of validation votes changed in either intervention.
The second bank carried useful learned behavior under either rule.
Depth runs (archive path `experiments/results/step107-depth.json.gz`),
depth confirmations (archive path `experiments/results/step107-depth-confirmation.json.gz`)

At four random banks both rules started with nonzero upstream
fitting wishes, attenuation, and signed cancellation. On the
same frozen 512 rows, mean absolute bounded credit at the first
bank was 0.0107 versus 0.0313 at the head-adjacent bank. Full
raised the early magnitude to 0.0128 while propagating the same
local sensitivity signs. Of 1,739 sampled first-bank isolated
signal changes with nonzero exact objective effect, bounded
wishes agreed with 1,254 and opposed 461. Full agreed with 1,269
and opposed 446. The fitted quantities are local approximations.
More upstream magnitude or more path mass did not establish a
sustained advantage for the four-bank sequential learner.

The endpoint was a sensitivity failure as well as an optimization
failure. In bounded training, the first bank still had 432
distinct rows on the fixed 512-row probe, followed by 34, four,
and one. In full training the counts were 198, 56, one, and one.
All 32 head-adjacent receivers were constant on that probe in
both arms. Final-bank boundary visitation was about 0.0183%
in bounded and zero in full. At the endpoint 16,353 of 16,384
third-bank positions in bounded, and all 16,384 in full, had no
sensitive downstream consumer. No sampled isolated first-bank
intervention could change whole-model CE in the late bounded
state. Mixer turnover all but stopped even where the head
continued changing. Restoring all later banks with the trained
head held fixed lowered CE substantially but left accuracy near
chance. The late state could no longer translate changes in
useful early features into useful downstream variation.
Frozen composition and restoration probe (archive path `experiments/results/step107-composition-probe.json.gz`)

## D. Initialization and composition

In an equal-width identity bank, receiver i starts at count
\(\tau-1+x_i\). Exactly one unary entry pair implements the
identity on its own input and the other pairs implement constants.
Choosing \(\tau-1\) constants equal to one makes the executed
output exactly \(x_i\). It also makes the initial source
sensitivity matrix exactly the identity. The implementation
assigns constants reproducibly and leaves every unary bit trainable.

The residual alternative uses an explicit XOR \(h\oplus F(h)\).
In the zero-correction start, each branch count is \(\tau-1\),
so the branch contributes zero and the effective output is
exactly \(h\). The branch has zero source sensitivity at
initialization. Its own output still has a nonzero local
sensitivity into XOR, and an appropriate change to a unary
entry crosses the branch threshold. It can therefore receive
parameter evidence while the shortcut preserves the initial
representation. The backward traversal differentiates the
two Boolean operands by their exact signed finite
interventions and accumulates both paths at their shared
sources. The tests check reconvergence against the packed graph.

At the matched initialization, the four bounded identity or
zero-correction banks passed mean absolute fitting magnitude
0.0325 along the computation, with no first-bank positions
starved of downstream sensitivity. Each gave 2,044 agreements
and four opposite signs among 2,048 sampled exact first-bank
interventions. The randomly initialized XOR removed first-bank
zero-consumer rows via the shortcut, but its mean absolute
first-bank fitting magnitude was 0.0128 and 552 local signs
opposed the isolated objective effect. The two identity starts
change the initial dependency geometry as well as preserving
the representation.

| Four-bank FP32 case, seed 42 | Credit | E1 | E2 | E3 | E4 | E5 | E5 validation CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random sequential | Bounded | 20.92% | 9.96% | 11.24% | 9.74% | 9.88% | 3.8582 |
| Sequential identity | Bounded | 65.88% | 75.22% | 74.68% | 78.26% | 78.24% | 0.9512 |
| Sequential identity | Full | 66.68% | 76.42% | 76.70% | 77.82% | 79.02% | 0.9327 |
| Random XOR | Bounded | 28.58% | 33.42% | 39.28% | 50.14% | 68.80% | 1.1700 |
| Zero-correction XOR | Bounded | 67.18% | 77.80% | 81.40% | 83.40% | 83.96% | 0.8969 |

The four-bank sequential identity learned with either backward
rule. Its small single-seed full advantage is a qualified result
alongside the two-bank seed confirmations. With bounded credit,
the zero-correction XOR arm outperformed sequential identity on
all three seeds by 5.72, 8.34 and 6.78 points. Random XOR supplied
a trainable shortcut configuration on seed 42, though it
started and finished well below the zero-correction alternative.
Initialization panel (archive path `experiments/results/step107-initialization.json.gz`),
identity credit control (archive path `experiments/results/step107-identity-credit.json.gz`),
initialization confirmations (archive path `experiments/results/step107-initialization-confirmation.json.gz`)

### Which later computations mattered?

The restorations use the full validation partition. They return
one bank, or the entire later stack, to its initialized
executable, preserving the first bank, trained head, and other
unrestored parameters.

| Frozen learner, seed 42 | Trained accuracy | Restore bank 2 | Restore bank 3 | Restore bank 4 | Restore entire later stack | CE after restoring later stack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential identity, bounded | 78.24% | 74.54% | 77.88% | 78.20% | 62.94% | 1.5401 |
| Sequential identity, full | 79.02% | 68.44% | 66.48% | 78.92% | 66.90% | 1.4731 |
| Random XOR, bounded | 68.80% | 47.88% | 49.98% | 50.36% | 21.00% | 2.1961 |
| Zero-correction XOR, bounded | 83.96% | 83.74% | 83.76% | 83.72% | 84.02% | 0.9623 |

Sequential identity with bounded learned 91 later mixer entry
changes and added 89 initially absent input dependencies.
Restoring the later stack changed 20.93% of head votes. The full
case showed particularly large effects from restoring either
the second or third learned bank. Random XOR added 200 later
dependencies. Restoring its entire later stack changed 37.38%
of votes and brought validation accuracy down to 21.00%.
These are useful additional computations in the context of
each trained model.

Zero-correction XOR had the best four-bank validation accuracy
and developed 14 later mixer changes. Its effective banks
remained 97.80%–98.97% equal to their corresponding input bit
positions on the frozen sample. Restoring the full later stack
changed only 3.02% of validation head votes and preserved
accuracy within three correct classifications out of 5,000,
while raising CE from 0.8969 to 0.9623. The result shows useful
changes to scored confidence and a strong persistent pathway.
It gives limited evidence for a hierarchy of additional
class-separating computations. Restoration records (archive path `experiments/results/step107-composition-probe.json.gz`)

![Depth and initialization trajectories](figures/step107-depth-composition.png)

## E. Learning results

All endpoints use the full training and validation partitions.
The table reports ordinary CE. Scaled CE is 32 times this quantity.
Class margins, training and validation accuracy, max-rival hinge,
tie rates, and the fixed training-probe curves are in the
trajectory archive. Minibatch records report mixer/head turnover,
sampled functional perturbation, and local/global proposal changes.

### Seed 42 endpoints

| Architecture | Precision | Credit | Allocation | Initialization | Epochs | Train CE | Val. CE | Val. accuracy | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one banks, sequential | FP32 | bounded | greedy | random | 5 | 0.8853 | 0.8887 | 84.88% | 12.56 |
| one banks, sequential | FP64 | bounded | greedy | random | 5 | 0.8874 | 0.8912 | 85.00% | 14.31 |
| two banks, sequential | FP32 | bounded | greedy | random | 5 | 1.0306 | 1.0328 | 74.56% | 14.70 |
| two banks, sequential | FP64 | bounded | greedy | random | 5 | 1.0231 | 1.0295 | 75.20% | 16.13 |
| one banks, sequential | FP32 | bounded | ranked-prefix | random | 5 | 0.8889 | 0.8959 | 84.86% | 13.91 |
| two banks, sequential | FP32 | full | greedy | random | 5 | 1.0059 | 1.0248 | 74.36% | 15.26 |
| four banks, sequential | FP32 | bounded | greedy | random | 5 | 3.8590 | 3.8582 | 9.88% | 14.57 |
| four banks, sequential | FP32 | full | greedy | random | 5 | 3.6207 | 3.6212 | 11.24% | 14.59 |
| four banks, sequential | FP32 | bounded | greedy | identity | 5 | 0.9548 | 0.9512 | 78.24% | 15.85 |
| four banks, residual | FP32 | bounded | greedy | random | 5 | 1.1672 | 1.1700 | 68.80% | 15.02 |
| four banks, residual | FP32 | bounded | greedy | zero-correction | 5 | 0.8924 | 0.8969 | 83.96% | 15.55 |
| four banks, sequential | FP32 | full | greedy | identity | 5 | 0.9333 | 0.9327 | 79.02% | 16.51 |

### Matched circuit-seed confirmations

| Condition | Seed 42 | Seed 43 | Seed 44 | Mean | Range, pp |
| --- | --- | --- | --- | --- | --- |
| f32-one-bounded-greedy | 84.88% | 84.80% | 84.30% | 84.66% | 0.58 |
| f64-one-bounded-greedy | 85.00% | 84.66% | 84.44% | 84.70% | 0.56 |
| f32-one-bounded-ranked-prefix | 84.86% | 84.14% | 83.54% | 84.18% | 1.32 |
| f32-two-bounded-greedy | 74.56% | 73.40% | 71.06% | 73.01% | 3.50 |
| f32-two-full-greedy | 74.36% | 72.32% | 67.04% | 71.24% | 7.32 |
| f32-four-bounded-greedy | 9.88% | 11.24% | 11.24% | 10.79% | 1.36 |
| f32-four-bounded-greedy-sequential-identity | 78.24% | 75.42% | 73.58% | 75.75% | 4.66 |
| f32-four-bounded-greedy-residual-zero-correction | 83.96% | 83.76% | 80.36% | 82.69% | 3.60 |

Every 32-wide learner has 10,240 editable head entries. The one-,
two-, and four-bank models have 60,416, 62,464, and 66,560
editable table bits, respectively. A four-bank model stores
94,848 table bits including frozen thresholds. Explicit XOR
has no adjustable table parameters, so the four-bank
initialization and shortcut controls match their parameter budget.
Machine-readable trajectories (archive path `experiments/results/step107-curves.json.gz`)

## F. Theoretical synthesis

Exact executable state and the arithmetic used to choose edits
are separate. Returning the same integer forward trace with
small signed-credit differences is sufficient for a
scientifically meaningful precision comparison. It does not
guarantee identical pressure crossings indefinitely. Here the
long-run performance was comparable, while true FP32
accumulation reduced CPU and buffer size on the tested problem.

Historical pressure shrinks the remaining cost of a useful
executable change. Greedy and ranked-prefix pursue that
same local objective under different neighborhoods. Greedy
can bypass alternatives after their benefit disappears.
Prefix can evaluate a complete useful replacement even if
an intermediate prefix has lower gain. It cannot include
the last entry without taking the intervening entries.
The threshold-two fixture explains a more basic limitation.
Some useful functions need coordinated edits that have
no individual opposing evidence. Both optimizers omit them
under the same eligibility rule. Increased expressive capacity
does not imply an increased probability of synthesizing
the corresponding executable with the current search.

Bounded propagation limits accumulated numerical scale and gives
each sensitive immediate consumer equal weight. Full normalization
gives multiple downstream paths proportionate mass. At four
random banks, neither weighting prevented the head-adjacent
thresholds from becoming constant. Once all relevant local
sensitivities vanish, higher precision and path reweighting
cannot carry a wish across those edges. At two banks, and
through identity-initialized four-bank models, nonzero
sensitivity persists long enough for both rules to support
learning. The frozen interventions distinguish useful inherited
pathways from useful later computation.

An exact identity makes the initially eligible computation
well conditioned by preserving input variation and the direct
mapping through which credit travels. Zero-correction XOR keeps
a separate persistent route and allows its branch to receive
credit even before it modifies anything. Their representational
and optimization effects are related. The higher accuracy of
the residual identity start mostly reflected preserved pathways.
In contrast, later banks in the sequential identity and random
residual cases were functionally consequential, but their whole
classifiers remained weaker. The main unresolved question is
whether the later banks can reliably learn additional useful
computation while protecting the conditions for sustained
upstream credit.

## G. Hypothesis assessment

| Hypothesis | Assessment | Evidence |
| --- | --- | --- |
| H10.7.1 Numerical sufficiency | Supported at the tested scopes | FP32 preserved frozen eligibility and accepted edits, retained comparable trajectories across three single-bank seeds, and reduced CPU in all those runs. The single matched two-bank comparison also sustained learning. |
| H10.7.2 Parallel executable adaptation | Supported for sustained learning and dependency reduction | Ranked prefix learned on all three seeds and reduced sequential decision rounds. It increased measured CPU in the current kernels and did not replace greedy. |
| H10.7.3 Scalable backward credit | Supported with a preserved learning pathway | Bounded works at two random banks and at four initialized banks. Full and bounded both failed with four random sequential banks. The results leave randomly initialized depth scalability unresolved. |
| H10.7.4 Identity initialization | Supported | Exact sequential identity retained credit at initialization and lifted the four-bank endpoint across all tested seeds. Later-bank restorations show useful nonidentity computation. |
| H10.7.5 Persistent computational pathways | Supported for trainability | XOR with zero correction outperformed sequential identity across the paired seeds. Later restoration shows that accuracy largely depended on the persistent path in this configuration. |

## H. Methodological decisions

| Component | Selected methodology | Evidence supporting decision | Retained alternatives | Remaining limitation |
| --- | --- | --- | --- | --- |
| Numerical precision | FP32 evidence, proposals, and pressure | Paired learning, frozen numerical errors, lower CPU and visible buffers | FP64 numerical and historical Q16 references | FP64 coverage beyond the modest two-bank comparison |
| Backward propagation | Bounded graded credit | Competitive at two banks across all seeds and supports the strongest productive four-bank case | Full signed normalization | Neither weighting rescues random four-bank sequential learning |
| Mixer optimization | Greedy marginal allocation | Lower CPU and higher sustained accuracy across three prefix pairs | Ranked prefix for its distinct neighborhood and bounded high-load scratch | Original eligibility can hide coordinated improvements |
| Pressure semantics | Ordinary retained pressure and the existing deferred ceiling | Sufficient with coherent edits and preserves the supported Step 10.6 control | Archived pressure studies | Evidence can become locally obsolete |
| Activation | Fixed midpoint threshold | Supports learned dependencies throughout the targeted controls | Programmable count activation and conditional fitting | Activation learning was held fixed in Step 10.7 |
| Initialization | Random first bank. Zero-correction initialization for further residual banks | Best tested deep starting behavior on all three seeds | Exact identity subsequent banks in sequential controls | Exact starts alter both initial connectivity and sensitivity |
| Computational composition | Single dense bank as elementary baseline. Explicit XOR residual blocks for the tested deeper option | Accurate deep path preservation and stable four-bank endpoints | Plain sequential composition | Zero-correction accuracy survives restoring later blocks |
| Execution backend | NumPy dense kernels with exact integer executable counts and sparse LUT-3 head | Verified integer forward and reproducible numerical continuations | Packed historical executor and sparse primitives | Array working memory and CPU still grow with architecture |

The selected stack is callable as `lrp.standard107.build_learner`.
Its default is the elementary one-bank learner. Asking for further
banks uses explicit zero-correction XOR blocks, preserving the
initial first-bank representation. FP64, full-path normalization,
prefix allocation, sequential identity, and the earlier pressure
policies remain reproducible research choices outside this entry
point.
The selected implementation is `lrp/standard107.py`.

## I. Reproduction and limitations

The packed and array references are saved at `step106-research`
and `step106-array-reference`. Runs used CPython 3.14.7,
NumPy 2.5.3, OpenBLAS 0.3.34.106.0, and four available logical
CPUs on Linux x86-64. BLAS thread limits were one. Independent
experiments used one to three process workers. Worker scheduling
contributes to end-to-end wall time. The archives retain the
measured numerical backends, thread settings, data-order digests,
CPU by training stage, worker high-water memory, and complete
epoch checkpoints.

Run from the `step107-research` checkout with the established MNIST archives
in `data/mnist`. Figure regeneration uses Matplotlib.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
repro=artifacts/step107-reproduction
mkdir -p "$repro"

run107() {
  local name="$1" workers="$2"
  shift 2
  python -m experiments.step107_learning "$`" --epochs 5 --workers "$workers" --resume \
    --checkpoints-dir "$repro/checkpoints/epoch5" --models-dir "$repro/models/epoch5" \
    --output "$repro/step107-$name.json.gz"
}

run107 precision 3 --stage precision
run107 prefix 2 --stage prefix
run107 depth 3 --stage depth
run107 initialization 3 --stage initialization
run107 identity-credit 1 --condition f32-four-full-greedy-sequential-identity
run107 precision-confirmation 2 --seed 43 --seed 44 \
  --condition f32-one-bounded-greedy --condition f64-one-bounded-greedy
run107 prefix-confirmation 2 --seed 43 --seed 44 --condition f32-one-bounded-ranked-prefix
run107 depth-confirmation 2 --seed 43 --seed 44 \
  --condition f32-two-bounded-greedy --condition f32-two-full-greedy
run107 initialization-confirmation 3 --seed 43 --seed 44 \
  --condition f32-four-bounded-greedy \
  --condition f32-four-bounded-greedy-sequential-identity \
  --condition f32-four-bounded-greedy-residual-zero-correction

python -m experiments.step107_precision_probe --output "$repro/precision-probe.json.gz"
python -m experiments.step107_prefix_probe --output "$repro/prefix-probe.json"
cases=(
  f32-two-bounded-greedy f32-two-full-greedy f32-four-bounded-greedy f32-four-full-greedy
  f32-four-bounded-greedy-sequential-identity f32-four-full-greedy-sequential-identity
  f32-four-bounded-greedy-residual-random f32-four-bounded-greedy-residual-zero-correction
)
probe_args=()
for name in "${cases[@]}"; do
  probe_args+=(--initial "$name" --checkpoint "$repro/checkpoints/epoch5/$name-42.json.gz")
done
python -m experiments.step107_composition_probe "${probe_args[@]}" \
  --output "$repro/composition-probe.json.gz"

MPLCONFIGDIR=/tmp/lrp-step107-mpl python -m experiments.step107_curves
python -m unittest discover -s tests
python3.12 -m unittest discover -s tests
```

The figures command uses the published outputs by default.
Repeated greedy and bounded cases reuse exact saved checkpoints.
Resume validates the configuration and completed data orders
and repeats any incomplete epoch from its last saved pressure.
The FP32 checkpoint stores round-trippable values and restores
binary32 accumulator arrays. Diagnostic reads leave the
executable and pressure unchanged.

All 246 unit tests passed with NumPy on CPython 3.14. On
CPython 3.12 without NumPy, the suite ran 218 entries with
14 array-related skips and all packed tests passed. All 28
saved executables, pressure-bearing optimizer checkpoints, and
five-epoch normalized trajectories were checked. The three
FP64 one-bank endpoints reproduced the saved Step 10.6
executables and pressures exactly.

The composition assay tested the first frozen 512 training rows
with four forced signals per stage. Restorations used all
5,000 validation examples. They give matched finite observations
with a trained head held fixed. They do not estimate how another
circuit would have learned after retraining. Five epochs show
sustained trajectories over this budget. Eight-bank scaling was
outside the study. Random XOR and the full-credit sequential
identity control were tested on seed 42. The cross-seed panels
focused on precision, allocation, two-bank credit, and the
strongest starting pathways.

[Archive index](../../experiments/results/README.md),
normalized curves (archive path `experiments/results/step107-curves.json.gz`),
executable models (archive path `experiments/results/step107-models/README.md`),
pressure-bearing checkpoints (archive path `experiments/results/step107-checkpoints/README.md`)
