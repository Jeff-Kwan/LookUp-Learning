# Step 11 — Computational Rewrite Synthesis and Functional Optimization Geometry

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

The useful experimental extension was a threshold refit paired with the existing greedy mixer. It reduced five-epoch validation cross-entropy on all three shallow circuit seeds and improved one identity-initialized two-bank classifier. Pure count-directed rewrites established that useful multi-entry changes can sit outside greedy eligibility, especially near the head of a collapsed circuit. In sustained training, broadening the search under the same bit cost had little effect. Removing that cost accelerated early learning and degraded the later trajectories. The fixed-threshold greedy learner remains the default.

## A. Code consolidation and shared interface

The complete Step 10.7 implementation is archived at `step107-research` (`6a2c91a`). The active sources removed Q16 and FP64 learners, packed consensus and majority credit variants, full signed path normalization, hinge training, independent mixer updates, top-one and ranked-prefix allocation, residual pressure, invalidation and decay, and the historical handcrafted mixing and routing runners. Packed execution and model loading still support stored discrete program primitives. Earlier reports, result files, and tags remain available. [Historical checkout guide](README.md#historical-checkout)

The active learner retains Boolean executables, exact integer counts, ten populations of 128 LUT-3 votes, cross-entropy finite interventions with `beta = 1/32`, bounded FP32 propagation, and ordinary pressure at `H = 32`. The head groups examples by frozen LUT address and scores the exact local single-address replacement. The mixer traces unary contributions, counts, and receiving tables. These operations feed a common batch transaction. Every bank and head prepares its result using the same frozen global forward pass and backward evidence, then the trainer installs the complete set of executable and pressure transitions together. Repeated sources share one finite intervention through all their positions in a vote.

For the frozen receiver inputs, behavioral gain is

\[
G(F')=\sum_x q(x)[F'(u(x))-F(u(x))].
\]

This is exactly the reduction in weighted disagreement with the sign of \(q\). Benefit and harm are the positive and negative terms separately. The scored alternatives include a truth-table entry, a group of mixer edits, or an integer threshold. Specialized search generates the alternatives, exact Boolean evaluation measures gain, the selected criterion decides acceptance, and pressure changes are prepared from the old evidence. The `step11-research` sources for these operations are `lrp/learner.py`, `lrp/behavior.py`, and `lrp/inertia.py`.

Archived and active code agreed on all three resumed updates (512, 512 and 216 examples) for a fitted shallow model and a fitted four-bank XOR residual model. The checks covered packed traces, propagated fitting values and masses, entry evidence, eligibility, accepted edits, per-family pressure, and final executable. Across the three independent five-epoch shallow circuits, the final executable and pressure matched exactly and the validation correct counts matched at every epoch. Archived CPU for seeds 42–44 was 12.56, 12.88 and 12.85 s versus 12.55, 12.30 and 12.64 s in the active runs. A nine-repeat frozen-update benchmark gave median shallow CPU of 16.73 ms archived and 16.36 ms active, and residual CPU of 20.09 ms archived and 18.50 ms active. Equivalence measurements (archive path `experiments/results/step11-equivalence.json`)

## B. Exact synthesis accessibility

The frozen receiver study used the first 512 examples in training order seed 4201 for synthesis and the next 512 examples for independent replay. All six configurations used seed 42. They covered the fresh one-bank learner, the one-bank learner after epochs 1 and 5, a learned two-bank learner, a collapsed four-bank sequential learner, and the four-stage XOR zero-correction residual learner. The banks sampled were 1 for the one-bank states, 1 and 2 for the two-bank state, 1, 3 and 4 for the collapsed state, and 2 and 4 for the residual state. Within each bank, the study chose the highest and lowest fraction of examples at either adjacent switch count, preferring higher absolute evidence and then lower receiver index on ties. It also included the receiver with the most independently eligible entries when distinct and nonempty. The three groups per receiver comprised eight seeded random connections, the eight with the largest entry pressure, and the eight with the largest adjacent count-distance gain. The group search fixed the receiving threshold, incoming examples, other connections, downstream specification and optimizer pressure.

Each selected unary connection contributes two editable entries. The oracle evaluated all \(2^{16}=65{,}536\) assignments per group, or 4,718,592 assignments across the 72 MNIST groups. Integer count displacements are exact in the bounded FP32 matrix products. Diagnostic utilities sum represented FP32 credit in float64. The independent-eligibility screen and ordinary greedy replay use the learner's FP32 opposition and pressure. For each group the unchanged executable was admissible, including when there were no eligible bit edits. With \(V=G-R_{\text{bit}}\), the same-subspace study computed \(V^*_{\text{eligible}}-V_{\text{greedy}}\) for search regret and \(V^*_{\text{all}}-V^*_{\text{eligible}}\) for eligibility regret. Their sum equals the total penalized regret. The edit-cost comparison uses free gain minus the *gain* achieved by the unrestricted penalized winner. Receiver fan-in was larger than eight in the real networks, so these are subspace optima.

| Frozen state | Groups | Any positive local gain | Gain eliminated by bit cost | Positive search regret | Positive eligibility regret | Positive functional utility |
|---|---:|---:|---:|---:|---:|---:|
| Fresh one-bank | 6 | 3 | 3 | 0 | 0 | 0 |
| One-bank epoch 1 | 9 | 6 | 5 | 0 | 0 | 4 |
| One-bank epoch 5 | 9 | 6 | 3 | 0 | 0 | 5 |
| Learned two-bank epoch 5 | 18 | 16 | 11 | 2 | 0 | 10 |
| Collapsed four-bank epoch 5 | 18 | 7 | 3 | 0 | 4 | 5 |
| Four-stage residual epoch 5 | 12 | 10 | 10 | 0 | 0 | 2 |
| **All** | **72** | **48** | **35** | **2** | **4** | **26** |

Of the 48 groups with a representable positive gain, 13 retained positive utility with additive bit cost, and nine retained positive utility under the individual eligibility screen. Both search-regret cases were in the two-bank learner, with maximum regret 0.3243 in local evidence units. The four eligibility-regret cases were in the final bank of the collapsed sequential learner, with maximum regret 54.584. In those four groups every positive-utility replacement required an ineligible entry. In 66 groups the unsatisfied budget \(G_{\max}\) was below the fresh cost of even one bit at \(H=32\). Nine groups received zero evidence. Fifteen further groups had nonzero evidence and no improving executable within the sampled fixed-threshold subspace. As diagnostics, these small neighborhoods distinguish limited local credit, representational constraints in a selected subspace, cost, eligibility, and greedy search on a common objective. The groups overlap within receivers, which limits the table to descriptive counts.

A controlled receiver crossed its threshold only after two edits, each with zero isolated gain. Its collective gain of 128 exceeded the remaining cost of 64, giving penalized utility 64. Reducing the same evidence gave gain 46.08 for the same replacement, below its unchanged cost. The redundant fixture gave each isolated edit a gain of 256 and the pair the same gain. The complete four-input truth table also contained two executable encodings that agreed on every output, even after two table entries changed. These fixtures establish that edit-level eligibility, affordability, redundancy and encoding equivalence can arise separately.

Each nonempty optimum was replayed by replacing its receiver executable and running the complete integer network again. Among the 48 groups with positive free local gain, 45 reduced whole-classifier CE on the synthesis batch and three increased it. On the independent training batch, 21 reduced CE, 26 increased it and one left it unchanged. Replaying six different receivers from the two-bank learner together reduced CE by 0.03911 per example on the synthesis batch. Their isolated reductions summed to 0.04953. The joint intervention increased CE by 0.01477 on the independent batch. The three-receiver combination in the collapsed learner gave 0.41932 against an isolated sum of 0.46217 on the synthesis batch and reduced independent CE by 0.41706. A two-receiver Boolean fixture demonstrates a stronger failure in principle. Each change alone adds a favorable XOR vote, while the joint change removes that favorable vote and activates a rival AND vote. The joint CE is then worse than the original CE. A separate constructed receiver flips the same two entries in two batches. In the first it adds a favorable vote on all 512 examples, while in the second it adds a rival vote on 256 examples. Both the frozen specification and downstream recombination limit what exact local synthesis can guarantee.

## C. Functional optimization geometry

The archive includes the Pareto frontier in local behavioral gain and output Hamming distance and the joint frontier over gain, output distance, parameter distance and remaining bit cost. Every record gives benefit and harm separately, credit-weighted movement, and gain per changed output and per weighted movement where defined. The functional criterion evaluated here was \(G-(32/512)D_{\text{out}}\), with a fixed coefficient of 0.0625 per changed training example. The free-gain optimum uses smaller output distance first on ties. Positive functional utility occurred in 26 groups. This evidence concerns a single declared coefficient in a read-only diagnostic.

Eight groups contained a positive-gain multi-edit alternative with smaller local output distance than an available eligible single edit, even though the additive bit cost rejected the alternative. In the two-bank pressure-ranked group at receiver 1 in bank 1, the eligible single edit gained 1.023 and changed 15 of the 512 receiver outputs. A cost-rejected six-entry alternative gained 1.373 and changed 13 outputs. On the independent training batch it changed 0.224% of class votes against 0.403% for the single edit. Both changes increased independent CE. In the exchange fixture, the single edit changed 195 outputs and the paired exchange changed 55. An early one-bank case reversed the ordering on independent downstream vote movement. A small functional distance observed on one minibatch can depend on its examples.

Across 89 distinct nonempty alternatives, the local synthesis-batch output distance had Pearson correlations of 0.902 and 0.906 with downstream vote movement on the synthesis and independent training batches, respectively. Parameter edit count had correlations of −0.110 on both batches. Excluding the collapsed sequential case, independent vote movement still correlated 0.758 with local output distance and 0.300 with parameter distance across 77 alternatives. The corresponding independent class-score movement correlations were 0.637 and 0.266. This supports functional distance as a measure of movement under these probes. Independent CE gains remain mixed, including when functional movement is small.

The candidate-level utilities, replayed vote and score movements, joint interventions, and independently checked fixture optima are available in the exact oracle archive (archive path `experiments/results/step11-oracle.json.gz`).

## D. Structured computational rewriting

For an example that requests one, use weighted count distance \(|q|\max(0,\tau-s)\). For a request for zero, use \(|q|\max(0,s-\tau+1)\). Here \(s\) is the frozen integer count and \(\tau\) the receiver threshold. One unary entry flip contributes exactly \(+1\) or \(-1\) on the examples that address it. Those displacements sum exactly on the frozen sources. The generator ranks all entries with positive isolated improvement under this count-distance surrogate, including entries with zero isolated Boolean gain and entries that ordinary pressure would exclude. It then evaluates the cumulative prefix counts through the exact Boolean threshold. The surrogate orders candidates. Acceptance uses measured gain in actual outputs and an explicit adaptation cost.

The count variants include the ordinary greedy proposal as a fallback. The bit-cost variant prunes only prefixes whose cumulative remaining cost exceeds the full frozen disagreement budget. This preserves the optimum within the chosen prefix sequence. An ordinary entrant must have old pressure plus isolated opposition at least 32. A selected set pays the sum of 32 minus old pressure over its flipped entries. The ordinary transition resets accepted entries and clamps deferred pressure just below threshold. Free and functional variants evaluate every ranked prefix. Prefix replacement is distinct from the archived Step 10.7 allocator, which ranked individually eligible entries. A search of one surrogate ordering still misses possible alternatives and can place a useful change behind unaffordable or incompatible edits.

In the eight-input oracle groups, the pure count generator evaluated 35 affordable prefixes. It attained 63 of 72 exact bit-cost optima, including all 59 no-op optima and four of 13 positive optima. It beat matched greedy in three groups, all in the collapsed final bank. The largest remaining penalized regret was 13.845. In the separate full-bank probe, count with ordinary bit costs matched greedy across six diverse states. In the collapsed four-bank state it made 19 formerly ineligible edits, restored identifiable sensitivity to four receivers, and reduced fixed-head CE by 1.2393 on synthesis examples and 1.2335 on the separate batch. This is a strong frozen intervention on the collapsed state. The matched shallow learners give a much smaller sustained effect under the same edit cost. The implementation is in `lrp/rewrite11.py`. Frozen comparison (archive path `experiments/results/step11-rewrite-probe.json.gz`)

## E. Operating-point synthesis

For a fixed mixer, accumulate signed credit by count, then take suffix sums. For \(F_\tau=\mathbf1[s\ge\tau]\), the total signed output value of a threshold is \(\sum_{s\ge\tau}\sum_{x:s(x)=s}q(x)\). Subtracting the unchanged receiver value gives \(G\). With functional movement cost, the same suffix sums use \(q(x)-\gamma[1-2F(x)]\) with \(\gamma=32/512\), plus a threshold-independent constant. One FP32 histogram and suffix scan optimizes over \(0,\ldots,n+1\), including both constant endpoints. Threshold ties prefer a closer operating point. A tie between positive proposals prefers the smaller output movement. Threshold changes use this behavioral or functional criterion directly.

The frozen-mixer control fits only the threshold. The greedy-plus-threshold arm considers a refit with the old mixer and with greedy's proposed counts. The broader conditional arm also considers a refit on the best count-directed mixer variant. Each refit uses the proposed counts and the old signed specification. A receiver with zero downstream evidence gets no threshold intervention.

In the collapsed four-bank probe, functional threshold-only fitting shifted 33 thresholds and restored sensitivity to 30 informative insensitive receivers. Fixed-head CE fell by 1.6796 on the synthesis batch and 1.6675 on the separate batch. Free threshold fitting changed 58 thresholds, recovered 43 receivers and reduced CE by 1.7015 and 1.6704. The mature shallow state was different. On independent examples, the CE change was +0.02538 for free threshold alone, +0.00318 for functional threshold alone, and −0.00635 for the conditional count-and-threshold alternative. In the learned two-bank probe, both free threshold and free count alone raised independent CE. This places a statistical constraint on operating-point fitting even though its solution is analytical.

With ongoing learning, the threshold-only arm reached 56.36% and a validation CE of 1.6519. With a learnable mixer, the greedy-plus-threshold arm finished at a lower validation CE across all three shallow seeds. Its seed-42 model changed 31 of 32 thresholds from initialization. Restoring the initial thresholds with fitted mixers and head held fixed increased CE from 0.8760 to 1.8950 and reduced accuracy from 85.58% to 31.34%. This intervention breaks the learned mixer/threshold pairing and measures dependence on it. The single-bank sensitive fraction on the terminal 512-example probe was 3.05% under the joint arm and 3.11% under greedy. The loss gain does not entail a higher final density of boundary examples.

In the initialized two-bank identity pair, both conditions started with 100% of bank-2 receiver examples on one of the two sensitive counts. At epoch five it was 93.3% under greedy and 68.2% under greedy plus threshold. The combined arm had better overall CE while making less consequential second-bank changes. Retuning the thresholds can make a stranded receiver useful when it still gets a signal. In earlier saturated stages, rescaling alone cannot recreate missing downstream sensitivity. Operating-point probe (archive path `experiments/results/step11-rewrite-probe.json.gz`) · Full-validation restoration (archive path `experiments/results/step11-restoration.json.gz`)

## F. Historical evidence

With fixed bit costs, rescaling frozen evidence by 0.25, 1 and 4 made 16, 34 and 44 entries eligible across the 72 sampled groups. The same scales gave eight, 13 and 18 groups with positive unrestricted penalized utility. Rescaling both evidence and costs by the same positive factor preserves eligibility, winner ordering and the sign of utility. That algebra and the scale probe isolate affordability without changing the requested direction. Relative gain \(G/\sum_x|q|\) measures agreement with the available local specification. The absolute budget and the coverage of nonzero evidence are also archived.

In the collapsed four-bank sequential model, measured at banks 1, 3 and 4, the median sampled absolute evidence budgets were 0, 0.077 and 80.87. Their median respective nonzero coverage was 0%, 0.195% and 100%. The median unsatisfied budgets were 0, 0.077 and 71.97. The first and second banks of the learned two-bank model had more comparable absolute budgets of 35.85 and 36.19, and the two sampled residual stages had budgets of 43.33 and 43.98. The near-zero early credit was specific to the collapsed sequential case in this panel. For distinct free optima, correlation between relative local gain and exact independent CE gain was 0.740 overall and −0.026 after excluding the collapsed case. The corresponding raw-gain values were 0.987 and −0.227. Comparable relative agreement does not show that credit remains effective in global replay.

These scale effects were also visible across whole banks. Multiplying evidence and costs together by each power of two preserved the greedy edits across all 14 frozen banks. Scaling only evidence in the mature shallow bank from 0.25 to 1 to 4 gave 485, 1,145 and 2,643 eligible entries, with 4, 14 and 42 selected. The whole collapsed network still had zero eligible entries at 4×. Its mean absolute fitting evidence from first to final bank was 0, 0.000076, 0.000121 and 0.138687. The comparable identity-initialized network had 0.038534, 0.047654, 0.056846 and 0.073234. Absolute strength, coverage, and downstream function matter alongside relative directional agreement. Scale experiments (archive path `experiments/results/step11-oracle.json.gz`) · Whole-bank replay (archive path `experiments/results/step11-rewrite-probe.json.gz`)

For the persistence test, we selected the two strongest distinct locally improving replacements with an ineligible entry from each frozen state. The ordinary learner made its synthesis-batch update and continued for up to eight subsequent training batches. The assay held each target executable fixed, recomputed its inputs and signed wishes, and stopped when its original mixer or threshold changed. In receiver 8 of the collapsed final bank, two encodings of one observed behavior had synthesis gain 64.294 and retained positive gains of 6.501–35.594 over all eight subsequent batches. The complete classifier's CE decreased by 0.00631–0.14539 per example on those interventions. The highest individual entry pressures were 28.77 and 19.39 for the two encodings, below \(H=32\). By contrast, two fresh shallow replacements had positive later gain on only two and three of eight batches, and the two selected learned-two-bank anchors were already invalid after the ordinary synthesis update. The selected residual proposals had mixed or negative later gain. The persistent witness is real and concentrated in a specific collapsed state. Anchored proposal replay (archive path `experiments/results/step11-oracle.json.gz`)

The pending control replaced independent commitment for that receiver with one anchored executable at a time. It uses the same free count generator as the immediate arm. Each minibatch adds the exact observed gain once and floors support at zero. It commits at support of at least 32 with positive current gain, discards at zero, holds zero-gain support, and blocks unrelated edits to the anchored receiver until resolution. Ordinary pressure and head adaptation continue. The pending arm finished at 76.78% and CE 1.1472, compared with immediate count at 84.14% and 0.9322. It committed 188 receiver proposals with mean age 54.6 updates, abandoned 443, and observed 1,117 zero-gain rechecks. It occupied 28.7 of 32 receiver slots on an average update. At least one proposal was still pending after 523 updates and a zero-gain streak reached 109. These are costs of holding a particular proposal identity as both the downstream circuit and the data change. One threshold per replacement is insufficient by itself as a practical historical rule. Pending trial (archive path `experiments/results/step11-pending.json.gz`)

## G. Sustained learning

Train CE is the fitted end-of-epoch evaluation over the complete 55,000-example training fold. Validation CE and accuracy use the same 5,000 held-out examples at every measurement. All rows completed five epochs and 540 updates. CPU sums training work inside the process, excluding evaluation, serialized checkpoint I/O, and read-only intervention assays. Each ordinary-memory row retains FP32 entry pressure. Functional movement costs a fixed 0.0625 evidence units per changed Boolean output, including on the short batch.

| Architecture | Proposal generator | Criterion | Historical memory | Seed | Epochs | Train CE | Val CE | Val accuracy | Train CPU s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 32 × 1 | Greedy | Bit | Ordinary | 42 | 5 | 0.8853 | 0.8887 | 84.88% | 12.55 |
| 32 × 1 | Count | Bit | Ordinary | 42 | 5 | 0.8807 | 0.8887 | 84.98% | 18.59 |
| 32 × 1 | Count | Functional | Ordinary | 42 | 5 | 0.9019 | 0.9107 | 84.82% | 98.24 |
| 32 × 1 | Count | Gain | Ordinary | 42 | 5 | 0.9120 | 0.9322 | 84.14% | 89.18 |
| 32 × 1 | Threshold only | Functional | Ordinary head | 42 | 5 | 1.6427 | 1.6519 | 56.36% | 13.61 |
| 32 × 1 | Greedy + threshold | Functional | Ordinary | 42 | 5 | 0.8659 | 0.8760 | 85.58% | 19.06 |
| 32 × 1 | Count + threshold | Functional | Ordinary | 42 | 5 | 0.8961 | 0.9062 | 84.76% | 104.71 |
| 32 × 1 | Count | Accumulated gain | Pending receiver | 42 | 5 | 1.1388 | 1.1472 | 76.78% | 22.94 |
| 32 × 1 | Greedy | Bit | Ordinary | 43 | 5 | 0.9050 | 0.9094 | 84.80% | 12.30 |
| 32 × 1 | Count | Bit | Ordinary | 43 | 5 | 0.8990 | 0.9032 | 84.58% | 19.62 |
| 32 × 1 | Count | Gain | Ordinary | 43 | 5 | 0.8784 | 0.8913 | 84.18% | 92.46 |
| 32 × 1 | Greedy + threshold | Functional | Ordinary | 43 | 5 | 0.8647 | 0.8797 | 84.80% | 19.20 |
| 32 × 1 | Greedy | Bit | Ordinary | 44 | 5 | 0.9260 | 0.9329 | 84.30% | 12.64 |
| 32 × 1 | Count | Bit | Ordinary | 44 | 5 | 0.9346 | 0.9426 | 83.98% | 18.99 |
| 32 × 1 | Count | Gain | Ordinary | 44 | 5 | 0.9125 | 0.9304 | 82.24% | 91.42 |
| 32 × 1 | Greedy + threshold | Functional | Ordinary | 44 | 5 | 0.8934 | 0.9025 | 85.36% | 19.31 |
| 128 × 1 | Greedy | Bit | Ordinary | 42 | 5 | 0.9435 | 0.9546 | 85.66% | 18.10 |
| 128 × 1 | Greedy + threshold | Functional | Ordinary | 42 | 5 | 0.9399 | 0.9507 | 85.52% | 38.20 |
| 32 × 2 identity | Greedy | Bit | Ordinary | 42 | 5 | 0.9258 | 0.9357 | 82.54% | 14.15 |
| 32 × 2 identity | Greedy + threshold | Functional | Ordinary | 42 | 5 | 0.8637 | 0.8666 | 85.14% | 24.11 |

Mean shallow CE over three seeds was 0.9103 for greedy, 0.9115 for count with bit costs, 0.9179 for free count, and 0.8861 for greedy plus threshold. Mean accuracies were 84.66%, 84.51%, 83.52% and 85.25%, respectively. Free count led validation accuracy at epoch one on all three seed pairs (80.44%–82.54% versus 65.64%–69.02% for greedy), then lost accuracy in at least one later epoch on every seed. On seed 44 it fell to 82.24% after reaching 83.86% at epoch three. At seed 42, it committed 54,738 mixer table entries, 51,319 of them previously ineligible. It changed 793,443 receiver/example outputs across the updates. The matched functional-cost control limited that movement to 40,875 and finished with 84.82% accuracy and 0.9107 CE. At the sampled first and quarter updates, mean absolute body/head CE interaction was 0.555 total CE units per batch in free count versus 0.034 in functional count and 0.104 in greedy. Those observations are descriptive, since each policy reaches different frozen states.

The frozen-mixer and conditional count-plus-threshold controls bracket the effects of the narrower threshold extension. The frozen-mixer condition left representational changes to the receivers' operating points alone. The conditional count proposal lowered seed-42 epoch-one CE to 1.3841 compared with 1.4329 for greedy plus threshold, then finished at 0.9062 versus 0.8760. The archived checkpoints contain fixed 2,048-example training-probe CE, validation CE, margin and tie histograms, class distributions, and per-update pressure, turnover and sampled functional movement. The normalized curves plot performance against global updates, training examples and CPU. [Shallow curves](figures/step11-curves-w32-d1-e5.png) · [Width-128 curves](figures/step11-curves-w128-d1-e5.png) · [Two-stage curves](figures/step11-curves-w32-d2-e5.png) · Curve data (archive path `experiments/results/step11-curves.json.gz`)

At width 128, fixed-vote fan-out fell from 120 to 30 head consumers per feature. Greedy plus threshold yielded a small CE improvement (0.9546 to 0.9507), a 0.14 percentage-point accuracy reduction, and about twice the training CPU. Thresholds moved on 125 of 128 receivers. Restoring newly active dependencies reduced fitted accuracy by 18.60 points in the threshold arm and 3.82 points in greedy. That measures learned reliance with the fitted head fixed. It does not imply a wider threshold model is the better predictor.

In the paired two-bank identity study, greedy plus threshold improved joint validation accuracy by 2.60 points. Restoring the second bank in the combined arm reduced accuracy by 0.28 points and increased CE by 0.0290. In the plain greedy model the corresponding changes were 3.90 points and 0.3758 CE. Restoring only newly active second-bank connections of the combined model reduced accuracy by 1.18 points. Its threshold and mixer interventions are coupled, so restoring an entire bank can have a smaller effect than changing only one family. The accuracy gain across runs does not establish more useful second-stage computation. Architecture runs (archive path `experiments/results/step11-composition.json.gz`) · Restoration data (archive path `experiments/results/step11-restoration.json.gz`)

## H. Computational efficiency

For seed-42 shallow greedy, total training CPU by stage was 2.25 s forward, 1.48 s direct CE credit, 4.02 s backward, 2.27 s entry evidence, and 1.88 s optimizer, including 0.34 s for ordinary pressure. The total also includes 0.57 s preparing the batches and per-update bookkeeping. Repeated subprocess timings above used equal prepared inputs. Whole-run wall time includes process contention. Worker peak RSS uses a high-water mark and includes prepared data and Python. Workers reused for multiple conditions can carry earlier high-water marks.

| Seed-42 condition | Ranked entries | Evaluated prefixes | Generation CPU s | Exact prefix scoring CPU s | Threshold CPU s | Pressure CPU s | Peak rewrite scratch MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Count + bit | 10,531,484 | 2,951 | 4.01 | 0.14 | — | 0.49 | 0.10 |
| Count + functional | 9,648,496 | 9,648,496 | 63.19 | 18.03 | — | 0.48 | 2.01 |
| Count + free | 8,626,673 | 8,626,673 | 56.73 | 16.88 | — | 0.47 | 2.01 |
| Greedy + threshold | — | — | 0.05 | — | 3.02 | 0.49 | — |
| Count + threshold | 9,754,117 | 9,754,117 | 64.70 | 19.02 | 3.95 | 0.49 | 2.01 |
| Greedy + threshold, width 128 | — | — | 0.11 | — | 10.56 | 1.70 | — |
| Count + pending gain | 1,172,938 | 1,172,938 | 8.61 | 1.93 | — | 0.53 | 2.01 |

Generation includes ranked count displacement construction. Pending reevaluation and support used a further 1.89 s. The per-group eight-input oracle enumeration took a median 0.163 CPU seconds and 0.319 wall seconds under the measured workload. It is read-only and separate from the training runtime. Grouped threshold synthesis avoids materializing all output traces and is the practical added search operation here. Whole-bank ordinary eligibility events over the width-128 five-epoch runs were 9,601 for greedy and 226,524 for greedy plus threshold, while commits were 6,639 and 6,833. Threshold mobility changed the competition for mixer updates far more than total mixer turnover. In the frozen initial width-128 probe the unrestricted prefix arm took roughly 0.75 CPU seconds, compared with roughly 0.028 seconds for threshold-only. The experiments doubled down on the narrower mechanism for the moderate-width trajectory.

## I. Theoretical synthesis

A meaningful optimization step is a replacement of executable behavior on a specified set of inputs, accompanied by its acceptance rule and optimizer memory transition. Encoding distance identifies what must be written and remains useful for implementation and historical bookkeeping. The measured alternatives demonstrate that multiple written bits can make a smaller output change than one bit. Parameter distance and functional distance therefore answer different questions. Functional distance predicted downstream movement in this study and still leaves open whether the change improves CE on another batch.

Greedy was close to the exact **eligible** penalized optimum almost everywhere. Its blind spot is the primitive's current sensitivity and eligibility boundary. At count zero, two edits can jointly cross a threshold while each has zero gain alone. At a dataset scale, there can also be too little signed evidence to justify the encoding cost of useful alternatives. Count-directed generation supplies proposals across an insensitive region, and the operating-point mechanism changes the receiving function directly. Those mechanisms can share the same behavioral objective, freezing rule, and commit transaction while using different mathematical solvers. The threshold scan gives a tractable primitive-specific choice even at fan-in 784.

Historical support should refer to the same executable intervention or behavior with a valid anchor. The persistent collapsed-state example supports that interpretation. In the single-bank trial, keeping one weak proposal blocks opportunities to adapt as the head and surrounding circuit move. The current fixed functional penalty reduces disruptive rewrites in a targeted comparison. A reliable statistical acceptance rule has to account for evidence magnitude, stability of the proposed behavior and global composition. Simply scaling all wishes leaves their directions fixed and changes affordability. It cannot reconstruct credit that was already zero.

The Programmable Lottery Hypothesis gains a further distinction. Representability asks whether a circuit of the chosen architecture can implement the useful computation. Credit access asks whether downstream evaluation supplies a useful request at a candidate receiver. Synthesizability asks whether a tractable local search can realize that request under the chosen adaptation rule and historical memory. Composability asks whether the resulting replacements still help when combined and applied to new examples. Step 11 separates cases where each can fail. Preserving an initialized identity path helps credit access. A locally exact threshold can improve the classifier, and the trained second bank may still contribute less than a simpler control. A route for evidence, reachable computational alternatives, and global statistical value have to be established independently.

## J. Hypothesis assessment

| Hypothesis | Assessment | Basis |
|---|---|---|
| H11.1 Shared learning abstraction | Supported | Head and dense operations share signed frozen gain and simultaneous transition. Standard arithmetic and pressure were preserved in the tagged replay. |
| H11.2 Synthesis accessibility | Supported | The exact subspaces isolate four real eligibility barriers in the collapsed final bank, two smaller greedy search gaps, and a more frequent encoding-cost barrier across the sampled states. |
| H11.3 Functional optimization geometry | Supported | Functional movement predicts later vote and score perturbation better than entry distance. Its ability to predict stable improvement remains limited by the mixed independent CE results. |
| H11.4 Structured computational rewriting | Supported | Count-directed proposals recover exact positive bit-cost replacements excluded by ordinary eligibility. No consistent shallow learning advantage followed under that cost. |
| H11.5 Operating-point synthesis | Supported with scope | Threshold fitting reactivated informative saturated receivers in frozen cases. The narrower joint arm improved shallow CE across all seeds. A consistent sensitivity gain or stronger learned depth remains unestablished. |
| H11.6 Historical support for rewrites | Unresolved | A coordinated replacement persisted with insufficient individual pressure. The tested one-pending policy substantially underperformed immediate commitment and ordinary greedy. |

## K. Minimal supported methodology

Keep the FP32 bounded-CE learner with exact Boolean forward execution, ordinary entry pressure, greedy mixer allocation, and simultaneous installation as the default. Use greedy plus a functional-cost threshold refit for the supported operating-point experiment. Keep the exact oracle, count policies, and pending control as explicitly invoked research tools. Bit cost can exclude behaviorally small useful changes, and eliminating it can destabilize training. Choosing a statistical cost for functional replacement remains open.

## L. Reproduction and limitations

The matched runs used Python 3.14.7, NumPy 2.5.3 with OpenBLAS 0.3.34.106.0, and four logical x86-64 CPUs on Linux. Single-thread BLAS and independent worker processes were used. The prepared fold is MNIST train data with fixed split seed 42, pixels at least 128, training orders 4201–4205, batch size 512 and a 216-example tail. Each five-epoch run consumed 275,000 examples. The official test fold stayed reserved. The diagnostic groups are purposefully selected and overlap. Exact search covers eight unary connections at a time, and the width and composed training results are single-seed comparisons. Deep saturation recovery was evaluated through frozen interventions. The study used one functional penalty and one pending policy. The five-epoch window cannot establish asymptotic convergence.

The fixtures cover redundant edits, zero isolated gain with affordable
collective gain, the same coordinated change rejected by cost, an edit exchange
with finer functional movement, equivalent executable encodings, saturation
with available credit, count displacements across an insensitive region,
exhaustive threshold and conditional fitting, a local/global sign reversal,
a batch-to-batch reversal, and persistent coordinated support below
individual pressure threshold. The active suite includes byte-exact packed
and array comparison, repeated-source intervention, frozen simultaneous
proposals, candidate optima verified by scalar enumeration, threshold
displacement checks, and one-time pending evidence and anchor checks. A
resumed run from the archived Step 11 epoch-1 greedy checkpoint reproduced
the seed-42 uninterrupted executable and pressure at epoch five. A separate
1,024-example control reproduced the pending executable, entry pressures,
anchored proposals and per-epoch CE through a 1-to-5 epoch resume.
[Active checks](../../tests/README.md)

The Step 11 implementation and measurements are archived at `step11-research`. From that checkout with MNIST present, run the following. To preserve
the checked-in output files, set the result and figure paths to local working
directories and pass the corresponding source archives to the renderer.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
results=experiments/results
checkpoints="$results/step11-checkpoints/epoch5"
models="$results/step11-models/epoch5"

python -m experiments.step11_learning --condition greedy --seed 42 --seed 43 --seed 44 \
  --epochs 5 --workers 3 --checkpoints-dir "$checkpoints" --models-dir "$models" \
  --first-epoch-dir "$results/step11-checkpoints/epoch1" --output "$results/step11-baseline.json.gz"
python -m experiments.step11_equivalence --epoch5-dir "$checkpoints" --output "$results/step11-equivalence.json"
python -m experiments.step11_oracle --group-size 8 \
  --early-checkpoint "$results/step11-checkpoints/epoch1/greedy-42.json.gz" \
  --output "$results/step11-oracle.json.gz"
python -m experiments.step11_rewrite_probe --wide-initial --output "$results/step11-rewrite-probe.json.gz"

python -m experiments.step11_learning --condition count-bit --condition count-functional \
  --condition count-free --seed 42 --epochs 5 --workers 3 \
  --checkpoints-dir "$checkpoints" --models-dir "$models" --output "$results/step11-rewrites.json.gz"
python -m experiments.step11_learning --condition threshold-functional --condition greedy-threshold-functional \
  --condition count-threshold-functional --seed 42 --epochs 5 --workers 2 \
  --checkpoints-dir "$checkpoints" --models-dir "$models" --output "$results/step11-thresholds.json.gz"
python -m experiments.step11_learning --condition greedy-threshold-functional --condition count-bit \
  --condition count-free --seed 43 --seed 44 --epochs 5 --workers 4 \
  --checkpoints-dir "$checkpoints" --models-dir "$models" --output "$results/step11-confirmation.json.gz"
python -m experiments.step11_pending --seed 42 --epochs 5 \
  --checkpoints-dir "$checkpoints" --models-dir "$models" --output "$results/step11-pending.json.gz"

python -m experiments.step11_learning --condition greedy-wide --condition greedy-threshold-functional-wide \
  --condition greedy-two-identity --condition greedy-threshold-functional-two-identity \
  --seed 42 --epochs 5 --workers 4 --checkpoints-dir "$checkpoints" --models-dir "$models" \
  --output "$results/step11-composition.json.gz"
python -m experiments.step11_restoration \
  --checkpoint "$checkpoints/greedy-42.json.gz" --checkpoint "$checkpoints/greedy-threshold-functional-42.json.gz" \
  --checkpoint "$checkpoints/greedy-wide-42.json.gz" --checkpoint "$checkpoints/greedy-threshold-functional-wide-42.json.gz" \
  --checkpoint "$checkpoints/greedy-two-identity-42.json.gz" \
  --checkpoint "$checkpoints/greedy-threshold-functional-two-identity-42.json.gz" \
  --output "$results/step11-restoration.json.gz"
python -m experiments.step11_curves
python -m unittest discover
```

The recorded threshold panel resumed from completed epoch checkpoints after
an interrupted worker process. The `--resume` switch validates configuration
and the completed data orders before training any remaining epochs. Epoch
CPU sums include work from both invocations. Control repeated timings by
isolating the processes when comparing wall time.
[Raw experiment files](../../experiments/results/README.md) ·
Portable executables (archive path `experiments/results/step11-models/README.md`) ·
Complete optimizer checkpoints (archive path `experiments/results/step11-checkpoints/README.md`)
