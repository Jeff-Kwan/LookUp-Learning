# Step 12.5 — Collective Learning Stability and Computational Interference

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

The seed-42 reversible LCL program lost training fit as well as validation accuracy. Its source-credit signs stayed strong through the failure. Frozen replays showed that individual executable edits could have the right fitting direction and still interfere when installed together. Earlier in the decline, some complete updates improved the fitting batch while harming disjoint examples. The first mixer dominated both patterns in the selected windows. Raising the shared support threshold from two to four improved five-epoch coupling across all three circuit seeds, but one confirmation lost nearly twenty validation points in the fifteenth epoch. Exact fitting-batch acceptance preserved the warm starting fit with six small updates before stalling. Changing when the mixer and receiver install their edits did not prevent the first-epoch decline.

## Experimental reference

All new runs used width 128, point-basis receiving LUTs, programmable unary mixers, the dense unary head, and count-normalized cross-entropy. The example-level FP32 magnitude learner accumulates signed and squared moments and admits an edit when the signed moment and current sum are positive and the squared signed moment is at least the shared support threshold squared times the second moment. The original learner publishes every eligible bit simultaneously. The new policies retain the same objective, evidence units, optimized scaling, and executable operations.

Binarized MNIST uses 55,000 training examples, 5,000 stratified validation examples, pixel threshold 128, split seed 42, and order seed 4201. Circuit seeds are separate from the split and order. Validation is used for reporting. The official test partition stays outside this investigation. Frozen interventions use one scheduled fitting batch and the next scheduled full disjoint batch in the same training epoch, fixed before running any interventions. Except where shown explicitly, positive gain means a reduction in mean count CE. Accuracy is reported alongside it because an intervention can improve one metric and harm the other.

## A. Anatomy of collapse

The seed-42 coupling replay from initialization matched [Step 12.4](step12-4-boolean-learning-geometry.md) across all 540 updates, the five full-partition metric and representation records, and the final executable, optimizer arrays, and random state. The capture saves initial and epoch boundaries, several points in epochs three and four, and ten points within epoch five. An intra-epoch capture includes its exact next-batch cursor and recent edits. The warm fork uses the epoch-four executable and complete moment history.

| State after | Full train accuracy | Validation accuracy | Train count CE | Val count CE | Val mean margin | Val mean mass |
|---|---:|---:|---:|---:|---:|---:|
| Epoch 3 | 74.78% | 73.92% | 1.3281 | 1.3389 | 2.328 | 23.029 |
| Epoch 4 | 80.91% | 80.86% | 1.2016 | 1.2085 | 3.236 | 16.524 |
| Epoch 5, batch 4 | 81.44% | 81.42% | 1.1973 | 1.2057 | 3.312 | 16.540 |
| Epoch 5, batch 54 | 75.46% | 75.56% | 1.3119 | 1.3118 | 2.893 | 16.811 |
| Epoch 5, batch 67 | 79.98% | 79.62% | 1.2846 | 1.2939 | 2.831 | 18.122 |
| Epoch 5, batch 81 | 77.91% | 77.62% | 1.2550 | 1.2609 | 2.887 | 17.866 |
| Epoch 5, batch 94 | 63.99% | 63.62% | 1.5088 | 1.5197 | 1.769 | 17.209 |
| Epoch 5, end | 67.15% | 66.82% | 1.4100 | 1.4111 | 1.745 | 19.138 |

The decline was intermittent. The batch-54 setback partly recovered before validation dropped 14 points between batches 81 and 94. During those 13 updates, 6,157 of 6,254 edits were first-bank mixer bits. The same updates contained 631 of epoch five's 1,292 consecutive reversals. First-mixer edits per update rose from 167 in batches 1–27 to 474 in batches 82–94. The training and validation declines track closely, so the measured failure is loss of established fit.

On the fixed 512-example representation probe, the first logical state had 511 distinct codes at the fork and 508 after batch 94. Each subsequent reversible block preserved the cardinality of the state it received. First-bank bit entropy fell from 0.277 to 0.239 bits and the gap between mean between-class and within-class Hamming distances shrank from 0.0439 to 0.0362. On the fixed 256-pair source probe, the fraction of jointly nonzero signs that agreed stayed at 100% at the fork and 99.4% after batch 94. The corresponding magnitude correlation fell from 0.910 to 0.831. Strong source signs and many distinct codes coexisted with shrinking margins and a much weaker classifier.

Capture and reproducibility receipt (archive path `experiments/results/step125-collapse.json.gz`) · Full-partition chronology and source probes (archive path `experiments/results/step125-chronology.json.gz`) · [Chronology figure](figures/step125-chronology.png)

## B. Interference localization

The replays run the whole classifier after each edit. A source intervention forces a feature value for an example. An executable parameter intervention toggles an actual table entry, potentially changing the computation for many examples and many farther receiving addresses. For subset \(P\), the interaction residual is the exact joint gain of \(P\) minus the sum of the isolated gains of those same edits. The archive contains the seven nonempty combinations of hidden mixer \(U\), receiving table \(T\), and output head \(O\), bank-only and leave-one-bank-out pairs, and same-mask interactions. Every complete proposal is evaluated directly.

| Fitting window | Full proposed edits | Full fit gain | Full separate gain | Dominant observation |
|---|---:|---:|---:|---|
| Epoch 5, batch 1 | 24 | +0.00633 | −0.00044 | Mixer contributes −0.00068 on separate examples |
| Epoch 5, batch 2 | 31 | +0.00255 | −0.01356 | The fitting gain already transfers poorly |
| Epoch 5, batch 15 | 144 | +0.00502 | −0.01392 | Mixer alone +0.00432 fitting and −0.01608 separate |
| Epoch 5, batch 28 | 419 | +0.01088 | +0.00169 | One early-mixer subset reverses its separate gain when combined |
| Epoch 5, batch 55 | 825 | −0.02701 | −0.04639 | Bank 0 alone reproduces both harms exactly |
| Epoch 5, batch 68 | 66 | +0.04225 | +0.03005 | Accuracy falls 1.95 and 3.71 points on the same two batches |
| Epoch 5, batch 82 | 206 | +0.01896 | −0.02556 | Dropping bank 0 turns separate gain positive at +0.00358 |
| Epoch 5, batch 95 | 697 | +0.03705 | +0.10495 | Receiving edits offset fitting loss from mixer edits |
| After epoch 5, next batch | 330 | −0.00330 | −0.05831 | Bank 0 alone reproduces both harms exactly |

At batch 55, all 20 sampled eligible isolated flips improved fitting CE and their local signs agreed with the exact parameter signs. Those same flips sum to +0.06753 in isolation and give only +0.00712 jointly. A separate sample of 20 early mixer flips on the independent batch sums to +0.00467 in isolation and gives −0.00663 jointly. At batch 28 an early-mixer sample sums to +0.09021 and gives −0.00080 jointly on separate examples. At batch 95 an early-mixer sample goes from +0.12065 isolated to −0.00634 joint on fitting examples. These are destructive within-family instances on identical masks.

Interactions between families also matter. In the first sequential control window, mixer and receiver each improved fitting CE in isolation as a family (+0.00296 and +0.00009). Their union gave −0.00172 and the complete proposal −0.00143 fitting and −0.00884 separate. At coupling batch 95 the receiving family alone gained +0.16538 fitting, the mixer alone lost 0.05858, and the union gained +0.03705. Its residual of −0.06976 describes lost additivity while the joint update still improves the objective. The ordinary XOR held-out control had a marginal fitting gain of +0.00086 and separate harm of −0.00069 after epoch five. The shallow control improved both (+0.00287 and +0.00109) in its matched window. The coupling's two full −/− cases needed no cross-bank interaction to arise. The early sequential sample had only 54% and 71% source-sign agreement in its first two banks, so weak elementary credit remains a plausible additional factor for that architecture.

Proposal count was an imperfect proxy for displacement. One first-bank mixer edit at fitting batch 15 changed 0.20%, 0.20%, 0.69%, and 1.35% of the four successive banks' logical bits. At fitting batch 55, the complete proposal changed 1.59% in bank 0 and 5.49% in the final bank, with separate-example movement of 1.47% and 5.20%. At epoch six batch one, the collapsed reference changed over 8% of the final logical bits on each batch, while warm support four's one-edit proposal changed under 0.05% and had a small transfer loss. The same-window cold support-four proposal changed under 0.02% and gained slightly on both batches.

Six fixed-seed draws per quarter and half retention, plus the full mask, gave no general ordering. At batch 55, the half-retained masks improved mean fitting gain to +0.0115 but still lost 0.0078 on separate examples on average. Quarter retention averaged −0.0399 fitting and −0.0375 separate. At batch 28, half retention lost on average on both batches while the full proposal helped both. At batch 95, all six half masks helped both and improved average fitting gain. At batch 82, both thinning levels helped fitting in all six draws, and only two of six for each level helped separate examples. Movement and gains depend on which computation the subset displaces.

Exact replay archive, including isolated directions, coverage, rank agreement, family and bank gains, and all thinning repeats (archive path `experiments/results/step125-replay.json.gz`)

## C. Statistical reliability and historical context

Across the 13 reversible reference windows, six full proposals improved both batches, five improved fitting and harmed separate examples, and two harmed both. The sampled window before the sharpest decline, batch 82, showed +0.0190 fitting and −0.0256 separate with 100% sampled source-sign agreement in each bank. This supports a transfer failure before the strongest measured loss of fit alongside evidence of destructive adaptation in other windows. The disjoint batches are finite samples, so the signs can vary with which examples were drawn.

Among 250 sampled eligible isolated flips, 241 improved fitting. On separate examples, 141 of those helped, 66 harmed, and 34 tied. Eight of the nine fit-negative isolated flips helped separate examples. Fitting local ranks usually tracked exact fitting gains. The rank correlation was about 0.48 by batch 15 and the fitting-evidence rank correlated negatively with separate exact gains in 8 of 13 windows. Among 240 sampled candidates blocked by retained opposition, 189 improved both batches, 50 improved fitting alone, and one harmed both. The samples are targeted within cohorts and families. They estimate neither parameter-wide rates nor the effect of committing every useful isolated flip.

The history assay re-observes up to four preceding minibatches with the current executable held fixed. Both retained and recent-only eligibility then include the same current fitting batch. It records exposures since an actual modification, current opposing evidence and support, old and recent history, and exact current and earlier parameter gains on the same examples. Of 105 retained-only samples, 104 helped fitting. On separate examples there were 47 gains, 30 harms, and 28 near zero at a \(10^{-7}\) tolerance. Of 112 recent-only samples blocked by negative retained evidence, 107 helped fitting and 87 helped separate examples, with 24 separate harms. Of 108 comparisons for that cohort at adjacent archived states with the same edit polarity and evaluated on the same examples, 48 independent gains reversed sign at \(10^{-12}\) tolerance. At the healthy fork, 372 entries would qualify with short-window evidence and were still opposed by retained history. Eight of nine sampled from that cohort helped separate examples. After batch 54, seven of nine retained-only samples helped separate examples and none harmed them.

Old support can retain useful information, and old opposition can block useful current edits. Recent gains also depend on context and selection. At the healthy fork, first-mixer entry 164938 had gone 48,344 examples since its last commit and helped both contemporary minibatches. After batch 94, entry 66068 had gone only 512 examples since its last commit, qualified under both histories, and gained 0.00727 fitting while losing 0.00219 separate. Age alone did not determine relevance. The broader archive keeps exposure age, exact gain, receiver behavior and movement per sampled parameter. The frozen recent assay does not test a trained forgetting policy, and the imposed winner counts would alter proposal sizes if committed. This is consistent with why [shallow forgetting](step12-4-boolean-learning-geometry.md) helped one healthy continuation while [deep forgetting](step12-3-efficient-learning-and-composition.md) intensified instability.

Retained/recent history, age, and prior-context replay archive (archive path `experiments/results/step125-drift.json.gz`)

## D. Global adaptation and update frequency

The support and batch-size contrasts reuse the original deterministic policy. B512 consumes 108 updates per epoch and B128 consumes 430, with 55,000 examples per epoch in either case. The table shows the complete validation accuracy trajectory and directly pairs full-training and validation performance at epoch five.

| Reversible seed 42 | Validation accuracy, epochs 1–5 (%) | Epoch 5 train / val accuracy | Epoch 5 train / val count CE | Epoch 5 edits | Training CPU, five epochs |
|---|---|---:|---:|---:|---:|
| H2 / B512 | 72.20, 73.16, 73.92, 80.86, 66.82 | 67.15% / 66.82% | 1.410 / 1.411 | 25,325 | 22.41 s |
| H4 / B512 | 72.18, 78.06, 78.04, 79.76, 82.30 | 82.87% / 82.30% | 1.075 / 1.082 | 1,150 | 25.68 s |
| H8 / B512 | 65.74, 70.12, 72.68, 72.26, 73.14 | 72.65% / 73.14% | 1.465 / 1.468 | 493 | 26.01 s |
| H2 / B128 | 67.40, 50.72, 37.04, 40.82, 33.98 | 34.45% / 33.98% | 1.808 / 1.818 | 92,039 | 45.87 s |
| H4 / B128 | 69.24, 78.28, 80.76, 83.36, 83.84 | 84.28% / 83.84% | 1.096 / 1.105 | 1,869 | 44.66 s |

Smaller batches supplied more commitment opportunities. Their effect depended on support: they deepened the H2 failure and raised epoch-five H4 accuracy slightly while worsening H4 count CE slightly and costing about 74% more training CPU. H4 also reduced first-bank mixer commitments from 24,461 to 1,115 at B512 in epoch five, and H8 delayed learning and fit less well. The matched XOR control confirms the sensitivity to H at B512. It went from 51.64% train and 51.10% validation at H2 to 83.09% and 81.22% at H4. Its previous H4/B128 counterpart reached 81.30% validation in five epochs. These are global controls. The comparison does not isolate thinning from changes in which evidence meets the support criterion over the whole trajectory.

The five-epoch H4/B512 advantage repeated on coupling seeds 43 and 44. At H2 those seeds peaked in epoch one at 72.30% and 61.22% validation, then finished at 34.96% and 40.36%. H4/B512 reached 82.76% and 81.28% in epoch four and finished epoch five at 83.02% and 80.04%. Seed 44 had a modest epoch-five accuracy decline with slightly better count CE. These comparisons use the same order and immutable data split.

Global controls (archive path `experiments/results/step125-global-controls.json.gz`) · Seed confirmations (archive path `experiments/results/step125-confirmation-support.json.gz`) · XOR comparison (archive path `experiments/results/step125-xor-control.json.gz`)

## E. Exact two-pass acceptance

The proposal uses a single observation of each example per parameter. A forward-only evaluation compares complete fitting scores before and after the proposed edit mask. Count CE per example compares the ratio of target score to total mass with one pseudocount per class. A stable log-ratio sum provides the measured gain, with an exact integer product comparison for numerically ambiguous aggregate signs. Only a strict improvement publishes the proposal. Rejection retains the newly accumulated moments for every entry and resets none. Acceptance resets only committed entries. Publication of the executable and state occurs together, and the extra diagnostic replays are outside training CPU.

In the warm comparison, acceptance committed six of 108 nonempty proposals. It installed 159 bits, rejecting 265,170 bit opportunities. No nonempty proposal tied and no rejected executable mask repeated exactly in epoch five. Rejection nevertheless recurred on overlapping eligible populations as the order and moments changed. Validation finished 0.38 points above the frozen control while count CE improved by just 0.0033. Acceptance directly prevents the measured class of fitting-batch regressions, while its rate of fresh proposals makes long-term behavior an empirical question. The first accepted update gained 0.00633 fitting and lost 0.00044 on the separate batch. The other four sampled provisional warm proposals lost on both, with separate losses growing from 0.174 to 0.699. Their actual transitions were zero because they were rejected. The separate batch is evaluation only.

## F. Staggered and recomputed adaptation

Alternating minibatches permit mixers on the first new minibatch and receivers on the next. All families still observe every example, and the head can commit on every minibatch. The matched opportunity control allows both hidden families together on one minibatch out of two and neither on the others, while keeping the same head and observation policy. The two-substep control instead installs mixer changes each minibatch, reexecutes the full program and recomputes all downstream wishes, then observes and installs receiver and head changes in that updated context. Each parameter family sees each example once, and archived substep transitions are the actual executable before, between, and after the two passes.

All schedules were detrimental compared with the frozen executable through the first warm epoch. The alternating and matched-opportunity comparison shows that staggering U and T did not beat simply gating both at the same nominal frequency in this fork. Actual commit counts differed because each policy changes which later edits are eligible. Recomputing evidence for T and O improved terminal fit versus alternating, but did not preserve the learned program's usefulness. Early-mixer edits still install jointly across all banks using one trace in the first substep. All five sampled second substeps improved both independent and fitting CE. On the second sampled update, the actual mixer substep lost 0.07375 fitting and 0.09164 separate, while the refreshed T and O substep recovered 0.05099 and 0.03227. Continued loss was possible even with useful receiver and head changes in the new context. The extra trace increased measured training CPU from 5.28 to 7.09 seconds in the warm epoch. Alternating and its matched control used 5.28 and 5.31 seconds.

The exact policy replay partitioned the actual committed masks for five fixed batches per policy. Alternating removed simultaneous hidden U–T effects by design, yet at batch 81 its mixer-only update lost on both partitions and had negative cross-bank residuals (−0.01657 fitting and −0.01743 separate). At the same batch, the matched-opportunity control still gained +0.10174 and +0.09024 overall despite strong negative U–T and cross-bank residuals. Recomputed substeps had positive U–T interactions on all five fitting probes and four of five separate probes when the actual two-substep edit mask was evaluated from the original state. At batch 27 the 31 actual receiving edits were almost inert against the original mixers and became useful after the mixer changes. The joint update still harmed both batches. The head and body rarely committed on the same batch. Only one recomputed sample had both, and its interaction depended on whether evaluated at the original state or in the actual second substep, limiting inference about head–body interactions. Exact warm policy replay (archive path `experiments/results/step125-policy-replay.json.gz`)

## G. Finite-step attribution

For an ordinary LCL branch, with old and new counts \(s,s'\) and receiving tables \(T,T'\), the count-first change is
\[
T'[s']-T[s]
= \underbrace{T[s']-T[s]}_{\text{count}} + \underbrace{T'[s']-T[s']}_{\text{table}}.
\]
For a nonzero count difference, divide the count term by \(s'-s\) to obtain the secant and multiply it by the summed vote changes. The zero-count-difference term is zero. Applying the receiving change first gives \(T'[s]-T[s] + T'[s']-T'[s]\). The two formulae reproduce the same realized change with different attributions. The instrument verifies both per site across actual proposals, separates direct mixer-count movement from upstream changes of mixer input, then separately verifies the full XOR transition. An incoming identity bit can move even where the assessed ordinary receiving branch does not.

With a parity table, two increments that each change a zero to one jointly return to zero. The count secant vanishes although dropping either proposed edit from the joint program would change the output. In the scalar order fixture, count-first contributions are (0, 0) and table-first contributions are (+1, −1). In the coupling batch-55 replay, counts changed at 7.6%, 13.2%, 32.1%, and 38.7% of sites from first to final bank. The count-first secant was zero at 79%, 95%, 88%, and 91% of those sites. Banks 1–3 had no direct mix contribution in this proposal. They inherited the altered inputs. In the final bank, 3.6% of the branch outputs and 6.4% of the complete residual outputs flipped on fitting examples.

The whole-classifier conditional comparison removes one edit from the already proposed executable, then compares exact loss with that of the full proposal. Among 113 sampled edits, count-first sign agreement with this conditional score was 57/82 jointly nonzero fitting and 53/67 separate. Table-first achieved 62/83 fitting and 53/67 separate. At epoch three, one edit had zero separate-example attribution under both orders and zero isolated gain, yet including it in the proposal helped by \(4.29\times10^{-5}\). At fitting batch 15 one receiving edit had table-first attribution \(1.34\times10^{-4}\), count-first attribution zero, and exact conditional gain only \(4.79\times10^{-6}\). The decomposition measures realized movement and exposes cancellation. Its variable relationship with isolated, conditional, and independent full-objective effects gives little basis for using it to revise executable updates.

Finite-step fixtures and observed transition records (archive path `experiments/results/step125-drift.json.gz`)

## H. Warm fork, continuations, and supported methodology

All warm conditions used the same 220,000 processed examples, 432 completed updates, bitwise-identical executable and moments, preserved RNG, and identical future minibatches. The frozen trainer processed observations for the diagnostic counter but kept its executable constant. Ordinary H2 is the exactly reproduced transition from the same state.

| Epoch-five condition | Full train / val accuracy | Full train / val count CE | Edits committed | Deferred or rejected | Epoch training CPU |
|---|---:|---:|---:|---:|---:|
| Original H2 | 67.15% / 66.82% | 1.4100 / 1.4111 | 25,325 | 0 | 4.17 s |
| Frozen executable | 80.91% / 80.86% | 1.2016 / 1.2085 | 0 | 178,160 deferred | 5.28 s |
| H4 | 82.95% / 82.12% | 1.1652 / 1.1748 | 157 | 0 | 5.28 s |
| Two-pass acceptance | 81.17% / 81.24% | 1.1969 / 1.2052 | 159 | 265,170 rejected | 6.13 s |
| Alternating | 63.56% / 64.08% | 1.4756 / 1.4764 | 40,770 | 19,618 deferred | 5.28 s |
| Matched opportunities | 67.20% / 66.08% | 1.3861 / 1.3911 | 35,879 | 18,332 deferred | 5.31 s |
| Two substeps | 68.49% / 68.58% | 1.3289 / 1.3325 | 32,081 | 0 | 7.09 s |

In the warm panel, measured worker peak memory was 191–227 MiB across the six new branches. Excluding evaluation and checkpoint I/O, recorded training wall time was 12.0–29.3 seconds under concurrent execution. CPU captures the training operation cost more directly here. The complete archives include worker wall and peak RSS, training wall and stage CPU by epoch, full train/validation margin and mass, feature entropy and diversity, head and bank activation, accepted and deferred counts, support quantiles, evidence scales and coverage, and consecutive entry reversals. Within-epoch validation trajectories use examples, optimizer updates, and training CPU as the three time axes. Sampled learning updates include full disjoint training-batch effects for the warm policies and explicit 64-example probes inherited from the earlier runner.

Warm policy archive (archive path `experiments/results/step125-warm-controls.json.gz`) · [Within-epoch warm curves](figures/step125-warm-controls.png)

### Continued learning

| Reversible seed-42 trajectory | Validation, epochs 5 / 7 / 9 / 10 / 15 | Final full train / val accuracy | Final train / val count CE | Total training CPU |
|---|---|---:|---:|---:|
| Original H2 / B512 | 66.82 / 59.30 / 46.00 / 53.74 / 51.66% | 50.97% / 51.66% | 1.631 / 1.626 | 79.82 s |
| Cold H4 / B512 | 82.30 / 84.26 / 84.12 / 85.40 / 87.20% | 87.79% / 87.20% | 0.984 / 0.994 | 78.06 s |
| Cold H4 / B128, through epoch 10 | 83.84 / 83.00 / 84.22 / 85.10 / — | 85.18% / 85.10% | 1.032 / 1.039 | 91.53 s |
| Warm H4 / B512 | 82.12 / 83.10 / 63.58 / 72.68 / 80.52% | 81.49% / 80.52% | 1.188 / 1.204 | 75.89 s |
| Warm acceptance | 81.24 / 81.24 / 81.24 / 81.24 / 81.24% | 81.17% / 81.24% | 1.197 / 1.205 | 85.71 s |
| Cold acceptance | 69.04 / 69.04 / 69.04 / 69.04 / 69.04% | 69.70% / 69.04% | 1.463 / 1.469 | 89.32 s |

From initialization, H4/B512 kept improving after epoch five and came within 0.82 validation points of the archived fifteen-epoch shallow H2/B512 control (89.35% train, 88.02% validation). H4/B128 reached comparable accuracy with better count CE at the same epoch-ten exposure, using 4,300 updates compared with 1,080 at B512. Raising support only at the warm fork bought three healthy epochs. It did not reproduce the trajectory that built its computation under H4, and its epoch-nine decline coincided with a rise to 6,207 edits. This path dependence is consistent with both the learned program and its retained evidence affecting future proposals. The fork changes the threshold alone and leaves those two inherited factors coupled.

The paired late replay reconstructed both seed-42 H4 paths from epoch five, matching all 432 recorded updates in each path through epoch nine. At epoch eight batch 91, a high-commit warm update contained 192 first-mixer edits and gained +0.00221 on fitting while losing 0.00970 separately. The cold state used only three edits and gained on both batches. At epoch nine batch 94, the warm state proposed 320 mixer and seven receiving edits in bank 0. The mixers alone lost 0.14643 fitting and 0.11437 separately. The full warm update lost both, while the cold state proposed nine edits and improved both. The full warm update changed 7.30% and 7.47% of final logical bits on the two batches, versus 0.43% and 0.35% for the cold update. The first-bank source signs agreed exactly on jointly nonzero samples in both states. This reproduces the early-mixer loss pattern under the higher threshold when that threshold is introduced late. The two high-commit windows were selected from the warm trajectory, so they characterize the observed failure without estimating how often it occurs. Paired late support replays (archive path `experiments/results/step125-late-support-replay.json.gz`)

The two other cold H4/B512 runs continued from their exact epoch-five states. Seed 43 reached 86.32% validation at epoch fourteen and 86.70% halfway through epoch fifteen, then declined to 66.56%. Full-training accuracy fell from 86.91% to 67.93% between epoch boundaries, while validation count CE rose from 0.957 to 1.134 and mean margin dropped from 6.06 to 3.15. First-bank mixer commitments went from 718 to 1,993 between those epochs. The sampled actual update at batch 81 gained 0.00061 fitting but lost 0.00335 separately. The terminal update harmed both (−0.00850 fitting and −0.02136 separate). Seed 44 fluctuated around its five-epoch accuracy. It finished at 79.33% train and 78.02% validation, with 1.119 and 1.129 count CE, respectively. The early H4 benefit therefore generalized across seeds, while long-run stability remained seed dependent.

| Circuit seed, cold H4 / B512 | Epoch 5 train / val | Epoch 10 train / val | Epoch 15 train / val | Training CPU through epoch 15 |
|---|---:|---:|---:|---:|
| 42 | 82.87% / 82.30% | 86.24% / 85.40% | 87.79% / 87.20% | 78.06 s |
| 43 | 83.47% / 83.02% | 85.58% / 85.04% | 67.93% / 66.56% | 75.94 s |
| 44 | 80.37% / 80.04% | 80.60% / 80.12% | 79.33% / 78.02% | 75.43 s |

Warm acceptance kept its six accepted transitions from epoch five and rejected every proposal in epochs six through fifteen. Across the eleven warm epochs it rejected 10.81 million bit opportunities, with distinct full rejected masks and no objective ties. By the final batch of epoch five, 3,077 of its 3,108 eligible entries had qualified before without an intervening commit. By the final batch of epoch fifteen, 10,884 of 10,885 had. Cold acceptance could discover some useful computation from initialization and then made zero executable edits after epoch one on all three seeds. Seeds 43 and 44 plateaued at 61.32% / 61.16% and 51.71% / 50.94% full train / validation, respectively. This verifies the distinction between preserving an established executable and learning a better one. In these runs a requirement that the complete proposal improve fitting CE left enough gain for some early accepted updates, then exposed the absence of a useful proposal as the edit sets grew.

For this width-128 composition, H4 from initialization is the clearest five-epoch improvement. It also produced the strongest individual continuation and still allowed a late decline on a confirmation seed. The evidence for incorrect isolated credit is strongest in the sequential control and weaker in the sampled reversible collapse. In reversible coupling, independent transfer failures appear before the deepest deterioration, destructive interactions occur within the first mixer, and functional displacement grows across blocks that preserve code cardinality. Receiver recomputation can recover some loss in the new context. It leaves within-mixer interference unresolved, and the alternating schedule does not beat its opportunity control. Retained evidence carries both useful and stale contributions. The study confirms that update eligibility and timing are causal controls for stability while leaving individual sources of the sharp decline incompletely isolated.

Long warm runs (archive path `experiments/results/step125-warm-continuation.json.gz`) · Long cold runs (archive path `experiments/results/step125-cold-continuation.json.gz`) · Smaller-batch continuation (archive path `experiments/results/step125-batch-continuation.json.gz`) · Support continuations by seed (archive path `experiments/results/step125-confirmation-continuation.json.gz`) · Acceptance seed confirmations (archive path `experiments/results/step125-confirmation-acceptance.json.gz`)

[Paired full-partition comparison](figures/step125-training-validation.png) · [Curves by examples, updates, and CPU for global settings](figures/step125-global-controls.png) · [Continuations](figures/step125-continuation.png) · [Five-epoch circuit-seed confirmations](figures/step125-confirmation.png) · [Fifteen-epoch H4 confirmations](figures/step125-support-continuation.png)

## Verification

The reference check compared each batch's family telemetry and all full epoch metrics, then compared the final exact executable, complete optimizer arrays and RNG with the Step 12.4 archive. An independent run of the earlier shallow trace reproduced all 2,150 eligible and committed fingerprints and their combined SHA-256, `014d0bd24b2d5613a4049a023ca8f08afcc74d60a5d8a95d51b61c04aac5d2cf`. Focused tests cover immutable replay, exhaustive family partitioning, read-only before/after evaluation, exact near-tie objective sign, rejection with retained moments, observations once per family with two traces, alternating phase checkpoint recovery, failure before atomic publication, and both finite-step orders. Replaying actual proposals on the warm state verified the first-step masks and matched branch effects. The resumed cold controls preserve optimizer state and continue from the next epoch and the same fixed order.

## Reproduction

From the repository root with the cached MNIST files present, use `--data-dir` if they live outside the default data location. The tag `step125-research` contains the implementation, prior comparisons, and recorded outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d /tmp/lcl-step125.XXXXXX)
archive=experiments/results
python -m experiments.step125_capture \
  --snapshots "$work/collapse" --checkpoints-dir "$work/reference-checkpoints" \
  --models-dir "$work/reference-models" --output "$work/collapse.json.gz"
python -m experiments.step125_chronology --manifest "$work/collapse.json.gz" \
  --output "$work/chronology.json.gz"

python -m experiments.step125_replay \
  --case coupling-peak "$work/collapse/epoch4.npz" 5 1 \
  --case coupling-e5-b055 "$work/collapse/e5-b054.npz" 5 55 \
  --case coupling-e5-b082 "$work/collapse/e5-b081.npz" 5 82 --output "$work/replay.json.gz"
python -m experiments.step125_drift \
  --case epoch4 "$work/collapse/epoch4.npz" 5 1 \
  --case e5-b054 "$work/collapse/e5-b054.npz" 5 55 --output "$work/drift.json.gz"

run125() {
  output=$1
  shift
  python -m experiments.step125_learning --checkpoints-dir "$work/$output-states" \
    --models-dir "$work/$output-programs" --output "$work/$output.json.gz" "$@"
}
run125 global --epochs 5 --condition coupling-h4-b512 --condition coupling-h8-b512 \
  --condition coupling-h2-b128 --condition coupling-h4-b128
run125 xor --epochs 5 --condition xor-h4-b512
run125 warm --epochs 5 --fork "$work/collapse/epoch4.npz" \
  --condition warm-frozen --condition warm-h4 --condition warm-acceptance \
  --condition warm-alternating --condition warm-synchronous-half --condition warm-substeps
run125 warm-long --epochs 15 --fork "$work/collapse/epoch4.npz" \
  --condition warm-h4 --condition warm-acceptance
run125 cold-long --epochs 15 --condition coupling-h4-b512 --condition cold-acceptance
run125 small-batch-long --epochs 10 --condition coupling-h4-b128
run125 support-seeds --epochs 5 --condition coupling-h4-b512 --seed 43 --seed 44
run125 support-seeds --resume --epochs 15 --condition coupling-h4-b512 --seed 43 --seed 44
run125 acceptance-seeds --epochs 5 --condition cold-acceptance --seed 43 --seed 44

python -m experiments.step125_policy_replay --output "$work/policy-replay.json.gz"
python -m experiments.step125_late_support --results "$archive" \
  --checkpoints-dir "$work/late-states" --output "$work/late-support-replay.json.gz"

python -m experiments.step123_trace --output "$work/reference-fingerprints.json.gz"
python -m unittest discover -s tests
python -m experiments.step125_figures --results "$archive" --figures "$work/figures" \
  --output "$work/curves.json.gz"
```

The two frozen archives list every case's checkpoint, epoch, fitting batch, independently paired batch, and data-order SHA-256. To repeat the archived panels exactly using the versioned checkpoints, pass their case records back to the corresponding runners.

```sh
python - "$work" <<'PY'
import gzip
import json
from pathlib import Path
import subprocess
import sys

for assay, batch in (("replay", "fitting_batch"), ("drift", "batch")):
    with gzip.open(f"experiments/results/step125-{assay}.json.gz", "rt") as file:
        records = json.load(file)["cases"]
    output = Path(sys.argv[1]) / f"{assay}-full.json.gz"
    args = [sys.executable, "-m", f"experiments.step125_{assay}", "--output", str(output)]
    for row in records:
        args.extend(("--case", row["label"], row["checkpoint"], str(row["epoch"]), str(row[batch])))
    subprocess.run(args, check=True)
PY
```

Executable programs (archive path `experiments/results/step125-models/README.md`) · Checkpoint inventories (archive path `experiments/results/step125-checkpoints/README.md`) · Learning curve data (archive path `experiments/results/step125-curves.json.gz`)
