# Step 12.7 — Behavior-Centric Learning and Computational Refinability

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Step 12.6 separated the existence of fine useful edits from their successful collective execution. Step 12.7 studies the receiver and its output votes as a unit of adaptation. The experiments use the same single hidden bank, point-basis lookup tables, add-one count probabilities, deterministic magnitude learner, and fixed synthetic domains. The existing learner and decoded executable format remain the reference.

The planned budget for a new run was 100 complete-domain-equivalent passes (6,400 examples), with selected continuations to 300 when needed. A warm run's pass count is measured from its fork. The primary triangle is seed 43 at width 64; the teacher is seed 42, mostly width 32. The widths 8–128 and Step 12.6 checkpoints support the frozen comparisons. The primary optimization experiments observe the whole domain. The selected observation comparisons use the fixed shuffled and withheld schedules from Step 12.6.

## A. Behavioral algebra and recurrent learning

### What composes exactly

A module consists of one receiver's mixer, receiving table, and all its outgoing unary votes. Its score vector on an example is \(\mathbf f_i(x)=(U^{\rm out}_{ci}(h_i(x)))_c\). Neither its input nor the evaluation of its outgoing votes depends on the implementation of any other module. Summing votes gives \(\mathbf S=\sum_i\mathbf f_i\). If a set of distinct modules is replaced, the result is \(\Delta\mathbf S=\sum_i(\mathbf f_i'-\mathbf f_i)\). Within a module, editing the mixer can change the receiving address and the head address. The complete module displacement must include those transitions. Between modules, additive scores still feed a shared normalized objective.

For hard target \(y\), use smoothed scores \(a_y=S_y+1\) and \(N=\sum_cS_c+C\). The probability difference is
\[
p'_y-p_y=\frac{\Delta S_y-p_y\Delta N}{N+\Delta N}.
\]
The exact sign is the sign of the integer \(N\Delta S_y-a_y\Delta N\). The denominator is positive for every valid model. The numerator is additive across disjoint module replacements when computed from the same baseline. If each module has nonnegative numerator on **every** fitting example, the union is nonharmful there. A positive numerator on any example gives a strict mean CE improvement. This sufficient condition is stronger than a positive mean gain for each replacement. Replacing one set can lower a correct-class probability for some examples while improving its mean loss, and other modules can reinforce the losses.

For binary soft target \(t\), write \(p=(S_1+1)/N\). When \(p<t\), ensuring \(p\le p'\le t\) requires
\(\Delta S_1-p\Delta N\ge0\) and \(\Delta S_1-t\Delta N\le(t-p)N\).
When \(p>t\), ensuring \(t\le p'\le p\) reverses both inequalities. The binary CE derivative with respect to \(p\) is \((p-t)/(p(1-p))\); the interval test guarantees no increase. A target crossing still requires checking the actual objective gain. Its size, baseline distance, and direction all matter. Many individually favorable corrections can point toward the same target and jointly cross it, even when they come from distinct modules with exactly additive score effects.

With all other modules and the outgoing table held fixed, the exact wish \(q_i=L(h_i=0)-L(h_i=1)\) is independent of the current hidden implementation. For any replacement the isolated gain is \(q_i(F_i'-F_i)\) per example. This holds for multi-bit changes to the mixer and receiver that preserve the same fixed output table. If the outgoing table also changes, its effect belongs in the complete module vote displacement.

### The oscillation is largely a cross-module interaction

Reconstruction from initialization matched all 300 archived commitment masks and full-domain metrics from Step 12.6. The pass-100 and pass-300 models and optimizer arrays matched exactly. On the first continuation update from pass 100, all 53 selected bits were individually useful. They touched 29 modules, with multiple edits in 14. The sum of bit gains was +0.04600 nats. Executing the complete within-module edits in isolation reduced the sum to +0.04290. Executing all those modules together lost 0.01314 nats. The internal interaction was −0.00310 and the cross-module interaction −0.05604. After pass 300, the internal term was only −0.000105, while the cross-module term was −0.05451.

At pass 101, 50 of 64 predicted probabilities crossed their targets and 31 crossings increased loss. Of those 31, 25 had no isolated module cross the target. The overshoots contributed 0.01280 of the 0.02246 nats of average per-example harm. Seven additional examples moved away and lost value. At pass 301 there were again 50 crossings, including 28 harmful crossings of which 23 had no isolated crossing. Overshoot explains much of the harm and coexists with corrections in the wrong direction. The next-step correction vectors nearly negated the previous correction (cosine between −0.99998 and −1), and the first opposing step after pass 100 reversed all 53 prior edits and added one new edit. The executable returned to its pass-300 state at passes 304 and 308. The complete optimizer fingerprints differed on each return. Fresh observations continued to change the history during those executable recurrences. In the corresponding eight-update windows of the archived \(H=4\) runs, the executable held still as its evidence accumulated.

Exact recurrence, overshoot, and count-matched replays (archive path `experiments/results/step127-recurrence.json.gz`)

## B. Strict descent and historical accessibility

Serial supported adaptation obtains one batch of ordinary evidence for every family and chooses the supported bit with the greatest strictly positive exact fitting gain. It resets that bit's history and retains the new observations for all other entries. Exact elementary descent evaluates every available singleton without consulting history. Each accepted oracle transition reduces the fixed objective strictly. A finite executable cannot recur under a strictly decreasing objective, so the process must terminate at a one-bit local minimum if allowed to run to completion. This argument also applies to accepted serial transitions on a fixed objective. Serial can wait for support instead of stopping at a minimum.

The module rule selects one beneficial supported entry per owning receiver, including its output entries, with ties resolved by stable address order. Equal displacement candidates can share a representative because the rule selects at most one within each module. The selected score displacements compose exactly. The complete transition is accepted only for strict fitting gain, and otherwise the best individual representative is used. This avoids repeated rejection when a beneficial supported representative exists. Any accepted move strictly decreases the measured exhaustive objective. Across different fitting minibatches, their objectives change and the same proof does not give full-domain descent or preservation. A useful bit can still be inaccessible for a finite time. If the executable is fixed, all examples repeat, and a bit has persistent positive exact current evidence with nonzero finite squared moment, its self-normalized support eventually exceeds any finite threshold. This allows a supported beneficial proposal in that unchanged context. It does not establish a fixed time horizon, a global optimum, or useful complementary moves from an elementary local minimum.

### Common triangle and teacher forks

The triangle's relaxed lower bound on count CE is 0.4981188, calculated in Step 12.6 from independent scores at each thermometer code. It is an objective floor for any width-64 executable and the encoding itself already limits RMSE to about 0.03549. The controls start from the exact \(H=2\) execution that was oscillating. Serial and module composition inherit its moments. The oracle ignores them.

| Triangle seed 43, fork at pass 100 | New passes | CE | RMSE | Accepted edits | Explicit candidate CE evaluations |
|---|---:|---:|---:|---:|---:|
| Simultaneous \(H=2\) | 100 | 0.509957 | 0.07659 | 5,179 | 0 |
| Serial supported \(H=2\) | 100 | 0.498580 | 0.03655 | 19 | 771 |
| Module composition \(H=2\) | 100 | 0.498328 | 0.03601 | 92 | 169 |
| Exact elementary descent | 34 | 0.498182 | 0.03562 | 33 | 108,800 |
| Simultaneous \(H=4\), from its own trained pass-100 state | 100 | 0.498912 | 0.03722 | 2 | 0 |

The unmodified \(H=2\) continuation matched the archived next 100 masks and metrics, with 50 harmful updates, 55 returns following edits, and 5,092 consecutive bit reversals. Both strict statistical controls had zero harmful updates and zero executable returns. The oracle ended after certifying that no singleton improved the current program, about 0.000064 nats above the relaxed floor. It demonstrates a practical elementary path without requiring complementary moves to escape this recurrence. Explicit evaluation is a much larger computational cost than normal training. Its 108,800 candidate objectives represent 6,963,200 fitting-example objective evaluations. Candidate scores were calculated from exact integer displacements, without that many full forward calls. Training CPU for the 100-pass simultaneous, serial, and module arms was about 0.3 seconds each on the measured worker, and about 1.9 seconds for the early-terminating oracle, excluding protocol replays and checkpoint I/O. The raw archive separates scored candidates, complete forwards, diagnostic computations, wall time, and RSS.

From the later pass-300 state, 300 further serial passes reached 0.498467 after 29 edits and then held. Before its last update there were 71 beneficial singleton directions in the exhaustive assay and none eligible. Module composition from the same state reached 0.498344 after 95 edits. At its final probe 107 singleton moves were still beneficial, with best gain only 0.000082 and none eligible. This is finite-budget history gating after near-floor refinement. From the mature width-32 teacher fork, simultaneous, serial and module composition all reached 98.44% full accuracy and CE 0.32030, while the oracle reached the same accuracy at CE 0.28067. Historical accessibility can also limit count calibration after classification behavior largely stabilizes.

Accessibility trajectories (historical path `experiments/results/step127-access.json.gz`) · Long serial continuation (archive path `experiments/results/step127-serial-continuation.json.gz`)

## C. When a correction is a statistical unit

Grouping equal hidden displacement vectors within one receiver gives exact isolated equivalence relative to that executable. Equal integer score displacements give the analogous output-level statement, including across modules. Observed-only equality can merge corrections that disagree on withheld inputs. Equal behavior also need not survive a joint edit, because two different mixer realizations can change which count and output addresses a second edit reaches.

For shared wish history \(R_i=\sum_x q_i\) and \(V_i=\sum_x q_i^2\) indexed by the encoded input, reconstruction uses \(M_r=\sum_xR_i(x)r(x)\) and \(Q_r=\sum_xV_i(x)r(x)^2\). When several supervised observations share a code, the accumulation squares each wish before grouping. The identity is exact for any fixed correction vector across a compatible observation window. In particular, if the whole hidden module is unchanged since a shared reset, the correction vector for an entry is the same at every observed code over that window. Changes to other modules can vary the wishes while leaving this identity intact. A change to the receiver's own implementation can change the correction vector. An ordinary bit can then have seen evidence for a different historical correction, or have been reset at a different time from an equivalent bit. Retrospective reconstruction using its current correction vector need not equal its ordinary accumulated moments. For example, an old observation with wish +1 contributes zero to a then-silent entry and contributes +1 if the current correction flips the feature up on that code. Its corresponding squared contribution also changes from zero to one under retrospective reconstruction.

The experimental hybrid resets the receiver wish history for an accepted change to its module, including an output edit, and retains independent ordinary output-bit histories. The matching parameter control resets the hidden mixer and receiving histories of the same touched receivers. Both start from fresh histories at the mature forks. The original retained-history learner and the ordinary fresh per-entry learner provide separate contrasts. Withheld examples, optimizer continuation, and terminal guarantees are measured at the exact data schedules given in the archives.

### Equivalence depends on the executable and what was observed

At the recurrent triangle pass-100 checkpoint, 53 supported bits expressed 49 distinct nonzero score displacements. The hidden candidates corresponded to 17 nonzero within-receiver feature classes. This is enough duplication to change particular proposals, but exact duplication alone cannot account for the large aggregate overshoot. Two same-receiver candidates, mixer bit 416 and receiving bit 215, had the same full-domain hidden displacement and the same gain of about 0.000687. Their joint gain was 0.001331. Applying a different receiving edit first split the formerly equivalent outputs on eight patterns, and their conditional gains became 0.000769 and 0.000687. At another checkpoint, an equivalent mixer/receiving pair from the incomplete teacher gained 0.006960 with one edit or both. Combining that pair merely repeated the correction. The early incomplete teacher had five feature classes and nine score classes whose observed equality split on the withheld domain. Three observed-inactive entries were active elsewhere.

The paired frozen history assay reconstructs behavioral wishes along the **same** actual ordinary trajectory, with shared fresh starts. It evaluates shadow histories with the proposed receiver reset and with no resets, alongside ordinary independent moments. On the mature teacher fork's pass 20, ordinary history selected none, whereas the shadow reset history selected one edit with +0.00348 current exact gain. On the triangle from fresh history, the first fitting batch gave all three histories the same 333 supported entries and the same harmful −1.51852 full proposal. By pass two their sets and joint gains differed. On the incomplete teacher's second probed pass, ordinary history selected nine entries with a fitting gain of +0.00853 and a disjoint gain of −0.00660. The reset behavioral history chose eight with a near-zero fitting effect and a disjoint loss of 0.01737. These are read-only differences in accessibility and transfer when the actual individual reset scopes are unequal.

The sustained module-level comparison isolated representation from reset scope. At both mature forks the receiver-reset parameter and the behavioral variants gave exactly the same committed mask and executable on every one of 100 updates. On triangle their CE was 0.498346 after 24 edits versus 0.498365 after 23 for fresh independent history. On teacher the matched variants reached CE 0.315854 and 96.88% accuracy after 14 edits. Independent history reached higher accuracy of 98.44% at CE 0.320292 after nine edits. The matched variants' equality is predicted by the common-history identity. The computational representation changed memory use and cost without creating new supported directions in these runs. Behavioral arrays used 19,184 bytes on the 16-code width-64 triangle, compared with 32,000 for per-entry moments. The 64-pattern width-32 teacher took 34,432 instead of 7,360 bytes. Reconstructing the wishes and moment sums for all current hidden masks also increased measured CPU from about 0.38 to 0.99 seconds in the triangle comparison.

Frozen equivalence and modularity (archive path `experiments/results/step127-geometry.json.gz`) · Paired history assay (archive path `experiments/results/step127-history-assay.json.gz`) · Sustained history controls (archive path `experiments/results/step127-memory.json.gz`) · [Memory trajectories](figures/step127-memory.png)

## D. Composing module corrections

At recurrent passes 101 and 301, one best supported edit per module would have gained +0.00275 and +0.00723, respectively. A uniform random subset of the same size gained on every one of 24 draws in each of those two windows, averaging +0.00559 and +0.00996. Fewer simultaneous changes explain a substantial improvement at the harmful phases. In the two observed compensating phases, 102 and 302, the module choices gained +0.02358 and +0.01919. Those exceeded the maximum of the corresponding matched random draws (+0.02244 and +0.01915). The benefits of structured selection depended on the phase. The random subsets were replayed on frozen executables for diagnosis.

Module composition's full objective check and fallback allowed stable refinement. The pass-100 triangle branch still reversed the same bit on consecutive steps 45 times during 12 committing updates, even though its complete executable never recurred. Reversing a bit as part of a new useful module transition differs from returning to a previous program. The single fallback in that retained-history run preserved a useful update when the representatives' union would have been harmful. From the same fork with fresh histories, the candidate pool was much larger and the independent-history module rule used 17 fallbacks in 100 passes. Increasing the pool does not by itself make its members compatible.

From teacher initialization on seed 42 at width 32, the module run reached 96.88% after 100 passes and CE 0.32350. Simultaneous reached 93.75% and CE 0.33463, and serial reached 89.06% and CE 0.37244. At 300 passes, the module arm had the lowest CE among the three statistical controls at 0.30203 with 96.88% accuracy and 123 edits. Simultaneous reached higher accuracy, 98.44%, with CE 0.31713 and 160 edits. Serial reached 95.31% and CE 0.31769 with 97 edits. The oracle terminated after 103 edits and one terminal check, at 98.44% and CE 0.28208. The 300-pass module trajectory evaluated 173 candidates and took about 0.77 seconds of training CPU. Serial evaluated 2,623 candidates and took about 0.80 seconds. Serial waited longer and reconsidered changes deferred by its global single-edit limit.

At width 64 on teacher seed 43 the module adaptation finished 100 passes at 98.44% and CE 0.25631, compared with 95.31% and CE 0.26844 for simultaneous. On the width-128 seed-44 triangle fork, simultaneous took 2,332 edits with 20 harmful updates. Module composition used 49 edits and zero harmful updates. Their final RMSE was the same to five decimals (0.03570) and their CE differed by under 0.000003. This is a measured stability and turnover advantage, with essentially the same endpoint.

Transfer was mixed under limited observation. At B16, teacher module accuracy was 87.50% versus 89.06% simultaneous. In the incomplete split it gained on observed accuracy (93.75% versus 87.50%) and ended lower on withheld accuracy (53.13% versus 56.25%), even though withheld CE improved from 0.77658 to 0.75583. There were 24 fitting improvements accompanied by withheld CE harm for module composition and 19 for simultaneous. The shuffled warm triangle escaped the strong oscillation under both methods and reached similar RMSE (0.03614 for each rounded). A fitting gain certificate cannot certify withheld-example gains.

The frozen modularity samples explain why structural independence does not guarantee independent refinement. In the oscillating triangle state, the useful best representatives of 63 different modules had pairwise score cosine averaging +0.579. Their full union lost 0.15136 nats despite +0.10258 in summed gains. The stable \(H=4\) triangle state's representatives averaged +0.079. At teacher width 32, modules with a useful singleton fell from 31 to 20 to 11 after passes 1, 20, and 100. The score effects often cover many of the same input patterns. The archive also records active readout tables, localized effect sizes, cross-module loss curvature, and exact conditional contributions. A class vote traveling through one module does not make its effect independent of the other votes or their current class mass.

[Core learning curves](figures/step127-learning.png) · Module comparisons (historical path `experiments/results/step127-modules.json.gz`) · Long continuations (historical path `experiments/results/step127-module-continuation.json.gz`) · Seed and width confirmations (archive path `experiments/results/step127-confirm.json.gz`) · Observation controls (archive path `experiments/results/step127-observation.json.gz`) · [Observation curves](figures/step127-observation.png)

## E. Effective capacity and neutral refactoring

For a given receiver let \(b=\sum_jU_{ij}(0)\) and \(w_j=U_{ij}(1)-U_{ij}(0)\). Then \(s=b+\mathbf w^\mathsf{T}x\) and \(\operatorname{Var}(s)=\mathbf w^\mathsf{T}\Sigma_x\mathbf w\) exactly. Under independent Boolean inputs, \(\operatorname{Var}(s)\le n/4\). Chebyshev's inequality puts at least \(1-\varepsilon\) of the count distribution inside a band of \(O(\sqrt n)\) integer addresses around its mean for fixed \(\varepsilon\). This is a high-probability occupancy bound under the independence assumption. Learned thermometer features are correlated. The oscillating triangle at width 64 after pass 300 had mean count variance 3.902 across receivers, versus 1.398 if off-diagonal covariance were omitted.

For a particular input with count \(s\), each input addresses a distinct mixer bit. Exactly \(s\) such bits can be toggled downward and \(n-s\) upward. Therefore the complete per-input address interval after at most \(r\) distinct bit toggles is \([\max(0,s-r),\min(n,s+r)]\). The assay verifies the interval against enumerated singleton and two-bit mixer changes and takes the union over inputs. Reaching each address somewhere on an input uses possibly different toggles. The union makes no claim that one edit set reaches every address simultaneously. The diagnostic also evaluates the resulting functional directions and gains.

| Frozen state | Nominal count addresses | Occupied | Entropy-effective | Addresses with nonzero fitting evidence | Reachable at radius 1 / 2 | Distinct beneficial mixer corrections at radius 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher, width 128, seed 42, pass 300 | 7 | 3.96 | 3.40 | 2.64 | 5.40 / 6.29 | 0.09 / 0.66 |
| Recurrent triangle, width 64, seed 43, pass 300 | 16 | 6.56 | 5.73 | 6.14 | 8.39 / 10.05 | 3.38 / 28.72 |
| Stable \(H=4\) triangle, same width, seed and pass | 16 | 5.02 | 4.28 | 4.94 | 6.89 / 8.70 | 0.55 / 3.33 |

Entries in the table are means per receiver. Dense reachability can coexist with almost no useful moves at a well-specialized state. The coverage of currently unvisited but one- and two-step-reachable receiving addresses is available for all 36 measured states.

The refactoring experiment selected just one neutral receiving-table change. Its prespecified search compared the exact singleton frontiers at mean TV caps 0.001, 0.003, and 0.01 with the same parameter identities in each comparison. The first five mature teacher and triangle states had no favorable one-bit neutral change under these criteria. An expanded fixed pass-100 panel selected the width-16 triangle, seed 44. Flipping receiving entry 50 (receiver 3, address 2) preserved every hidden bit and all scores on the fixed domain. At TV at most 0.003 it raised the best singleton gain from 0.00000757 to 0.00048165 nats. Mixer entry 94 went from silent to useful at TV 0.002247, was supported on the first fresh pass, and immediately reduced CE from 0.505262 to 0.504780. The random neutral change was matched on reachability radius and active readout status.

In the fixed six-coordinate cube excluding the refactor bit, strict reachable states grew from one to six and neutral edges fell from 96 to 46. The same best regional gain of 0.001591 was reachable at lower preservation TV (0.001089 versus 0.001906). The explicit two-bit witness is the neutral receiving edit followed by the newly useful mixer edit. The change in finite-intervention behavior at the same mixer address establishes a changed optimization neighborhood.

After the one-time edit, all three arms continued ordinary \(H=2\) from fresh histories. Original and random-neutral had identical commitments and behavior, finishing 300 passes at 0.498916 CE, 0.03850 RMSE, and 41 edits. The selected arm took 45 edits and finished at 0.499163 CE and 0.03930 RMSE. The selected arm improved more in the pre-fixed worst-error quarter (+0.02759 versus +0.02508 nats) and lost more in the preservation complement (−0.00106 versus +0.00010). The refactor improved immediate accessibility and shifted the subsequent learning path. The oracle-selected edit did not improve long-run full-domain loss in this comparison.

Exercised and adaptive capacity (archive path `experiments/results/step127-capacity.json.gz`) · Refactoring search and continuations (archive path `experiments/results/step127-refactor.json.gz`) · [Refactoring figure](figures/step127-refactor.png)

## F. Repair and maintainability

The planted mixer, receiving and output defects and the changed specification use exactly the starting and constructive programs from Step 12.6. Each method observes both repair and preservation examples. The CE objective and support settings are the same. The only changes are which supported edits execute together and, in two selected cases, which histories reset. Repair is measured on \(R\). Probability displacement, new errors and maximum loss regression are measured on \(K\). The archive records domain-mean positive gains and harms separately.

The mixer and output defects required one edit and the three methods recovered the exact teacher. For the receiving defect, all methods restored all repair-region labels on the first update. Serial and module composition committed only the constructive bit, with preservation TV 0.05185. Simultaneous also committed a second edit and displaced probabilities on \(K\) by 0.11852 before eventually returning to the exact teacher at update 20. Module adaptation can remove that unnecessary intermediate disturbance.

| Case and method | Final full CE | Repair-region gain | Preservation TV | New errors on preserved patterns | Total edits |
|---|---:|---:|---:|---:|---:|
| Changed specification, constructive bit | 0.47487 | 0.40547 | 0.05185 | 0 | 1 |
| Changed specification, all learning variants | 0.46660 | 0.50697 | 0.09907 | 16 | 3 |
| Learned defect, simultaneous | 0.23750 | 0.42567 | 0.07766 | 1 | 63 |
| Learned defect, serial | 0.23844 | 0.42567 | 0.07495 | 1 | 30 |
| Learned defect, module with independent histories | 0.23646 | 0.42567 | 0.07810 | 1 | 32 |
| Learned defect, receiver-wide reset with either memory | 0.22552 | 0.42567 | 0.08565 | 0 | 39 |

For the changed specification, every learner discovered the same three-edit alternative and repaired all ten region patterns by update three. None committed the known receiving edit. The actual terminal proposal improved CE more than the exact constructive option and introduced 16 errors outside the changed specification. Mean positive gain and mean harm were 0.12362 and 0.08796 for the learned alternative, versus 0.07684 and 0.04945 for the constructive edit. The loss itself preferred the less preserving solution. The serial control's descent certificate and the availability of the constructive bit rule out attributing this outcome solely to destructive simultaneous updates.

The learned receiving defect was behaviorally repaired by update two in every arm. The two receiver-reset variants used fewer edits than simultaneous and finished without the additional classification error. They still displaced more predictions in the preservation region. Their effect was exactly reproduced by parameter memory with the same reset scope. On the changed-specification case, a separate frozen replay of the best CE-guided representatives of two distinct modules produced +0.60684 repair gain with ten preserved mistakes. Exact score composition can yield the wrong program for a preservation-oriented objective.

Repair trajectories and metrics (archive path `experiments/results/step127-repair.json.gz`) · [Repair versus preservation figure](figures/step127-repair.png)

## G. Theoretical synthesis

Finer discrete resolution creates small realizations of useful changes. The triangle already had enough such moves to reach almost the entire encoding-limited objective improvement through elementary descent. Its recurrent failure was primarily selection and composition, especially cross-module aggregation of individually conservative target corrections. Statistical history was a distinct bottleneck during later refinement and on the mature teacher. Exact isolated equivalence held in a fixed context and sometimes disappeared after a third edit. Behavior-level accumulation recovered the same decisions as a parameter representation under the same receiver history, so the measured differences attributable to that intervention were changes in reset scope and in computation and storage costs.

Module-level exact evaluation is effective as a small constructive control. It reduced destructive turnover and reached good objectives with fewer scored candidates than the oracle and, on the initialized teacher, fewer than serial. Its benefit was conditional on the observed objective. There remained bit reversals, a gap in accessible late edits, and examples whose generalization or previously correct behavior worsened. Some counterfactual reductions in count alone were as effective as or better than the structured rule on a single harmful step.

Effective LUT capacity includes currently used addresses, dormant but reachable addresses, and the independent beneficial corrections they make available. The one-off refactor proves that two currently identical programs can have different next-step or subcube behavior. This experiment observed both immediate benefit and a worse aggregate endpoint. A more maintainable program would have to expose corrections that remain accessible as history develops, compose reliably with other modules, and preserve useful regions under the chosen objective. These properties are measured separately here. The experiments establish neither a universal parameter-free learner nor an automatic refactoring policy.

## H. Reproduction and verification

The Step 12.6 task definitions and teachers (archive path `experiments/results/step126-tasks/README.md`), original optimizer checkpoints, and repair programs (historical path `experiments/results/step126-repairs/README.md`) supply the complete specified domains and source programs. The Step 12.7 checkpoint inventory (historical path `experiments/results/step127-checkpoints/README.md`) contains ordinary decoded LCL executables and continuation NPZs. Plans, masks, behavioral-memory arrays, support counters, functional trajectories and intervention neighborhoods are retained in the linked archives.

Correctness checks cover exact module recomposition against packed execution, exhaustive small hard-label compatibility and soft-target interval comparisons, exact isolated behavioral wishes, shared-history reconstruction and context counterexamples, per-code squaring before aggregation, strict acceptance and fallback, immutable diagnostics, neutral address reachability, constructive repair, and bitwise behavior-memory continuation. The baseline reproduced all 300 Step 12.6 updates and the exact pass-100 and pass-300 optimizer states. For floating-point soft-target comparisons the routines use stable count probability ratios and stronger precision near zero. The strict-descent argument assumes correct gain signs.

The command sequence below regenerated all thirteen archives. Measurements and decisions agreed after excluding runtime, file paths, and optional equivalence-witness metadata. All 58 learning endpoints matched bitwise in their executable and optimizer state. The three independent refactoring continuations also reproduced all 900 scientific update records. All 135 tests passed.

Reproduce the sequence from the repository root. These commands read the archived synthetic sources and write new artifacts in a scratch directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d /tmp/lcl-step127.XXXXXX)
python -m experiments.step127_behavior --panel recurrence --reference-checkpoints "$work/reference" \
  --output "$work/step127-recurrence.json.gz"
python -m experiments.step127_behavior --panel geometry --output "$work/step127-geometry.json.gz"

learn127() {
  local panel=$1
  shift
  python -m experiments.step127_learning --panel "$panel" --checkpoints-dir "$work/learning" \
    --output "$work/step127-$panel.json.gz" "$@"
}
learn127 access
learn127 modules
learn127 memory
python -m experiments.step127_memory --output "$work/step127-history-assay.json.gz"

python -m experiments.step127_refactor --panel both --passes 100 --dest "$work/refactor" \
  --capacity-output "$work/step127-capacity.json.gz" --output "$work/step127-refactor.json.gz"
python -m experiments.step127_refactor --panel refactor --passes 300 --resume --dest "$work/refactor" \
  --output "$work/step127-refactor.json.gz"

learn127 repair
learn127 confirm
learn127 observation
mkdir -p "$work/continuation"
for name in teacher-init-simultaneous-parameter-h2-full teacher-init-serial-parameter-h2-full \
  teacher-init-module-parameter-h2-full teacher-init-oracle-parameter-h2-full \
  triangle-e300-module-parameter-h2-full-retained triangle-e300-serial-parameter-h2-full-retained
do
  cp "$work/learning/$name-e100.npz" "$work/continuation/"
done
python -m experiments.step127_learning --panel modules --resume --exposures 300 \
  --case teacher-init-simultaneous-parameter-h2-full --case teacher-init-serial-parameter-h2-full \
  --case teacher-init-module-parameter-h2-full --case teacher-init-oracle-parameter-h2-full \
  --case triangle-e300-module-parameter-h2-full-retained --checkpoints-dir "$work/continuation" \
  --output "$work/step127-module-continuation.json.gz"
python -m experiments.step127_learning --panel access --resume --exposures 300 \
  --case triangle-e300-serial-parameter-h2-full-retained --checkpoints-dir "$work/continuation" \
  --output "$work/step127-serial-continuation.json.gz"

python -m experiments.step127_figures --results "$work" --figures "$work/figures"
python -m experiments.step127_refactor_figures --capacity "$work/step127-capacity.json.gz" \
  --refactor "$work/step127-refactor.json.gz" --output "$work/figures/step127-refactor.png"
python -m unittest discover -s tests
```

The archived implementation and results are under `step127-research`. [Experiment inventory](../../experiments/results/README.md) · [Figures](figures/README.md)
