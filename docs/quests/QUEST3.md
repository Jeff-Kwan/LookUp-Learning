# Quest 3 — Exploring Lookup–Count–Lookup

Quest 3 starts at Step 12.2 with Lookup–Count–Lookup (LCL) as the established architecture. It follows the investigations into LCL's learning rules, programmable representations, scaling, and composition through the first Unified Deep LCL proposal. [Quest 2 traces the discovery and consolidation of LCL](QUEST2.md).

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

## Step 12.5 — Distinguish useful local edits from useful collective learning

Step 12.4 left a puzzle. Reversible coupling could produce useful class structure and preserve the cardinality of its state while deep training still deteriorated. We reconstructed the successful seed-42 model through epoch four, saved its exact executable and statistical moments, and followed the collapse inside the next epoch. Full-training accuracy fell with validation. Class margins narrowed and count CE rose. First-bank source-credit signs still agreed with exact interventions. During the acute decline, the first-bank mixer installed hundreds of edits per update, displacing more computation as the effects propagated through depth.

The frozen probes separated three meanings of useful evidence. The approximate wish for an individual signal could agree with exact forcing. An isolated executable flip could improve the complete classifier on the fitting batch. The complete set of such flips could still damage fitting or fail to transfer to disjoint training examples. Before the steepest decline, a full update helped fitting while harming separate examples. Other full updates harmed both, and removing the first bank removed both harms in two sampled windows. Exact same-mask counterfactuals showed how positive individual gains could cancel or reverse when installed together. Independent-example effects also revealed useful edits held back by retained negative evidence, alongside old support that remained useful. Evidence age was insufficient to decide which was which.

We then changed the learning dynamics from the same healthy executable. A full provisional forward pass that required a strict decrease on the fitting minibatch preserved the existing solution and made six small improvements in epoch five. It accepted nothing later. From initialization the same policy learned for one epoch and then stalled on all three seeds. Alternating mixer and receiver commitments also deteriorated, as did the matched opportunity control. Recomputing receiver and head evidence after installing the actual mixer proposal helped these families on each sampled second substep, but did not offset the largest first-step losses. The finite-step identity explained realized receiver changes in both orders. Its attributions diverged from exact effects of removing individual edits from a collective proposal.

The strongest sustained change used the original learning algorithm with global support four from initialization. Five-epoch validation at batch 512 improved on all three circuit seeds. The seed-42 continuation reached 87.79% full-training and 87.20% validation at epoch fifteen, compared with 50.97% and 51.66% with support two. The longer confirmations put a limit on that result. Seed 43 reached 86.32% validation in epoch fourteen and fell to 66.56% in epoch fifteen. Seed 44 finished at 78.02%. Applying support four after the healthy checkpoint also helped for several epochs before the program deteriorated and partially recovered. How the program and history formed mattered. We retain the shallow statistical learner as the stable reference and use the from-initialization support-four coupling run as the deep reference for studying collective updates. The evidence identifies several ways that accurate local credit can fail without establishing a single cause or a general acceptance rule.

[Step 12.5 report](../reports/step12-5-collective-learning-stability.md)

## Step 12.6 — Separate functional resolution from learning stability

The reversible results left a question about discrete learning itself. Can a program refine useful behavior with small edits once it has specialized? We returned to a single hidden bank and used exhaustive synthetic domains. This made the existing local wishes exact finite differences of the complete objective, including for numerical examples represented by soft target probabilities. We could then separate a Jacobian of hidden bits from those of scores, predictions, and loss. Additive score changes can still have a nonzero loss Hessian through count normalization. Pairwise differences improved local predictions in most of the exactly enumerated subcubes. They still missed higher-order effects, and the exact subcubes contained improving states that required crossing a loss barrier.

Width improved the fineness of available changes. At the same 90.625% teacher accuracy, the width-128 student's mean single-edit predictive movement was about one fourteenth of the width-eight student's. Many more of its available edits made small improvements. Its exact probability rank was still 64, and the continuous tasks capped it at the sixteen encoding levels. Exact duplication held score directions fixed while making each copy's edits finer as total votes increased. In the random duplicate program, the solitary gains added up to more as width increased, while the actual proposal became destructive. This clarified how the conditions for fine functional resolution differ from the conditions for stable learning.

Specialization changed both the available edits and the statistics deciding which ones could commit. The wide teacher lost much of its initial vote mass, individual effects grew on average, and the number of beneficial fine edits dropped. The late triangle program still had 225 beneficial edits below a mean TV of 0.001, but its history and support rule installed none at that checkpoint. Elsewhere, exact exhaustive observation produced a repeatable cycle of destructive changes on the width-64 triangle. All 53 selected edits in one step helped individually and harmed the objective when combined. Raising support on the identical frozen state selected eight comparatively small edits that improved the objective. The sustained support-four run avoided the reversal cycle on that seed, while the same threshold slowed learning on the narrower teacher. Repeating one exhaustive batch could also grow support and eventually unlock a single good edit. The statistic regulates persistence even when no new patterns are observed.

Known defects and target changes made preservation directly measurable. The teacher recovered the original mixer, receiver, and output bits. The changed specification could also have been met by one receiving edit, but the learner found an alternative, fixed the desired region, and eventually misclassified sixteen previously correct patterns elsewhere. Its mean loss still improved. Retained history helped the learned program commit its exact inverse alone before later changes introduced one error. The useful part of the effective smoothness hypothesis is therefore conditional. Wider representations can create finer useful edits. Stability depends on which directions are co-selected, how evidence accumulates, and how moved predictions are distributed across behavior that already works.

[Step 12.6 report](../reports/step12-6-effective-smoothness.md)

## Step 12.7 — Compose behavioral corrections and test whether programs remain refinable

Step 12.6 established that wide programs can expose fine edits without giving the learner a smooth sequence of updates. We treated each receiver together with its output votes as the natural unit of behavioral change. Distinct modules add their score changes exactly. Count normalization and cross-entropy still couple these changes. The triangle recurrence made this concrete. At its first recurrent update, the sum of executed module gains was positive. Acting together, the modules crossed 50 of 64 probability targets and increased loss. Most of the damaging crossings occurred even though no individual module had crossed that target. The next correction nearly negated the first. The program returned to an earlier executable while its statistical state kept changing.

The same program had an accessible elementary improvement path. An exact single-edit oracle reached almost the encoding-limited loss. Serial supported learning escaped the recurrence and then waited on history despite useful moves remaining. A middle control chose one supported edit per module, composed their exact score changes, and fell back to the best single edit when the full group was harmful. It refined the triangle almost to the oracle endpoint with many fewer evaluations and no executable recurrences, though some individual bits still reversed. Frozen count-matched subsets suggested part of its benefit came from reducing the number of changes. Selection among modules mattered differently across the two phases of the recurrence.

Behavioral equivalence was real but local to a context. Two edits could express the same correction, make the same effective change when combined, or diverge after another edit. Observed-only equivalence also confused directions that differed on withheld examples. Accumulating receiver wishes by input code gave those equivalent candidates the same support. Once we matched the receiver reset scope, the new memory representation and ordinary parameter history produced identical commitment trajectories. The mathematical identity explains why. Reset scope and representation cost were the measured differences, while incomplete observation still left an independent transfer problem.

Finally, we tested whether a neutral change could make a useful program easier to improve. One unvisited receiving entry changed none of the current scores or hidden outputs and exposed a beneficial mixer edit, which the learner immediately used. That refactoring improved the exact local frontier and eventually finished with slightly worse global loss than both controls. The repair comparison exposed a separate objective issue. Serial and modular adaptation recovered a planted receiving defect in one edit, but all methods chose the same less preserving behavior for the changed specification because it lowered CE further. Computational maintainability now has several measurable parts: the availability of small corrections, their accessibility under history, their compatibility, and their effect on behavior that already works.

[Step 12.7 report](../reports/step12-7-behavior-centric-learning.md)

## Step 12.a — Develop corrections separately and publish exact improvements

Step 12.7 showed that the oscillating triangle already contained a usable refinement path. Its fixed-width learner repeatedly selected individually useful edits that interfered when applied together. We kept the ordinary shallow receiver and unary output votes and changed the learning cycle. New modules develop against a frozen executable. We evaluate a complete candidate bank and append it only when it improves count cross-entropy on the incorporation population. The existing executable stays writable only in the historical comparison learners.

That separation made it possible to inspect failed development without disturbing the active score function. Single-module sign adaptation discovered useful majority, teacher, and numerical predicates. With the chosen mixer draws it stalled on parity. A larger bank found a single exact parity receiver and initially carried three silent modules. Large-bank simultaneous sign adaptation also failed from the zero-contribution start on majority and the overlapping teacher, despite useful individual evidence. Statistical history allowed more selective development in those same banks. Smaller banks often found useful corrections without it. Retaining the strongest intermediate executable captured improvements that later provisional updates could undo.

A growing score mass bounds the displacement of every fixed-sized addition. The warm triangle's accepted corrections tended to become finer, and additive refinement reached close to its encoding floor without altering any of the 64 original modules. The fixed-width module learner came closer with less compute. Exact consolidation removed many silent modules and let one growth run continue within its width budget. Repeated confidence votes still occupied real score capacity. The repair experiments exposed a separate limit. Some corrections were localized and still missed their intended defect, while global objective improvements could introduce preservation errors. With incomplete observation, incorporation-set descent also coexisted with perfect development fit and chance-level withheld accuracy. The study establishes constructive discovery and exhaustive published stability with measurable costs in search, width, and transfer.

[Step 12.a report](../reports/step12-a-constructive-lcl-learning.md)

## Step 12.b — Use temporary width for exploration on MNIST

Step 12.a isolated a stability guarantee on exhaustive domains. The MNIST runs asked whether the same separation between development and publication could sustain learning under changing minibatches. Small streaming banks frequently found an immediate positive correction. Their narrow adaptation scope protected active parameters, but the additional votes could leave full-training loss almost unchanged or make it worse. The mature count continuation was a direct example. As it added locally useful votes to the frozen program, its count-normalized confidence and population loss deteriorated.

Independent development gave each receiver its own working classifier against the same active scores. Larger independent banks found better corrections at the same published width, while collective banks and immediate unions quickly filled the width budget. Delaying publication brought a complementary benefit. The eight-update window retained stronger snapshots and used fewer published modules. With rotating comparison cohorts, count learning continued beyond the initial stages. The strongest transferred improvement came from discovering or developing better corrections before publication. Frequent incorporation alone was an unreliable proxy.

Raw exponential softmax added a useful identity. Complementing the outgoing unary tables negates a module's relative evidence, because the original and its complement sum to a class-common vote. Exact fixtures demonstrate cancellation and replacement within ordinary shallow LCL. Natural opposing pairs did not appear in the measured runs, and raw-softmax training accumulated confident errors even as some classifications improved. Fixed-width shallow references still fit MNIST much better. The constructive results now distinguish capacity consumption, candidate quality, and transfer to the complete objective as separate limits.

[Step 12.b report](../reports/step12-b-constructive-mnist.md)

## Step 12.c — Separate exploration, publication, and removal

Step 12.b left two promising controls. Independent banks explored more alternatives, and delayed publication selected stronger corrections. Combining them improved cold count learning at a much smaller executable width than the immediate approaches. The comparison extended to 100 epochs and measured full-training behavior alongside validation.

Readiness-based publication assessed one frozen candidate on unseen training batches while other candidates kept developing. This curtailed the deterioration of the mature checkpoint, but the assessed candidates rarely qualified there. The pooled-positive control admitted more additions and increased its population loss. In cold learning, the broader window discovered stronger corrections than an early-positive policy even when the early candidate faced later evidence.

The interference replays separated nonlinear count loss from the computation changed by simultaneous edits. A receiver produces a rank-one nonconstant score contribution, yet a concurrent hidden edit and head edit has a cross term. Several mixer flips can overcount the same hidden switch in an isolated prediction. The matched replay showed why reducing edit count alone was an unreliable intervention.

Deletion opened a separate way to improve the count objective and reduce evidence mass. The overgrown program lost thousands of votes, substantially improving its cross-entropy and making later edits act at a larger functional scale. Its accuracy deteriorated initially, and removing a small number of modules from the original strong model gave no convincing refinement. The objective, the function under maintenance, and the ability to discover a subsequent improvement remained distinct.

Conditional receiver and outgoing fitting improved an intermediate program over a matched fifteen-epoch continuation at the same published width. The same control found better fitting-batch corrections at the strong checkpoint while worsening their full-training transfer. This localized the positive result to a phase of constructive learning and retained unified finite-intervention adaptation as the general reference.

[Step 12.c report](../reports/step12-c-independent-discovery.md)

## Step 12.d — Learn computational presence continuously

Step 12.c developed corrections and assessed selected snapshots. Step 12.d moved those decisions into each update. Early stochastic acquisition stalled even when a prospective snapshot would have improved full-training loss. That gap motivated a separate readiness history for admission, retirement, and bit edits, and the subsequent deterministic tests showed that the cold start could learn without a separate publication window.

At this stage, the learner supported a shared additive or bounded tanh accumulator. It develops a prospective pool against frozen committed scores, recycles retired modules, and can use an antisymmetric budget offset to discourage admission and encourage retirement as the executable grows. A very tight retirement-only budget produced frequent re-admission of retired modules. The antisymmetric rule reduced that cycling. The receiver comparison also became task-specific. Fixed receivers fit MNIST well at batch size 512, while programmable receivers solved interval and nonmonotonic count on the synthetic domains.

With fixed receivers and a 1M-bit budget, the matched 100-epoch MNIST cold starts finished at 86.22% validation accuracy for additive and 86.52% for tanh, both under budget on the measured seed.

[Step 12.d report](../reports/step12-d-continuous-plasticity.md)

## Step 12.e — Carry credit through integer residual votes

CountQuant gave each receiving LUT a fixed number of addresses even when its mixer read hundreds of input bits. Narrow threshold slopes gave the mixer a shared local credit signal. The residual experiment used those two ideas inside independently growing LCL blocks and carried separate one- and zero-vote counts between them. Binary Vote supplied each block's Boolean input. VoteNorm capped the accumulated mass while preserving the majority. Backward credit combined the path through the block with the direct residual path, while the terminal classifier kept exact count-loss interventions.

All residual blocks acquired computation from empty. In the five-epoch MNIST comparison, validation accuracy fell from 86.58% for the shallow control to 64.78% with one residual block and 35.26% with three. Training accuracy fell along with it. Bypassing the first block sharply hurt the frozen deeper models, while bypassing either later block slightly helped the depth-four model. The experiment established that the constructive learner could grow and use residual computation. Turning that activity into better task fit remained open.

[Step 12.e report](../reports/step12-e-residual-lcl.md)

## Closing proposal — Unified Deep LCL

Quest 3 established a way to grow Boolean programs from empty. The learner
developed prospective modules separately, compared each candidate with its
reference, and used accumulated evidence to admit, refine, or retire modules.
CountQuant made receiving LUT resolution independent of fan-in, and local
surrogates offered a shared signal for credit through the mixers. The residual
experiments showed that branches could grow and influence the classifier.
They also exposed a gap between acquiring branch behavior and improving the
fit of a deeper network.

The vote-pair design gave the next architecture concrete pieces to reuse.
The trainable embedding and constructive classifier could stay, and the
[Unary–Count projection](../reports/unary-count-projection.md) supplied a shared
affine implementation for unary LUT sums. The [TIRN comparison](../reports/tirn-mnist.md)
also separated a question about the learning rule from a question about
representation. Deterministic additive updates could train another integer
architecture, leaving the design of the LCL forward and credit paths open.

The first **Unified Deep LCL** proposal represented the residual stream with
one integer count per coordinate and a shared mass. Each branch would read the
stream through programmable CountQuant LUTs, add its unary output votes, and
increase the mass by its published width. This made the attainable count
range available at every reader without a separate vote pair, Binary Vote
stage, or rescaling step. It also made mass part of structural credit. An
admission or retirement could change both a coordinate's count and the
denominator used to address its LUT.

That proposal closes Quest 3. [Quest 4](QUEST4.md) begins with its implementation
and the experiments that tested whether the simpler stream could learn useful
depth.
