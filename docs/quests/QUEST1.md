# Quest 1 — Can Boolean programs learn gradually?

We began with a scaling question. If a small Boolean program can already represent a target, can a larger, redundant program discover that same computation more easily? Lookup–Routing–Popcount (LRP) made the question testable with three-input lookup tables (LUTs), fixed routing, and Boolean execution. Steps 1–5 progressively separated the ability to **represent** a function, the ability to **reach** it under a particular training rule, and the **CPU cost** of reaching it.

The clearest result is that redundant computation and optimizer dynamics affect different parts of the problem. Redundancy reduced the functional effect of individual table edits. Global proposals could still change a large fraction of predictions and get rejected. Graded objectives, unconditional acceptance, and integer pressure each changed which solutions the learner could reach. Narrow search and separately trained ensembles remained competitive even after these changes.

## 1. Establish what a single LUT can learn

**Starting question.** Could the execution and fitting rules be simple enough to verify exactly before investigating learning in a network?

Each LUT maps three input bits to one output bit. Its eight entries cover the eight input patterns, and its routes identify the signals that supply those inputs. LRP packs each signal across the examples in an integer, runs cells in topological order, and retains intermediate signals. Prediction error is a population count of the XOR between the prediction and the target, restricted to observed examples.

For a single LUT, the frozen input patterns partition the examples into eight groups. Each table entry can be fitted independently by counting the labels in its group and choosing the majority, with the existing bit preserved on ties. The fit is exact because every example in a group must receive the same output and each group's loss depends on just one table entry. Scalar checks covered all 256 LUTs, and exhaustive search confirmed the local fitting rule. We recovered a hidden three-input target table with zero loss. A separate hand-authored nine-bit parity circuit verified compositional execution across all 512 assignments.

**What this opened up.** The local optimizer was already exact for the labels it was given. The learning problem moved upstream of the fitter: where should a hidden cell's labels come from when only the final output is supervised? [Step 1 report](../reports/step01-lookup-routing-popcount.md)

## 2. Discover the distinction between activation credit and parameter credit

**Working idea.** If we could work backward from the final error and recover useful targets for hidden bits, exact local fitting might turn those targets into a learned program.

We first measured what would happen if we forced one hidden signal to zero or one and recomputed the downstream output. That gave an exact individual activation-credit oracle. On an active tree, each intervened signal follows a unique downstream path, so reverse propagation can reproduce those cost masks with linear work at fixed batch size. At 121 cells it used 361 packed LUT evaluations versus 29,040 for repeated intervention.

Then we tested whether individual credit lost information about coordinated changes. With both inputs of AND at zero and desired output one, neither input change helps alone. With XOR in the same setting, either change helps alone, while applying both cancels the improvement. We tried nearest inverse lookup, exhaustive joint interventions, and factorized inference with backtracking on a tree. Joint targets resolved the diagnostic traps. The factorized method matched the enumerated joint activation objective on the supported trees.

**The realizability gap.** An intervention can choose each example's hidden bit independently. A deterministic LUT has to give the same answer whenever its three input bits are identical. In one diagnostic, a hidden cell could observe only `x0` while its target was `x1`. Intervention reached zero downstream loss, but every realizable hidden LUT made at least two errors. A different problem arises when several LUTs are fitted together: each fit uses the old trace, and installing one table can change the inputs or downstream behavior assumed by another fit.

The learning comparisons made these distinctions consequential. On fixed-readout nine-bit parity, simultaneous independent credit solved **83/100** starts, while simultaneous inverse, joint, and factorized updates solved **0/100** each within the study's work budget. Sequential joint and factorized proposals recovered **83/100**. Small parameter-space oracles, including exhaustive search and analytical readout fits, provided separate standards for what actual table changes could achieve.

**What changed.** We retained the exact oracles to explain failures and carried the simpler independent learner forward. Exactness at the activation level had answered an important question, while local realizability and update scheduling still governed whether the installed program improved. [Step 2 report](../reports/step02-global-credit-assignment.md)

## 3. Trade exact credit for reusable computation

**Working idea.** Shared hidden computations require fan-out. Could a cheap approximation remain useful after fan-out and reconvergence removed the tree guarantee?

We generalized independent credit in two ways. Signed accumulation adds integer contributions from downstream consumers. Packed consensus combines positive and negative requests in bit masks and discards positions where both signs occur. The latter can discard a net preference such as two requests for one against one request for zero. In exchange it can operate across many examples with packed mask operations. Both rules preserved the established tree behavior and supported multiple supervised outputs.

The failure cases became more specific. In a reconvergent XOR diamond, forcing a common ancestor changes both branches together and leaves the final XOR unchanged. Separate paths can each appear sensitive and supply **false credit**. In an AND diamond with both branches initially zero, the individual branch sensitivities vanish while changing their shared ancestor can fix the output. This gives **missing credit**. These cases locate the approximation error in the interaction of paths, even when each local sensitivity is computed correctly.

Packed consensus still learned useful shared computations. Layer-wise updates solved **29/30** simple shared-output starts and **15/30** reconvergent starts. In each exact solution, intervening on a learned hidden signal affected both outputs. On the sampled layered DAG, consensus led the unguided comparisons at 10 ms. Entry mutation overtook it by 1,000 updates in a three-start probe. Full simultaneous updates helped some adders and increased interference on the reconvergent task.

**What changed.** Packed consensus became the working backward pass, with signed accumulation and exact intervention as references. The harder question shifted from whether approximate credit could learn at all to whether it could sustain improvement before reaching a deterministic plateau. [Step 3 report](../reports/step03-general-dag-learning.md)

## 4. Test redundancy separately from a change in target difficulty

**Working idea.** If a discrete parameter edit has less effect in a larger program, perhaps many locally fitted changes can accumulate more safely and make learning easier.

We widened the student while holding the target and examples fixed. A verified teacher embedding at every width established that the narrow and wide architectures could all represent the task. We compared independent copies with fixed interconnections, and used a majority tree, flat majority, and population-count supervision as distinct readout or objective conditions. Connectivity checks mattered here. The reconvergent family genuinely connected the copies, while permutation-expanded parity and adder bodies retained base-sized components up to relabeling. Those bodies are useful capacity controls with a different interpretation.

We measured functional effects directly by flipping a single LUT entry and counting decoded bits that changed. On the interconnected reconvergent task, mean damage fell from **5.73%** at one replica to **0.41%** at 81. Among flips with a nonzero effect it still fell to **0.69%**, so adding inactive parameters alone could not explain the result. At the same time the first global proposal changed **42.86%** of measured logical outputs at one replica and **46.32%** at 81. A small single-entry effect gave little assurance about a coordinated update over many entries.

Readout also mattered. In paired initial reconvergent bodies at 81 replicas, informative vote positions averaged **6.26%** with the tree and **9.19%** with flat majority. Under hard tree loss every 81-replica global condition ended at nonzero loss. Population-count supervision improved decoded performance in several comparisons, which suggested a role for the objective as well as the architecture. Moderate widths sometimes improved mean or held-out loss, while exact-solution rates could fall. Narrow entry mutation led the tested wide hard-majority conditions at 100 ms. The largest probe trained **1,944 trainable LUTs** and lowered mean adder loss from 602 to 196 out of 1,280 within a second, with all three starts ending at nonzero fixed points.

**What changed.** We stopped treating small perturbations as a proxy for easy optimization. Step 4 left three competing explanations for stalled training: the target objective supplies sparse or poorly directed credit, the guard rejects a proposal that could lead somewhere useful, and immediate fitting moves too many entries together. These became separate experimental variables in Step 5. [Step 4 report](../reports/step04-overparameterization.md)

## 5. Separate the loss, the acceptance policy, and the timing of flips

### Change the loss while holding the body and readout fixed

Hard majority cares whether the vote crosses the decision boundary. Minimal integer margin rewards progress toward a majority, robust margin continues to reward correct votes beyond the majority threshold, and full agreement charges for every incorrect vote. All four can be evaluated on the same flat-decoded population. This lets us see how changing the supervision objective changes the **proposed direction** before any acceptance policy acts.

We reconstructed common flat readouts on frozen Step 4 bodies, generated one immediate-fit proposal per objective, and scored each proposal under all objectives. Among 95 distinct per-run states, minimal margin supplied direct credit to more than twice as many vote positions as hard loss, yet only **9/95** minimal proposals improved their own loss. Robust proposals improved theirs in **84/95** states. In the **34** states where the hard proposal itself would raise hard loss, a robust proposal improved both robust and hard loss in **28** cases, and a population-supervised proposal did so in **31**. Those candidates would pass the hard guard. The guard therefore explains part of the problem, and the choice of credit that builds the candidate explains another part.

### Change acceptance while holding the proposal rule fixed

With immediate hard fitting and the same 27-replica parity tree, guarded updates solved **0/30** starts while unconditional updates solved **29/30** within 100 updates. The matched flat readout produced zero exact solutions in either arm. The result isolates an acceptance effect for the tree and shows why that effect cannot be carried over to a different readout without a control.

On the nine-replica reconvergent body with robust margin and unconditional fitting, all **30/30** starts visited zero decoded error within 100 updates and **26/30** reached zero robust loss. At 100 ms, **22/30** had visited a decoded solution, **18/30** were currently at one, and **10/30** currently had zero robust loss. A trajectory can visit a useful executable program and then leave it. We now track the current program, the best decoded program, and the best objective-scoring program separately.

### Change when the evidence can rewrite an entry

Immediate fitting acts on the sign of evidence. Integer inertia accumulates the count difference opposing the current bit, lets supporting evidence reduce that pressure, and flips only when the threshold is reached. Pressure then resets for that entry. The program remains Boolean, all entries are considered from the same frozen trace, and rejection discards both the proposed tables and pressures. With threshold one the rule reproduces immediate fitting. With a higher threshold, an unchanged table can still have a new pressure state, so cycle detection must include pressure as well as the executable program.

On the reconvergent development task, unconditional robust updates with executable changes averaged about **72** flipped entries and **199** changed decoded bits with immediate fitting. Weak inertia reduced those means to **9** and **51**. It could also make otherwise poor credit useful. With minimal margin and unconditional acceptance, weak inertia lowered the 100 ms mean decoded error from **252.00 to 14.60** on the paired reconvergent development starts. The strongest thresholds often waited too long under the same CPU budget. The choice is therefore about useful flip timing and measured progress, rather than minimizing the size of updates on its own.

### Take the selected variants to fresh teachers and wider students

On two independently drawn reconvergent teachers, weak robust fitting improved on immediate robust fitting in mean decoded error at 100 ms. Relative to narrow entry mutation, it led on one teacher and trailed on the other. Both weak robust fitting and narrow entry mutation achieved zero mean held-out error on the shared partial task.

On the original fixed reconvergent target, interconnected K=9 reached mean best decoded error **4.67/1,024** with weak robust fitting at 100 ms, versus **42.67** at K=1 and **128.83** at K=81. The paired interval at K=9 still included a small disadvantage. The gains over the guarded baseline grew at some widths even when absolute performance worsened at the largest width. Independent replicas were competitive at moderate widths, and all three sampled nine-member ensembles of separately trained narrow weak learners reached zero. At K=81, the weak learner solved all three longer-probe starts within a second, while narrow entry mutation solved all three within 100 ms. Flat scoring and mask construction accounted for a median 42% of weak K=81 training CPU in that probe. [Step 5 report](../reports/step05-native-discrete-optimization.md)

## Where we are consolidating

| Decision | Role in the next experiments |
| --- | --- |
| **The substrate** | Keep Boolean LUTs, packed feedforward execution, and fixed routing. Keep exact activation and bounded parameter oracles for diagnosing failure and packed consensus for routine credit. |
| **The leading structured candidate** | Use robust margin, unconditional acceptance, and weak integer inertia as the primary candidate. Keep immediate fitting, the hard-loss guard, and layer-wise training as distinct controls so a gain can be attributed to a particular change. |
| **The evaluation** | Compare current loss, best visited decoded loss, and optimized loss. Record exact-solution rates and time to target alongside means. Match CPU budgets as well as update budgets, and select checkpoints from training information before evaluating held-out labels. |
| **The scaling claim** | Hold the teacher and data fixed, verify every embedding, and compare independent replicas, genuine interconnection, and separately trained narrow ensembles. Measure both absolute error at each width and improvement over the baseline at that same width. Keep narrow entry mutation and restarts in the comparison. |

The next experiment is to profile exact vote scoring and credit-mask construction on the same archived K=9 and K=27 states, preserve bit-for-bit learning trajectories through any implementation change, and rerun the two confirmation teachers at matched CPU budgets. That would test how much of the wide deficit comes from scoring cost and how much remains in the search dynamics. It also gives a concrete benchmark before changing routing or adding a richer credit mechanism.

The original question remains open. We have verified that a Boolean program can learn shared computation, that redundancy can soften individual functional perturbations, and that integer evidence can spread useful parameter changes over time. Whether genuinely interconnected redundancy delivers a reliable advantage over narrow search and ensembling at equal compute is still unresolved. [Step reports](../reports/README.md) · [Experiment archives](../../experiments/results/README.md)
