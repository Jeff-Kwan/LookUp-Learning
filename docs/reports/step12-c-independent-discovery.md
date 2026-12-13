# Step 12.c — Independent discovery and objective-aware program growth

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

The MNIST study separated candidate quality, publication readiness, and the ability to retire established computation. Broader independent populations produced stronger count corrections at the same published width. Assessing a frozen correction on subsequent batches rejected many weak candidates and limited warm-start damage. An eight-update window still found much stronger cold corrections. Deletion exposed a large burden of individually unhelpful votes in the overgrown stream. Removing them improved count cross-entropy and raised the functional resolution of later additions, with a substantial classification trade-off.

- **Cold learning.** At 15 epochs, widening temporary exploration from 4 to 16 to 64 candidates lowered full-training CE from 1.93536 to 1.67435 to 1.50697, with about 202 modules in each executable. At 30 epochs the 64-candidate run reached 1.39565 training CE and 1.40318 validation CE at width 405.
- **Mature learning.** Readiness largely stopped the loss deterioration of immediate addition. The starting fixed-width model still had better full-training CE than every warm continuation. The strong checkpoint's paired deletion experiment also failed to improve its future candidate gains.
- **Maintenance.** The width-8,192 overgrown model contained enough damaging evidence that exact CE-guided removals reduced it to 26 modules in ten epochs. Full-training loss improved from 2.21773 to 1.98428 and accuracy fell from 59.21% to 39.06%. Combining growth and deletion reached 1.97899 with 38 modules.
- **Conditional fitting.** The exact conditional control accelerated intermediate refinement at matched width and exposure. It fitted the mature minibatches more aggressively too, where its frozen selections all harmed full-training CE.

## Protocol

Each shallow receiver counts 784 unary mixer outputs and addresses a point-basis receiving LUT. The hidden bit selects one Boolean vote in each of ten class-specific unary LUTs. The active program remains fixed while each temporary candidate develops against its own $S_A+F_i$. A single active score cache serves the candidate axis. Each update sums exact isolated intervention gains across the fitting batch and flips the positive entries simultaneously. Active additions and deletions change only complete executable modules. Count consolidation preserves every integer score, including duplicated evidence.

This is the Step 12.b MNIST split and order. Grayscale threshold 128, stratified seed 42, 55,000 fitting patterns, 5,000 validation patterns, and nominal minibatches of 512 are shared. The commands load only the original training archive. Validation scores are computed on the whole validation set at each epoch boundary and used for reporting. Candidate rankings, assessment, deletion, and initial-cohort diagnostics use training examples. Seed 42 supplies the main conditions. Seeds 43 and 44 confirm the consequential cold comparisons.

The 4-, 16-, and 64-candidate windows reuse consecutive eight-update units and the predetermined rotating training comparison cohorts. Each candidate retains its own best snapshot. The best useful candidate is published at the boundary. Immediate publication in this step resets the independent pool after an active transaction. The archived Step 12.b streaming control retained unsuccessful independent candidates for their remaining lifetimes. The same-stream frozen replays compare publication rules with candidate generation held fixed.

The ordinary active cap is 4,096 modules. Starts from the archived width-8,192 program use 16,384. Width follows the realized additions, deletions, and consolidation. The frozen assays reserve distinct training cohorts for comparison and transfer and exclude them from their learning batches. Repeated visits to a development or comparison cohort count as work. Assessment counts each unique example at most once and excludes the selection examples.

## A. Independent discovery

| Seed-42 condition | Epoch | Published width | Training / validation accuracy | Training / validation CE |
| --- | ---: | ---: | ---: | ---: |
| Window 4 | 5 | 66 | 44.03% / 43.30% | 2.04752 / 2.05244 |
| Window 16 | 5 | 67 | 50.78% / 50.96% | 1.85301 / 1.85602 |
| Window 64 | 5 | 67 | 59.69% / 59.66% | 1.66753 / 1.67063 |
| Window 4 | 15 | 201 | 59.74% / 59.52% | 1.93536 / 1.93987 |
| Window 16 | 15 | 202 | 65.35% / 64.80% | 1.67435 / 1.68006 |
| Window 64 | 15 | 202 | 69.09% / 69.18% | 1.50697 / 1.51358 |
| Window 16 with 16 updates | 15 | 101 | 59.14% / 58.54% | 1.73626 / 1.74068 |
| Archived independent streaming 64 | 15 | 1,620 | 75.24% / 75.06% | 1.69575 / 1.70414 |
| Archived collective streaming 4 | 5 | 2,160 | 19.23% / 19.00% | 2.27032 / 2.27145 |
| Archived fixed-width count learner | 15 | 512 | 91.74% / 90.04% | 0.58256 / 0.61629 |

The targeted 16-update window bought lower CE per unit of published width and progressed more slowly per unit of training exposure. The eight-update 16-candidate condition had approximately width 101 at epoch 7½, when its training CE was still about 1.8. The longer window reached 1.73626 at the same width after twice the exposure. At 15 epochs the ordinary eight-update condition had the stronger population classifier. The archived 64-candidate stream classifies more examples correctly at the same epoch, while the window assigns better true-class probabilities overall with one-eighth as many modules. The gap to ordinary fixed-width learning remains substantial on both partitions.

The table below summarizes nine sampled windows per condition through epoch 15. Each cell reports the median across windows of the best candidate, the candidate median, and their difference in that window. Each probability correction is evaluated from the candidate's own retained best comparison snapshot. Gains are mean CE reductions per example.

| Temporary width | Fitting best / median / spread | Comparison best / median / spread | Independent best / median / spread | Median distinct vote functions / pair cosine | Selected candidate transfer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | .001415 / .000024 / .001415 | .001980 / .000295 / .001729 | .001077 / .000047 / .001077 | 3 / .129 | .001077 |
| 16 | .002630 / .000000 / .003033 | .002645 / .000176 / .002645 | .002454 / .000000 / .002454 | 11 / .027 | .002454 |
| 64 | .004287 / .000000 / .004287 | .003271 / .000000 / .003184 | .003072 / .000000 / .003072 | 30 / .016 | .001299 |

Broad exploration improved the upper tail while the median candidate remained near zero. The width-64 ranking chose a correction with a larger median gap between comparison and transfer than width 16. Its bank still contained better independently evaluated alternatives. The populations in these trajectory samples learn against their own evolving programs. The matched prefix replay below isolates the candidate-count effect with the active context held fixed.

In the matched replay, each of six trials develops 64 independent candidates for eight updates and then ranks the first 4, 16, and 64 of the identical stream. The table gives median full-training gains of the comparison winners. Parentheses count full-training improvements out of six. A trial with no comparison-positive snapshot contributes to the count and has no gain in the median.

| Frozen context | First 4 | First 16 | All 64 |
| --- | ---: | ---: | ---: |
| Empty | .002975 (5) | .036524 (6) | .047054 (6) |
| Intermediate window 16 | .000114 (5) | .000275 (5) | .000894 (6) |
| Overgrown stream | .0000116 (6) | .0000311 (6) | .0000339 (6) |
| Mature reference | −.000196 (0) | −.000319 (0) | −.000577 (1) |

At the intermediate checkpoint, the median number of distinct probe vote functions grew from 2.5 to 7.5 to 29.5. The 64-candidate pool's stronger comparisons also transferred to the independent cohort in all six trials. At the mature checkpoint, the median comparison gain grew from .000159 to .000767 while the median full-training result deteriorated. The same broader search can find a stronger correction in one context and amplify selection optimism in another. For the live trajectory sample above, the independent probe excludes the current fitting and comparison rows. The frozen prefix replay excludes both ranking and probe rows from every development batch.

Across these sampled windows the median first useful update was 3, 3, and 4 for widths 4, 16, and 64. The selected best steps were 5, 5, and 6. Median selected receiving changes were 42, 48, and 36 entries, and the chosen outputs expressed nonzero votes on 37.9%, 21.6%, and 16.1% of the probe examples. Banks with more alternatives found stronger and more localized corrections in these samples. The all-zero initialization explains why selection without adaptation does nothing. The realized mixer addresses differ at initialization, but these trajectories do not isolate a causal role for starting occupancy versus the subsequent mixer, receiving, and outgoing updates.

The zero-contribution initializer guarantees zero gain for every untouched draw. Independent development can still exploit mixer diversity because the random mixers visit different count addresses and affect what receiver functions become reachable after updates. We measured visited initial count addresses, changed mixer and receiving entries, executed hidden outputs, and full Boolean class-vote vectors. Input-specific output is therefore observed independently of a module's bit turnover.

## B. Objective-aware publication

For a frozen candidate $R$ and unchanged active scores, accumulate $M=\sum_x g_R(x)$ and $Q=\sum_x g_R(x)^2$ on subsequent training minibatches. A positive common rescaling of the gains multiplies $M$ and $\sqrt Q$ equally, so their ratio measures directional support. The rule publishes with $M>0$ and $M/\sqrt Q\ge 1$ after receiving unseen examples. It expires a snapshot after eight assessment minibatches. Candidate ranking and active revision are separated from the assessment accumulator. An immutable pending module is stored independently of the editable bank, and an active transaction invalidates the old development context.

The warm pooled-positive control removes the support threshold under the same assessment and deduplication rules. The sign still has to be positive beyond numerical uncertainty. No per-parameter history, correction penalty, or validation-based criterion enters this comparison.

| Policy, seed 42 | Epoch | Width | Training / validation accuracy | Training / validation CE | Added modules |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate positive, 16 | 5 | 540 | 58.49% / 58.20% | 2.17075 / 2.17357 | 540 |
| Eight-update window, 16 | 5 | 67 | 50.78% / 50.96% | 1.85301 / 1.85602 | 67 |
| Readiness, 16 | 5 | 53 | 39.10% / 38.00% | 2.13599 / 2.13893 | 53 |
| Eight-update window, 16 | 30 | 405 | 69.83% / 69.02% | 1.58984 / 1.59737 | 405 |
| Readiness, 16 | 30 | 212 | 62.14% / 61.82% | 2.04987 / 2.05178 | 212 |

The cold readiness run selected 538 snapshots in 30 epochs. It accepted 212, expired 325, and had one pending at the endpoint. At least half the accepted snapshots qualified after one assessment batch, and the median support at publication was 1.53. Among sampled additions through epoch 5, median realized full-training CE gain per module was .0000292 for immediate publication, .000980 for readiness, and .00252 for the window, with 28, 3, and 5 sampled publications respectively. At five epochs all three runs processed 275,000 development examples. Readiness and immediate each performed 8.8 million candidate-ranking example visits, and the 16-candidate window performed 4.98 million. Assessment in readiness used separate evidence. The 30-epoch run recorded 1.54 million eligible assessment observations across snapshots. A repeated example on a different correction can be assessed again.

In six matched frozen streams per context, the earliest positive snapshot and best window snapshot use the same selection cohort and candidate development history. Readiness replays the earliest positive snapshot on later fitting batches. The complete training measurements include the selection examples, so the reserved probe provides the disjoint transfer measurement.

| Frozen context | First snapshot median full gain | Best window median full gain | Readiness acceptances | Best window with positive full gain |
| --- | ---: | ---: | ---: | ---: |
| Empty | .008846 | .035771 | 4/6 | 6/6 |
| Early window 16 | −.000110 | .004050 | 2/6 | 6/6 |
| Intermediate window 16 | −.000087 | .000374 | 1/6 | 5/6 |
| Archived window 4, epoch 100 | −.000022 | .000182 | 1/6 | 6/6 |
| Late window 16, epoch 100 | −.000021 | .000029 | 0/6 | 3/6 |
| Late window 64, epoch 30 | −.000140 | .000166 | 0/6 | 5/6 |
| Mature fixed-width start | −.000162 | −.000055 | 0/6 | 1/6 |

At the mature start only four trials supplied any positive selection snapshot. Medians there are over those four. The frozen test shows that waiting to assess an early discovery cannot recover a better candidate that was never nominated. The live test adds the cost of a single pending slot and the changed active trajectories. Both contribute to the interpretation of readiness. The experiment supports separating discovery from approval and leaves open the value of assessing a stronger window-selected snapshot.

At 15 epochs, the eight-step window beat readiness on every seed. Training CE for seeds 42, 43, and 44 was 1.67435, 1.71968, and 1.72133 against 2.08072, 2.06256, and 2.06931. Validation CE was 1.68006, 1.72886, and 1.72914 against 2.08344, 2.06449, and 2.07298. The three window training accuracies were 65.35%, 64.07%, and 66.13%, versus 53.35%, 51.60%, and 52.02% under readiness. Validation accuracies followed the same ordering at 64.80%, 62.44%, and 64.72%, versus 52.66%, 50.74%, and 51.46%.

### Gain and executable cost

The reported frontier uses the exact change in consolidated module count $\Delta K$. Equal-cost single-module corrections rank by gain. Zero and negative incremental costs have separate categories. A permanent penalty $\beta K$ would put a width bound on monotone regularized descent, since nonnegative CE implies $\beta K_t\le J_t\le J_0$. The training runs use neither a permanent penalty nor a gain-per-cost threshold.

## C. Functional geometry and interference

Write the module contribution as $b+h d^\top$, where $b$ is its class-vote row at hidden zero and $d=v(1)-v(0)$. Its nonconstant example-by-class matrix has rank at most one. Multiplying the changed hidden and head factors gives

$$
\Delta F=\Delta b+\Delta h\,d^\top+h\,\Delta d^\top+\Delta h\,\Delta d^\top .
$$

The cross term is present only when both computations change on the same example. Low rank constrains the directions in class space. Its support can include every row and its confidence effect can be large.

For the same exact set of flips, the isolated score displacements sum to $\widehat\Delta$. Full execution produces $\Delta$. With $P=\sum_pG_S(\delta_p)$, the gap $P-G_S(\widehat\Delta)$ measures objective interference and $G_S(\widehat\Delta)-G_S(\Delta)$ measures computational interference. Their difference from $P$ recovers the actual gain. Each of the seven mixer, receiver, and head combinations is replayed on the fitting batch and an independent training cohort. The hypothetical additive scores can contain negative entries. Those rows make the entire comparison's count-loss decomposition unavailable. We record the count and magnitude of score nonadditivity directly.

The bounded replay uses the exact full proposed set, one deterministic half ranked by signed current evidence, and four matched-size random halves. All are exact executions from the same state. A reduced edit count is useful only if the resulting program has a better gain, including on the held-out training cohort.

We replayed 24 updates across empty, intermediate, mature, and deteriorated contexts in the early panel. The selection deliberately favored destroyed candidates, yielding 23 comparison-cohort positive-to-nonpositive transitions. This is a mechanism assay. It does not estimate the prevalence of destruction in the unselected update stream. A separate late panel contains 12 replays.

| Edit families | Early fitting replays with edits | Replays with any negative hypothetical score | Median fraction of rows with score nonadditivity |
| --- | ---: | ---: | ---: |
| Mixer | 23 | 19 | 12.1% |
| Receiving | 24 | 0 | 0% |
| Head | 20 | 0 | 0% |
| Mixer and receiving | 24 | 19 | 11.7% |
| Mixer and head | 23 | 19 | 12.1% |
| Receiving and head | 24 | 9 | 3.8% |
| All three | 24 | 19 | 11.7% |

A receiving-only flip set is additive because each example addresses one entry. A fixed hidden output also makes simultaneous head displacements additive, while shared normalization still couples their loss gains. Mixer multiedits can cross or undo the same hidden switch. Computing each edit in isolation can then subtract the same class vote multiple times. The receiving-plus-head rows additionally show nonadditivity with no mixer changes, as predicted by the bilinear term. When the early complete fitting replays had valid hypothetical scores, median objective and computational penalties were .000763 and .001075. The complete independent-cohort medians on their valid subset were .000551 and −.000771. The signs depend on the observations.

An exact empty-program replay sums isolated gains of 3.16283 nats/example. Its 638-edit execution loses .02990 on the fitting batch and .04443 on the transfer cohort. The isolated additive score vector is invalid on 121 rows. Score nonadditivity affects 65.2% of rows. The ranked 319-edit half reduces the transfer loss to .02511, while a matched random half reduces it to .01103. Across all early and late replays, the ranked half improved transfer over the full proposal in 6 of 36 and beat the median matched random half in 9 of 36. This did not justify a sustained bounded-update arm.

### Joint incorporation and amplification

For count normalization with active mass $N$, let $M_i$ denote the vote mass of correction $R_i$. The prediction of the joint addition is a mixture of the predictions for the amplified singletons $kR_i$. The weights are $(N+kM_i)/(k(N+\sum_jM_j))$. Their sum is one. Multiplying them into $(Np+kR_i)/(N+kM_i)$ and summing gives the complete joint numerator and denominator. Convexity of negative log probability gives the per-example lower bound on joint gain. For softmax the analogous result follows directly from convexity of log-sum-exp in the class scores and averaging $S+kR_i$.

In each row, the same argument can use the number of nonzero contributions $m(x)$ instead of the total candidate count, with an exact zero effect on abstention rows. For softmax we can center each contribution by its class-zero score before deciding whether it contributes. This row-dependent certificate incorporates the observed overlap and is evaluated alongside the uniform one. Both are lower bounds, and the publication reference remains direct joint evaluation. Pairwise interactions, shared benefit and harm regions, score cosines, and the effective rank of centered contribution matrices describe why a set of useful singletons can behave differently jointly.

Both per-example certificates held across the 34 sampled pairs and quartets. The overlap adjustment tightened the numerical lower bound in 24 of 34 for each objective. On the 21 early count pairs, median overlap was .352 participating modules per example, median cosine .079, and the median effective rank was 1.981. Median count gain retention was 1.000. The six early quartets had median overlap four and retained .999 of summed gain, in contexts where active mass already softened the correction. The nine early sets with negative raw joint gain used candidates selected by count gains. A raw result in this assay does not imply that each raw singleton was beneficial.

For one empty-program pair, the count singleton gains sum to .03181 and the actual joint gain is .02600. The uniform amplification lower bound is .00945 and the overlap-dependent bound is .02374. On those same displacements the raw bounds are −.04003 and .00539, with actual raw joint gain .01576. Shared beneficial and harmful regions covered 5.08% and 2.15% of rows for this case. The same rank-one primitives can produce either competition or reinforcement once gains combine in probability space.

In the four late contexts, the full 16-candidate final banks supplied 222 zero-cost and 162 unit-cost candidates, with no negative-cost addition. The zero-cost class consisted of score-neutral contributions, so it supplied no positive-gain complexity advantage. Deletions give a genuinely complexity-reducing transaction. Actual joint replay remains the publication reference.

## D. Effective smoothness and evidence economy

For new mass $M>0$, define $r=R/M$ and $\lambda=M/(N+M)$. The exact hard-label gain is

$$
g_R=\log\!\left[1+\lambda\left(\frac{r_y}{p_y}-1\right)\right].
$$

The bracketed directional term and the mixing coefficient need separate measurements. High active mass suppresses an otherwise useful correction. A weak or mistaken direction can have small displacement for a different reason. A module may vote for several classes at the same input and suppress its own useful relative evidence. The diagnostics retain correct and rival vote mass, common-mode votes, abstention, predictive TV, consolidated cost, and gain divided by mean vote mass and mean mixture weight where these denominators are positive. Gross beneficial and harmful log gains are recorded separately, with retention $(G^+-G^-)/(G^++G^-)$ when there is movement.

For the mass counterfactual we replace the smoothed active scores by $\alpha a$, preserving $p$ exactly. The same integer correction is then evaluated at multipliers 0.25, 0.5, 1, 2, and 4. These are read-only diagnostics in probability space. They can amplify both an improvement and a bad direction.

| Frozen active context | Mean $N$ / new $M$ | Median mean $\lambda$ | Predictive TV | Probe gain at $0.25N$ / $N$ / $4N$ |
| --- | ---: | ---: | ---: | ---: |
| Empty | 10.0 / 2.017 | .146619 | .082984 | −.029394 / .024296 / .015662 |
| Early window 16 | 58.1 / .467 | .007449 | .004954 | .009811 / .003400 / .000932 |
| Overgrown stream | 26,340.1 / 3.339 | .000127 | .000082 | .0000645 / .0000162 / .0000040 |
| Archived window 4 at 100 | 481.5 / .271 | .000564 | .000378 | .000972 / .000254 / .000064 |
| Window 16 at 100 | 262.1 / .097 | .000395 | .000282 | .000225 / .000070 / .000018 |
| Window 64 at 30 | 92.9 / .150 | .001581 | .000906 | .001139 / .000358 / .000095 |
| Mature fixed-width start | 34.7 / .013 | .000305 | .000155 | .000085 / .000023 / .000006 |
| Mixed overgrown fork after 10 epochs | 86.4 / .520 | .005837 | .004455 | .013244 / .004222 / .001147 |

Values are medians across selected snapshots on the independent training cohort. The mature row has only four selection-positive candidates, of which one improves complete training loss. Its small positive probe median did not transfer. The overgrown winners never abstained in this sample. A typical one added .436 true-class votes and 2.903 rival votes per example. The mature candidate instead abstained on 98.9% of examples. Mass dilution is dominant for otherwise useful proposals at the overgrown checkpoint, while sparse weak transfer already limits the mature case at comparatively low mass. At an empty start, quartering the mass made the median fixed correction harmful, showing the cost of amplifying the wrong parts of a broad vote.

In the early trajectory snapshots the median transferred gain per new vote is .00312, .00861, and .00922 for widths 4, 16, and 64. Median gain divided by mean mixture weight is .299, .455, and .467. Median gross gain retention is .190, .243, and .407. The readiness samples are much smaller. Their two nominated additions during sampled cold windows gave median gain per vote .000431, and the three immediate ones gave −.000073. The sampled additions had zero median class-common mass. The overgrown executable nonetheless carried substantial common evidence, illustrated by the first removal subtracting a mean 1,714.75 common votes per row along with other votes. Economy improves when development produces a more selective, accurately directed function as well as when the incumbent mass falls.

![Selection gains, independent gains, and counterfactual background mass](figures/step12c-geometry.png)

## E. Constructive deletion

A singleton removal changes scores by $-F_i$. The resulting scores are nonnegative because the removed votes were already in the executable. The deletion assay evaluates every module on a common training comparison cohort for each archived start, then scores reproducible sign-stratified singletons and the collective proposal over the full training population. Loss neutrality on one cohort, abstention on that cohort, and exact score-preserving consolidation are different facts. Count-matched random removals and vote-mass-stratified random removals provide controls.

For learning, the first eligible minibatch of each epoch starts one deletion ranking event. All positive standalone removals form a tentative union. Direct joint evaluation chooses the union if positive, with the strongest singleton available as fallback. The candidate set and baseline remain frozen during readiness assessment. A failed union assessment can give its singleton a separate assessment. We apply one evaluated transaction at a time and subtract its exact total votes from the score cache. No active module is trained or edited in place.

| Archived start | Width | Positive / neutral / harmful singletons | No-vote singletons | Union rank gain | Full gain of union / count-random / mass-random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overgrown stream | 8,192 | 4,396 / 0 / 3,796 | 0 | .07370 | .04148 / .00025 / .00200 |
| Rotating window 4 | 1,305 | 550 / 4 / 751 | 4 | .20211 | .14339 / −.00067 / .03083 |
| Deteriorated warm stream | 2,833 | 1,713 / 601 / 519 | 598 | .65000 | .56224 / −.11872 / −.03117 |
| Original mature model | 421 | 16 / 124 / 281 | 124 | .00156 | −.00835 / −.00999 / −.01161 |

The overgrown union removed 14,562.6 votes per training example and moved predictions by mean TV .06345. The gain was $9.44\times10^{-6}$ nats per example per removed module. For the archived rotating window and deteriorated warm union this ratio was .000261 and .000328, respectively. Seven of nine reproducibly sampled comparison-beneficial singletons transferred to the complete training population in the archived window, and eight of nine in each deteriorated or overgrown stream. Only one of seven did so in the mature reference. In that model even the best ranked singleton had negative full-training gain (−.00126). Three of the four comparison-neutral singletons in the rotating-window model had beneficial full-training effects, so a vote absent from a batch does not establish global silence.

| Fork of the width-8,192 model | Epoch | Width | Added / removed | Training / validation accuracy | Training / validation CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common start | 0 | 8,192 | 0 / 0 | 59.21% / 58.20% | 2.21773 / 2.21926 |
| Readiness growth | 10 | 8,338 | 146 / 0 | 59.32% / 58.58% | 2.21633 / 2.21789 |
| Deletion only | 10 | 26 | 0 / 8,166 | 39.06% / 39.08% | 1.98428 / 1.98310 |
| Readiness growth with deletion | 10 | 38 | 82 / 8,236 | 39.76% / 38.20% | 1.97899 / 1.98259 |

The first committed deletion in both pruning arms occurred on update 2. It removed 4,523 modules and reduced full-training CE by .04698. Training accuracy fell to 27.43%. The mean training mass fell from 26,333.1 to 11,349.6 unsmoothed votes. After ten epochs it was 64.7 in the deletion-only fork and 76.2 in the mixed fork. Ten of ten sampled deletion-only publications and nine of ten mixed deletions improved full-training CE. These are genuine changes to predictions accepted using a small training assessment. Exact score-preserving consolidation applies independently. In the mixed arm 82 modules could be incorporated while 8,236 were removed. Its training accuracy relative to the deletion-only arm increased by .70 points, while its validation accuracy fell by .88 points.

The decisive paired test used identical initial draws and fitting schedules on each side of the actual first accepted deletion. Median best-window full-training gain grew from $.00003369$ to $.00005298$ across six trials, and median predictive TV grew from $.00008616$ to $.00016231$. At the ten-epoch mixed checkpoint, all six window-selected corrections improved full-training CE, with median gain .004384. Subsequent optimization had a larger functional step and found usable directions. The deleted model still classified substantially fewer patterns than its high-mass starting point. In the strong mature fork, the same first-removal comparison moved median candidate gain from −.00022318 to −.00022376. Selective retirement helped the bloated program, with no observed benefit of the same mechanism on the competent program.

## F. Mature refinement

The width-512 seed-42 epoch-15 count checkpoint has 421 modules after the same exact initial consolidation used in Step 12.b. Its training and validation CE are 0.58256 and 0.61629. The archived immediate continuation raised those values to 1.28870 and 1.31348 after 30 epochs. The new arms compare broader development, assessed incorporation, pooled-positive assessment, and beneficial deletion from that identical published score function.

| Continuation from the competent start | Epoch | Width | Added / removed | Training / validation accuracy | Training / validation CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact consolidated start | 0 | 421 | 0 / 0 | 91.74% / 90.04% | .58256 / .61629 |
| Archived streaming 4 | 15 | 1,531 | 1,110 / 0 | 91.21% / 89.40% | 1.02743 / 1.05885 |
| Window 16 | 15 | 570 | 149 / 0 | 91.73% / 90.26% | .63849 / .67218 |
| Readiness 16 | 15 | 422 | 1 / 0 | 91.74% / 90.04% | .58314 / .61712 |
| Pooled-positive 16 | 15 | 430 | 9 / 0 | 91.74% / 90.02% | .58581 / .61944 |
| Readiness with deletion | 15 | 406 | 0 / 15 | 91.68% / 89.96% | .58439 / .61843 |

Readiness expired 201 of 203 nominated additions, accepted one, and ended with one pending. Pooled-positive expired 198 of 208 and published nine. The relaxed rule admitted more weak computation while complete training loss increased. The deletion arm accepted six removal transactions. All six had negative complete training gain despite positive assessment. Eleven of the 12 sampled warm window additions also had nonpositive full-training gain. Frozen late assays still occasionally found a small full-training improvement, but eight-step ranking and the one-pending rule rarely located and reliably accepted such corrections. The deterioration appears in training CE as well as validation CE. Accuracy stays near the competent start in the assessed arms and disguises the loss of true-class probability. Both poor transfer of discovered functions and their unchecked accumulation explain the previous warm degradation.

![Training and validation loss and width in the mature and overgrown forks](figures/step12c-deletion.png)

## G. Continued learnability

| Cold continuation | Epoch | Width | Training / validation accuracy | Training / validation CE | Training / validation margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Window 16 | 15 | 202 | 65.35% / 64.80% | 1.67435 / 1.68006 | 3.60 / 3.50 |
| Window 16 | 30 | 405 | 69.83% / 69.02% | 1.58984 / 1.59737 | 6.91 / 6.69 |
| Window 16 | 60 | 810 | 73.39% / 73.20% | 1.49649 / 1.50477 | 13.22 / 12.89 |
| Window 16 | 100 | 1,350 | 75.52% / 75.22% | 1.44054 / 1.44867 | 20.68 / 20.20 |
| Window 64 | 30 | 405 | 72.98% / 73.06% | 1.39565 / 1.40318 | 7.84 / 7.62 |
| Archived window 4 | 100 | 1,305 | 72.55% / 72.98% | 1.73804 / 1.74390 | — |

For window 16, mean training CE improvement per epoch fell from .00563 over epochs 16–30 to .00311 over 31–60 and .00140 over 61–100. The five-epoch median sampled publication gain was .00252. In epochs 86–100 it was .0000435, with 10 of 17 samples positive. At epoch 100, the controlled frozen window still found improvements in three of six trials. Validation tracked training through the finite schedule. The archived fixed-width receiver's much lower training CE, alongside the small train–validation gaps in the cold experiments, places the main performance gap in discovering and incorporating stronger corrections on these training examples.

Window 16 completed 5.5 million development examples and 99.5 million ranking example visits through epoch 100, using 312 CPU seconds in the tracked phases. It instantiated 21,600 temporary candidates, published 1,350 distinct modules, expired 20,250, and logged two exact candidate recurrences. Window 64 completed 1.65 million development examples and 119.4 million ranking visits in 286 CPU seconds. It instantiated 25,920 candidates, published 405 distinct modules, and expired 25,515. The stronger short-exposure run thus spent about as much total computing time as the longer narrow run. Its standalone JSON executable is 272,862 bytes (961,065 LUT bits), versus 907,750 bytes (3,203,550 LUT bits). These figures separate model storage, CPU work, and observations. No reported Step 12.c arm stopped at the width cap.

![Cold learning curves with complete training measurements in solid lines and validation in dashed lines](figures/step12c-learning.png)

The stage trajectories, marginal gains, accepted and expired candidate counts, accumulated comparison visits, and design capacities are in the archive. A long finite decrease describes observed continued refinement. It leaves the asymptotic behavior unresolved.

## H. Limited analytical control

For fixed mixers and outgoing votes, a receiving bit affects only the examples at its count address $k$. Let $q_x=L(h=0;x)-L(h=1;x)$ with all other computation fixed. The reduction contributed by setting that bit to one is $\sum_{x:s(x)=k}q_x$. Taking the sign at each address solves the conditional receiver problem, with existing bits preserved on ties.

For a given hidden address, write $a_y=S_y+1$ and $N=\sum_c(S_c+1)$ for the active program. A Boolean output vector $v$ of mass $m$ yields per-example improvement $v_y\log(1+1/a_y)-\log(1+m/N)$. Summing the first term by the true class produces class benefits $A_c$, and summing the second produces a cost $D(m)$ independent of the selected classes. Choosing the $m$ largest $A_c$ maximizes $\sum_cv_cA_c-D(m)$ at that mass. Checking $m=0,\dots,C$ covers the full conditional problem. We checked both conditional optima against exhaustive fixtures. The experimental control applies a common finite-intervention mixer proposal before the two conditional fits and uses the same training cohorts as the simultaneous reference.

| Frozen context | Best post-update fitting gain, ordinary / conditional | Selected independent gain, ordinary / conditional | Selected full gain, ordinary / conditional | Trials with positive full gain |
| --- | ---: | ---: | ---: | ---: |
| Intermediate width 202 | .001383 / .002919 | .000363 / .001974 | .000374 / .002259 | 5/6 vs. 6/6 |
| Mature fixed-width start | .000749 / .002125 | .000023 / −.000076 | −.000055 / −.000220 | 1/6 vs. 0/6 |

We record medians of the best fitting gain per update and medians of the selected snapshots across trials. The ordinary mature medians are over four trials with a selection-positive candidate. The conditional variant produced one in all six trials and all six harmed complete training CE.

The intermediate transfer result motivated one 15-epoch continuation. Both arms reset the prospective pool and observation clock at the same width-202 epoch-15 executable, then use identical seeds, orders, 16-candidate banks and eight-update publication. The conditional arm uses each fitted receiver and head for the next mixer's intervention estimates. Thus the sustained comparison includes adaptation of later mixers to earlier fits.

| Intermediate continuation | Added | Width | Training / validation accuracy | Training / validation CE | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary update | 202 | 404 | 70.87% / 70.74% | 1.58385 / 1.59022 | 44.8 |
| Conditional receiver and outgoing tables | 202 | 404 | 74.91% / 74.86% | 1.49643 / 1.50268 | 64.3 |

The conditional advantage survives later updates, with about 43% higher measured CPU cost. It remains specific to this intermediate starting program and fifteen-epoch budget. At the strong start, fitting the current minibatch better produced worse transferred corrections. The finite results support investigating where the conditional fit helps within prospective development and give no evidence for replacing unified simultaneous supervision throughout training.

## I. Synthesis and reproduction

Three separations matter. Temporary capacity improves the odds of finding a stronger developed function. Publication evaluates how that function changes the established classifier under new observations. Retirement changes the existing score field, which changes both the objective and the gains available to subsequent development. An early snapshot can fail approval while a later snapshot from that same stream succeeds in a frozen replay. A transaction with positive observed gain can still harm complete training loss. A better complete training CE can coincide with worse top-one decisions.

In count normalization, active vote mass and the new vote's label direction jointly set effective movement. Broader exploration found selective corrections with better transferred gain per vote. The bloated stream is an example where removing mass improves functional resolution. The mature checkpoint shows a separate difficulty, where measurable mass reductions and publication thresholds do little to create a new useful direction. The rank-one geometry limits each module's class directions but allows broad support and interacting internal edits. Exact conditional optimization helps when it improves transferred discovery, as it did in the intermediate control. Capacity and local optimality alone cannot establish sustained refinement.

The finite results leave two concrete tests open. Readiness could assess a developed window winner rather than the first useful fitting snapshot. Deletion in a mature classifier could use independently assessed proposals with better transfer while retaining a count-CE decision. The present unpenalized learner avoids a fixed complexity charge as an automatic upper bound on width.

The runnable MNIST implementation (historical path `experiments/step12c_learning.py`) defines the candidate, support, cap, and source settings. The frozen diagnostics (historical path `experiments/step12c_diagnostics.py`), geometry calculations (historical path `experiments/step12c_geometry.py`), and archive builder (historical path `experiments/step12c_analysis.py`) reproduce the numerical investigations and figures. The machine-readable archive (historical path `experiments/results/step12c/README.md`) contains the full candidate, transaction, and checkpoint records. The milestone tag is step12c-research.

From the repository root, use the local checksum-verified original MNIST training images and labels under `data/mnist`. The historical source checkpoints are already in the archive. This sequence writes fresh working files, assembles a separate reproducibility archive, and runs the test suite.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=artifacts/step12c-reproduction
while read -r condition epochs; do
    python -m experiments.step12c_learning --case "$condition" --epochs "$epochs" --destination "$work/runs" || exit
done <<'END'
window4 15
window16 100
window64 30
stream16 5
ready16 30
window16-long 15
window16-s43 15
window16-s44 15
ready16-s43 15
ready16-s44 15
warm-window16 15
warm-ready16 15
warm-ready-delete16 15
warm-pooled16 15
overgrown-ready16 10
overgrown-delete 10
overgrown-ready-delete16 10
intermediate-window16 15
intermediate-analytical16 15
END
for panel in early late deletion actual-removal analytical breadth; do
    python -m experiments.step12c_diagnostics --panel "$panel" --scratch "$work/runs" --output "$work/runs/$panel.json.gz" || exit
done
python -m experiments.step12c_analysis --source "$work/runs" --archive "$work/archive" --figures "$work/figures"
python -m unittest discover -s tests -q
~~~

For a staged run, rerun a condition using its original destination and a greater epoch budget. The runner loads its last complete epoch, including fixed candidate snapshots, active revision, RNG state, and assessment IDs. Analysis hashes the active training score arrays and final checkpoints. CPU times and file hashes that include recorded CPU times vary across executions.

The independent correctness tests (historical path `tests/test_step12c_transactions.py`) verify packed singleton effects, simultaneous score decomposition, invalid hypothetical scores, softmax and count Jensen bounds, exact conditional voting, assessment deduplication and invalidation, cache equality, checkpoint continuation, and validation isolation. Earlier Step 12.b tests cover isolated mixer, receiving, and output credit against the packed complete-program reference in both independent and collective contexts.

All 158 unit tests pass. Across 19 archived run endpoints, a separate packed circuit independently matched 64 training score rows per program, and reconstruction matched the full-training and validation CE, accuracy, margin, and vote mass. Every accepted assessed transaction passed its declared rule and the accepted transaction ledger reconciled with the final checkpoints. The window-4 replication exactly matches all first 15 Step 12.b epoch-level population metrics and widths. A real window-16 MNIST restart at epoch 15 reproduced the full epoch-16 training and validation metrics and all 108 substantive event records. Rebuilding the incumbent ranking cache accounted for 8,192 additional candidate-ranking example visits. The official test partition stayed unopened.
