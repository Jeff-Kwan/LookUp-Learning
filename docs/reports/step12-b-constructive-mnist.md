# Step 12.b — Constructive learning at scale, opportunistic incorporation, and semantic cancellation

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Constructive shallow LCL learns useful MNIST computations from an empty executable. The strongest sustained count learning came from two complementary controls. Independent prospective banks found better functions at the same published width, and an eight-update window selected useful corrections while allocating much less permanent capacity. Fast publication on the current minibatch often bought a strictly positive local gain while consuming a large amount of width for little improvement in full-training cross-entropy. On the mature warm start it made the full-training objective worse.

Softmax made exact semantic cancellation possible with ordinary Boolean votes. The algebra and the executable transformations passed independent tests. Naturally occurring opposing pairs were absent in the measured trajectories. Raw-softmax accuracy and population loss also separated. The loss rose substantially after its early improvement, including under windowed publication. The results establish sustained cold learning under count normalization and identify candidate discovery and population transfer as different problems.

## Architecture and protocol

One receiver row counts 784 independently programmable unary input LUTs and indexes a 785-entry receiving LUT. Ten outgoing unary LUTs expose its class votes. Active votes add exactly as integers. The study appends complete modules and trains only the temporary bank. One module has 2,373 editable bits. The sign learner derives every simultaneous flip from the same frozen execution, with a strictly positive sum of current example gains and no retained evidence moments.

MNIST uses the original checksum-verified training images and labels, grayscale threshold 128, and the existing stratified split with seed 42. The fitting partition has 55,000 examples and validation has 5,000. Epochs shuffle those same training indices with seeds 4201 onward, batch size 512, and the ordinary final short batch. The official test archives are unopened. All candidate rankings, incorporation decisions, and frozen assays use designated training examples only. The exact published model is scored on both complete partitions at each epoch boundary. The empty program predicts a uniform distribution and assigns tied predictions to digit zero, yielding 9.87% full-training accuracy.

The primary resource cap is logical width 4,096. A whole accepted bank may cross it before training stops. The extended single-publication count condition uses a cap of 8,192. The archive distinguishes attempted epochs from complete epochs, exact crossing widths from epoch-end widths, and caps from optimization stalls. The original width-128 and width-512 fixed learners remain archived. Their training and validation values use the same split. The width-512 count control used the same minibatch size and order. The historical raw width-128 control used batch 128, so equal epochs mean equal example exposure and different minibatch opportunities.

### Publication and temporary population

The streaming rule compares pre-update and post-update candidates on the current batch and immediately publishes the best useful candidate. If an independent population supplies several useful candidates, ordinary streaming publishes one. Unselected candidates keep their new tables and continue for at most eight updates. All gains are recomputed against the new active program on the next step. The union control evaluates the complete set of useful standalone corrections together, then falls back to the best singleton if the joint gain fails.

Collective development exposes all prospective modules to the same working classifier. Independent development vectorizes a candidate axis and develops each module against the sum of its own votes and the same active score array. The latter removes cross-candidate interference during evidence calculation. The three table families within one receiver can still interfere in a simultaneous update. Each archived event records whether the post-update candidate lost a positive pre-update gain.

The window rule retains the best snapshots across eight updates and ranks all of them on one declared training comparison cohort for that window. A matched first-positive control uses the same fitting batches and the same comparison cohort at each step. We ran both a fixed 512-example comparison cohort and a rotating cohort schedule. The rotation shuffles training indices with seed 12902 and moves to the next 512-example cohort at each global eight-update boundary, including windows crossing epoch boundaries. The window search can exploit repeated comparison examples and pays for every such visit. A sampled correction is also evaluated on a fixed training probe after excluding examples used in the current fitting and comparison batches.

## A. Early discovery and publication

The entries below show the count objective. At the five-epoch budget the large collective and union arms already met their width limits partway through epoch three.

| Condition | Epoch or cap point | Logical width | Full-train / validation accuracy | Full-train / validation CE |
| --- | ---: | ---: | ---: | ---: |
| Streaming single | 5 | 540 | 23.42% / 22.60% | 2.27265 / 2.27359 |
| Streaming collective, $k=4$ | 5 | 2,160 | 19.23% / 19.00% | 2.27032 / 2.27145 |
| Streaming independent, $k=4$ | 5 | 540 | 45.27% / 44.32% | 2.22171 / 2.22333 |
| Streaming independent, $k=16$ | 5 | 540 | 61.64% / 61.04% | 2.05809 / 2.06053 |
| Streaming independent, $k=64$ | 5 | 540 | 69.25% / 68.92% | 1.76585 / 1.77243 |
| Streaming collective, $k=16$ | Cap in 3 | 4,110 | 19.95% / 19.52% | 2.26990 / 2.27119 |
| Streaming independent union, $k=16$ | Cap in 3 | 4,096 | 18.93% / 18.72% | 2.26961 / 2.27097 |
| Fixed-cohort first positive, $k=4$ | 5 | 163 | 43.83% / 43.74% | 2.08227 / 2.08493 |
| Fixed-cohort eight-step window, $k=4$ | 5 | 66 | 45.56% / 45.68% | 1.95297 / 1.95575 |
| Rotating-cohort first positive, $k=4$ | 5 | 280 | 49.95% / 50.00% | 2.16211 / 2.16468 |
| Rotating-cohort eight-step window, $k=4$ | 5 | 66 | 44.03% / 43.30% | 2.04752 / 2.05244 |

Learning with independent candidates was more effective than collective training at matched temporary width. At $k=4$, both streaming modes saw the same number of example batches and touched the same number of adjustable entries per update. Selecting one independent candidate used one quarter of the published width and more than doubled validation accuracy at epoch five. The 16-module independent population similarly improved classification; its union control usually threw the independently found corrections into the same executable and exhausted capacity early. Evaluating the union guaranteed its gain on that batch, while the population loss stayed close to the uniform baseline. Increasing independent population size from four to 64 at width 540 strongly improved early prediction, though it processed many more example–candidate pairs.

Fixed-cohort matching separates an exposure change from publication timing. The eight-update window preserved useful intermediates, published fewer modules, and gave lower CE on both complete partitions. Rotating-cohort matching tested the same timing comparison without basing every selection on the very same 512 patterns. The first-positive arm had higher early accuracy, while the window achieved substantially better CE for its width and kept improving accuracy over longer budgets. The window incurs more candidate evaluations and can delay publication of a useful function. A single comparison-initialization control with random outgoing and midpoint receiving tables measures how much the stream can obtain from the draw itself. The archived per-family signatures distinguish output-only changes from developed mixer and receiving functions.

Randomized streaming at five epochs reached 48.53% / 48.10% and CE 2.19269 / 2.19442. It published 1 of 527 modules with their original bit words. The rotating count window published 0 unchanged draws over its full horizon. Its family signatures identify 0 output-only and 1,219 all-family modules. Bit signatures record how a candidate changed from initialization and the probe separately measures its expressed behavior.

## B. How long does learning continue?

Fixed width 512 reached 91.03% full-training and 90.06% validation accuracy at epoch five, then 91.74% and 90.04% at epoch 15. Train/validation count CE improved from 0.62864/0.65465 to 0.58256/0.61629. This archive shows a validation accuracy plateau over that interval and continued population loss improvement. It does not establish a fixed-width ceiling. The corresponding width-128 reference went from 88.64%/87.50% to 89.35%/88.02%.

Streaming count at $k=4$ kept improving classification from the early baseline, yet cross-entropy remained close to 2.22 by the initial width cap at epoch 38. That model attained 57.19%/56.72% accuracy. Its active score differences could improve the ranking while accumulating class votes at a rate that left the normalized predictive distribution diffuse. The published objective advanced very differently under delayed selection. The rotating count window reached width 796 at epoch 60, with 70.36%/70.00% accuracy and CE 1.78989/1.79608. It had accepted 796 of 3,240 instantiated modules. Longer and broader continuations are summarized alongside the archived fixed references.

| Count condition | Epoch | Logical width | Full-train / validation accuracy | Full-train / validation CE |
| --- | ---: | ---: | ---: | ---: |
| Streaming 4, extended cap | 15 | 1,619 | 53.54% / 52.12% | 2.22081 / 2.22247 |
| Streaming 4, extended cap | 30 | 3,235 | 57.40% / 57.16% | 2.21996 / 2.22127 |
| Streaming 4, extended cap | 60 | 6,465 | 59.04% / 58.40% | 2.21788 / 2.21947 |
| Streaming 4, extended cap | 77 (cap) | 8,192 | 59.21% / 58.20% | 2.21773 / 2.21926 |
| Streaming 16 | 15 | 1,620 | 67.87% / 67.56% | 2.02168 / 2.02552 |
| Streaming 16 | 30 | 3,240 | 71.75% / 70.78% | 1.99578 / 1.99972 |
| Streaming 64 | 15 | 1,620 | 75.24% / 75.06% | 1.69575 / 1.70414 |
| Rotating first positive | 15 | 850 | 58.71% / 57.68% | 2.14313 / 2.14583 |
| Rotating first positive | 30 | 1,663 | 64.60% / 63.90% | 2.13136 / 2.13336 |
| Rotating window | 15 | 201 | 59.74% / 59.52% | 1.93536 / 1.93987 |
| Rotating window | 30 | 402 | 64.85% / 64.60% | 1.86878 / 1.87418 |
| Rotating window | 60 | 796 | 70.36% / 70.00% | 1.78989 / 1.79608 |
| Rotating window | 100 | 1,305 | 72.55% / 72.98% | 1.73804 / 1.74390 |

The cap extension reproduced every selected executable and candidate fingerprint in the common 4,104-update prefix. The extension ended at width 8,192 with CE 2.21773 / 2.21926, quantifying the limited population-loss benefit of that stream after the first cap. The independent 64-module control reached 75.06% validation accuracy at epoch 15, having evaluated more temporary programs. The rotating window had 0 epoch-to-epoch training CE regressions across 100 epoch evaluations, with 72.55% / 72.98% accuracy at its final budget.

At epoch 15, the independent four-module seed confirmations gave count seed 43 52.47% / 51.42% and CE 2.21641 / 2.21793, count seed 44 54.48% / 52.92% and CE 2.22016 / 2.22233, raw seed 43 44.58% / 42.88% and CE 8.64633 / 9.35256, raw seed 44 43.10% / 41.52% and CE 9.11599 / 9.54729. Under raw softmax their CE increased substantially between epochs one and 15, as it did on seed 42. The rotating count window also improved its training objective on both additional seeds, reaching 59.00% / 58.10% accuracy and CE 1.97282 / 1.97230, 58.49% / 57.80% accuracy and CE 1.91541 / 1.91740 on seeds 43 and 44 respectively. The close training and validation accuracies of the main window run indicate limited fitting performance relative to the fixed references. A large training-to-validation gap is unnecessary to explain that difference.

The count warm run starts from the mature Step 12.4 width-512 seed-42 epoch-15 model, using the same objective. Exact count consolidation shrank the initial executable to 421 modules with all scores preserved. Thirty streaming growth epochs accumulated 2,412 accepted modules. Train/validation accuracy fell from 91.74%/90.04% to 90.46%/88.74%. Count CE rose from 0.58256/0.61629 to 1.28870/1.31348. Only 7 of 105 sampled warm incorporations improved the separate training probe. The rotating-window count run improved its separate probe on 38 of 47 sampled incorporations. This is an observed deterioration under ordinary local publication, even though the warm start's score function remains a summand. It separates protecting old computation from protecting the normalized behavior of the total program.

![Full-training and validation trajectories for count and raw softmax](figures/step12b-learning.png)

Solid lines show full-training metrics, dashed lines show validation, and dotted lines show the historical fixed-width training references.

## C. Finite evidence and accessibility

For count probabilities, $a=S+1$, $N=\sum_c a_c$, and $p=a/N$. A nonnegative addition $R$ of mass $M$ yields the mixture

$$
p'=(1-\lambda)p+\lambda(R/M),\qquad \lambda=\frac{M}{N+M}.
$$

When $M=0$ the prediction is unchanged. Predictive TV is exactly $\lambda D_{\mathrm{TV}}(p,R/M)$ and at most $Ck/(N+Ck)$. Count class ratios for a hard-label loss comparison are formed from exact integer products. They support cancellation-aware logarithms and an exact rational-product comparison near a numerical tie.

For raw softmax the same addition yields $p'_c=p_c e^{R_c}/\sum_jp_je^{R_j}$. Force one receiver to hidden zero, with class scores $S^{(0)}$ and output delta $\Delta=v(1)-v(0)$. Subtracting the two categorical losses gives

$$
q=\sum_c t_c\Delta_c-\log\!\sum_c p_c^{(0)}e^{\Delta_c}.
$$

For a single class displacement $\delta$, the denominator change isolates the term for that class, giving $t_c\delta-\log(1+p_c\operatorname{expm1}(\delta))$. Count and raw wishes feed the same addressed mixer, receiving, and head visit reductions. Exact-score probes independently flip each programmable entry and re-execute the complete classifier for both shared and independent working contexts.

Raw evaluation sets the true logit to zero by subtracting it from every class, then computes stable differences of the two log partitions. Cancelling integer exponent terms are combined before evaluating small residuals. Near aggregate ties, exactly reversed class-gap states cancel and remaining log partitions are checked with Decimal. Wide floating-point evaluation is used for representable effects below binary64 range. The independent scalar fixture resolves a true-class-saturated row with a roughly $10^{-431}$ nonzero gain. A common offset produces a genuine zero. Stable evidence at a tiny scale remains distinct from the practical question of finding interventions that transfer across minibatches.

Binarization produced 54,985 distinct training codes over 55,000 examples. Eleven codes repeated and none had conflicting labels. Across training and validation together there were 59,984 distinct codes and 12 repeated codes, with no conflicting labels. One encoded code crossed the training/validation boundary. Identical codes would force identical predictions. With conflicting labels the minimum attainable empirical error would have at least the summed minority-label counts, and conditional target entropy would lower-bound CE. Integer softmax gaps could impose an additional lattice restriction on those conditional distributions.

The matching-bit construction realizes a single-pattern receiver by using identity or complement at each input and activating at count 784. A vote for the pattern's correct class strictly improves either loss at every finite score state where there are other classes. Repeating such votes eventually attains perfect hard-label classification on a consistent finite population, and arbitrarily low CE is possible.

A full-support initializer makes every particular legal module occur with positive probability. An almost-sure discovery statement needs indefinitely repeated exploration and a positive lower bound on the conditional probability of proposing and actually inspecting that singleton. A convergence statement additionally needs a publication policy that takes at least its exhaustive gain when it is sampled, exact gain decisions, and an unbounded width budget. Under these assumptions, if mean CE remains at least $\delta>0$, some row has $p_y\le e^{-\delta}$. Its correct-class raw vote then has a uniform positive gain. Its count vote has gain at least $a/(b+t)$ at attempt $t$ for positive constants $a,b$ when at most a fixed number of modules can be added per attempt. In the count case the conditional expected weighted sum of these opportunities diverges, while the weighted deviations have summable variances. Such a persistent positive CE floor is incompatible with bounded total improvement. Full support alone does not give that result. The experiment's zero-contribution initialization, changing minibatches, finite histories, and resource caps differ from the assumptions.

The frozen assays test useful legal corrections at actual trained checkpoints. Each attempt trains four independent candidates against exactly one immutable score function for eight training batches. Candidate selection and a second training probe use disjoint reserved cohorts. Entire training-domain gain is measured for the earliest useful candidate and the best snapshot. This tests both whether useful additions remain available and whether prospective discovery reaches them. An explicit correct-label pattern vote supplies the corresponding existence check and is never incorporated into the training runs.

| Frozen score context | Useful first snapshot on comparison | First snapshot helped full training | Best window snapshot helped full training | Median first → best step |
| --- | ---: | ---: | ---: | ---: |
| `count-empty` | 16/16 | 12/16 | 15/16 | 2.5 → 5 |
| `raw-empty` | 16/16 | 11/16 | 15/16 | 2.5 → 6 |
| `count-single` | 16/16 | 12/16 | 16/16 | 1 → 4.5 |
| `count-independent64` | 13/16 | 9/16 | 11/16 | 5 → 7 |
| `count-rotating-window4` | 14/16 | 5/16 | 8/16 | 3 → 5.5 |
| `count-warm4` | 11/16 | 4/16 | 6/16 | 4 → 5 |
| `raw-independent4` | 16/16 | 13/16 | 9/16 | 1 → 5 |
| `raw-rotating-window4` | 16/16 | 1/16 | 3/16 | 1 → 5 |
| `count-independent4` | 16/16 | 9/16 | 16/16 | 1 → 5.5 |

In the frozen raw stream, ranking more snapshots improved the designated comparison criterion while reducing the number of trials with a positive full-training gain. Likewise, a new snapshot could destroy an already beneficial candidate during a simultaneous update. The 100-epoch count window logged 3,970 such pre-to-post reversals among its individual candidates. The pre-update score check preserves those opportunities for selection on the current cohort.

The legal single-pattern vote improved full-training CE at every tested start. Candidate access therefore persisted in the strong theoretical sense even on deteriorating warm and raw trajectories. The assays quantify how frequently the actual discovery procedure found corrections whose gains transferred beyond the selection cohort.

## D. Softmax cancellation and effective smoothness

Semantic negation complements every ordinary outgoing unary entry, leaving mixer and receiving tables unchanged. Componentwise $F+\overline F=\mathbf{1}$. A negatively signed contribution to reference class $c$ is therefore represented by the complementary votes to the other classes, up to a common offset. A prospective $\overline F+G$ changes logits by $-F+G+\mathbf{1}$, giving exactly the distribution of replacing $F$ by $G$. The tests construct that replacement and verify its complete class differences on a Boolean cube. The learner does not search over active modules for directed replacements.

The consolidator groups exact affine counts, including constant mixer locations with the same total offset. Each count's complete reachable integer range follows from the numbers of negative and positive coefficients. Removal of class-common votes at a hidden address is an input-dependent common shift. Hidden predicate complementation swaps its two outgoing rows. After that canonicalization, two relative contribution functions can be matched exactly as opposites. For a shared count, subtracting the minimum vote total at each address preserves every class difference. Level sets re-express the remaining nonnegative integer tables, with compatible receiver predicates shared across classes. Constant totals are packed after removing their common part. Count consolidation retains the full integer totals, including all repeated votes. Equality of class differences also preserves the gain of every future unchanged additive correction.

The softmax window reached 42.44%/42.24% accuracy and raw CE 1.79526/1.81576 at epoch five. At epoch 60 it reached 47.10%/45.44% and raw CE 4.65617/4.93616. It continued to add locally accepted corrections through a substantial population-loss regression. The raw streaming conditions grew more rapidly and showed the same loss direction. Accuracy and CE here describe different behavior under large relative scores. The training loss itself rose sharply, so the regression extends beyond a training-to-validation gap. The observed logit ranges stayed well within the numerical range checked by the implementation.

There were no naturally discovered opposing pairs in the selected full-semantic runs. The 60-epoch raw window had one recorded class-common address removal. Its 787 accepted modules produced width 772. Zero and constant effects made up the savings beyond any remaining class-common removal. The basic softmax arm uses zero deletion and exact constant packing alone. The full arm additionally permits all the above softmax transformations. The measured opportunity for canceling previously useful computation was very small. The gap between algebraic expressiveness and discovery remains open. Further, a width-$w$ ordinary model always has $\max_{x,c,d}|S_c(x)-S_d(x)|\le w$. Joining two semantically inverse modules can remove representational redundancy but cannot remove the capacity requirement of genuinely large class differences.

By epoch 30, the full-semantic streaming arm reached 50.61% / 47.72% accuracy and CE 10.72090 / 12.04617 at width 3,222. The basic streaming arm reached 50.61% / 47.72% and CE 10.72090 / 12.04617 at width 3,231. The full-training logit span at the raw-stream endpoint was 176, and 40.82% of examples had correct-class probability at least 0.999. Independent high-precision tests verified much smaller numerical effects than those implied by this logit range. The full and basic stream trajectories matched all 3,240 candidate updates and publications. Exact common-constant removal saved the full arm 9 extra logical modules at that identical behavior.

![Predictive displacement, growth, and early comparison at different widths](figures/step12b-dynamics.png)

| Policy and span | Median active mass $N$ | Median new mass $M$ | Median $\lambda$ | Median of sampled mean TV |
| --- | ---: | ---: | ---: | ---: |
| Count stream, first five epochs | 918.447 | 3.37109 | 0.00374435 | 0.00215737 |
| Count stream, last five epochs | 25615.4 | 3 | 0.000115601 | 7.99791e-05 |
| Count window, first five epochs | 80.3613 | 0.828125 | 0.0106056 | 0.00756574 |
| Count window, last five epochs | 469.252 | 0.09375 | 0.00020562 | 0.000111594 |
| Raw stream, first five epochs | — | — | — | 0.058578 |
| Raw stream, last five epochs | — | — | — | 0.016213 |
| Raw window, first five epochs | — | — | — | 0.0308244 |
| Raw window, last five epochs | — | — | — | 0.0399245 |

Count movement depends on actual vote mass. In the stream the growing denominator strongly reduced the typical magnitude of accepted changes. The count window also found larger, better-developed moves at much lower active mass. For raw softmax, a common boost to all classes leaves the effect of a unit gap exactly unchanged. Any observed change in TV over epochs reflects changing relative predictions and selected corrections.

## E. Costs and limits

A training score cache contains 550,000 int32 values, about 2.2 MB, plus the 172.48 MB FP32 training encoding used for exact small-coefficient contractions. Each publication evaluates only its appended votes to update that cache. For raw softmax, the stored array is in the class-zero gauge. It equals the complete executable's exact score differences, including after semantic consolidation. Full cache equality is checked at the staged budgets and on a fixed training probe at intervening epochs. Validation executes the complete published program. Full-fit metrics read the complete current training cache.

Learning with one, four, 16, or 64 temporary modules edits at most 2,373, 9,492, 37,968, or 151,872 bits. The stored adaptive moment arrays consume zero bytes. The archived pending bank, RNG, and best-window snapshots have separate sizes. A fixed width-512 statistical reference has 1,214,976 editable entries and a 12,149,760-byte moment representation. The smaller plastic population is a reduction in editable scope. Total constructive cost includes repeated candidate forwards, exact evidence, score-cache writes, consolidation, and cohort comparisons, and scales differently. The archive reports stage CPU time, validation, diagnostics, checkpoint writing, peak RSS, serialized bytes, algebraic distinct contribution keys, and exact-save widths.

| Condition at final budget | Instantiated / accepted / expired | Fitting examples | Candidate scoring visits | CPU seconds | Inference per 512 examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| `count-independent4-large` | 9,457 / 8,210 / 1,244 | 4,182,560 | 33,460,480 | 407.9 | 196.16 ms |
| `count-independent64` | 13,565 / 1,620 / 11,889 | 825,000 | 105,600,000 | 174.9 | 34.83 ms |
| `count-rotating-common4` | 2,453 / 1,689 / 761 | 1,650,000 | 13,271,040 | 89.8 | 32.80 ms |
| `count-rotating-window4` | 5,400 / 1,305 / 4,095 | 5,500,000 | 63,590,400 | 251.7 | 27.04 ms |
| `count-warm4` | 3,057 / 2,412 / 642 | 1,650,000 | 13,200,000 | 108.3 | 57.35 ms |
| `raw-independent4` | 3,899 / 3,240 / 656 | 1,650,000 | 13,200,000 | 152.0 | 67.45 ms |
| `raw-rotating-window4` | 3,240 / 787 / 2,453 | 3,300,000 | 38,154,240 | 202.5 | 13.83 ms |

One prospective count update allocated a peak of 10.89, 11.40, 13.43, and 21.57 MiB for banks of 1, 4, 16, and 64 modules, respectively, excluding the caller's fixed arrays and native BLAS workspace. The full-semantic raw stream had 30 epoch-to-epoch full-training CE regressions across 30 evaluations. This loss reversal was observable without using validation for training decisions. Candidate scoring visits charge each compared executable even when the score array can be reused. The timed cache maintenance is separate from those visits. The final count window has 1,305 distinct algebraic keys and 1,299 distinct vote functions on its fixed 512-example probe. Probe equality is empirical; exact consolidation uses identities valid over the Boolean domain.

The principal conclusion is about learning dynamics. The successful count-window trajectory gives evidence of continued discovery rather than an immediate floor. Broader temporary exploration can improve the accepted corrections even at matched published width. Current-batch acceptance alone was a poor filter for full-distribution improvement, especially for refining an already good program or learning with raw logits. There was no observed remedy from semantic cancellation in these naturally discovered programs. Width caps, a single dataset split, selected seeds, and the finite windows bound the empirical claims.

## F. Reproduction and verification

The MNIST runner (historical path `experiments/step12b_learning.py`) defines all named conditions and exact seed, cap, split, and publication settings. The array evidence (historical path `lcl/constructive_scale.py`) and incremental consolidation (historical path `lcl/semantic_consolidation.py`) keep ordinary LCL inference. The analysis driver (historical path `experiments/step12b_analysis.py`) packs accepted and rejected candidate records, checks saved executable scores via independent packed execution and complete population metrics, and regenerates the figures and frozen assays. Machine-readable archive (historical path `experiments/results/step12b/README.md`)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
export MPLCONFIGDIR="$work/matplotlib"
while read -r condition epochs
do
  python -m experiments.step12b_learning \
    --destination "$work/runs" --case "$condition" --epochs "$epochs" || exit
done <<'CONDITIONS'
count-single 5
count-collective4 5
count-collective16 5
count-window4 5
count-common4 5
count-random4 5
count-union16 5
count-independent4 60
count-independent4-large 100
count-independent16 30
count-independent64 15
count-rotating-common4 30
count-rotating-window4 100
count-rotating-window4-s43 15
count-rotating-window4-s44 15
count-warm4 30
count-independent4-s43 15
count-independent4-s44 15
raw-independent4 30
raw-basic4 30
raw-rotating-window4 60
raw-independent4-s43 15
raw-independent4-s44 15
CONDITIONS
python -m experiments.step12a_learning --panel single --destination "$work/reference12a"
python -m experiments.step12a_learning --panel compression --destination "$work/reference12a"
python -m experiments.step12b_analysis --source "$work/runs" \
  --archive "$work/archive" --figures "$work/figures" --reference-replay "$work/reference12a"
python -m unittest discover -s tests -q
```

Rerun a condition using the same scratch destination with a later budget to resume from its exact RNG and prospective state at the most recent epoch checkpoint. The replay verifies pre/post selection, candidate expiry and gain invalidation after publication, frozen active computation, no validation influence, dynamic insertion, and exact compression identities. The control archive supplies full dataset hashes, stage trajectories, and final checkpoint hashes. The version-control milestone is `step12b-research`. Independent verification tests (historical path `tests/test_step12b_constructive.py`)


A clean Step 12.a replay matched 9 numerical checkpoints across the single-bank and matched compression panels. Its full 100-checkpoint packed audit was also repeated. For Step 12.b, 23 final programs matched independent packed scores on the training audit batch and reproduced complete training and validation metrics. The archive contains exact executable snapshots for all 89 recorded width landmarks. The 150-test suite passed. A real MNIST continuation from the epoch-five checkpoint also exactly reproduced all 108 epoch-six candidate updates and the full-training and validation metrics.
