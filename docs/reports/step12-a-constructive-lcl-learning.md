# Step 12.a — Constructive LCL learning and semantic consolidation

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

A shallow LCL classifier can learn by developing a prospective correction while its published program stays frozen. From an empty program, that approach found exact parity and majority classifiers, useful predicates for the overlapping teacher, and good triangle and sinusoid approximations. The strict incorporation test eliminated oscillation in the published **exhaustive** cross-entropy. Prospective optimization could still be destructive. With 16-module banks, the inertia-free learner published nothing on majority or the overlapping teacher from zero-contribution initialization. The (H=2) control incorporated useful banks quickly on both. One- and four-module sign learners managed useful discovery on several tasks without moment history.

The most substantial compression opportunity was deleting silent modules inside accepted banks. A 128-module teacher executable became a 26-module executable with identical integer scores. Warm additive refinement approached the triangle encoding floor, though fixed-width module composition came closer with less computation and no growth. On the overlapping teacher with incomplete observation, development accuracy reached 100% and withheld accuracy was 50% at both reported budgets. The incorporation test guarantees descent on the examples it examines.

## A. Executable and objective

Each module consists of the original unary mixer row, a freely programmable count-indexed receiving LUT, and one unary output word per class. A class score is the integer sum of those unit votes. The input and class dimensions are fixed. The initial program has zero modules and uniform add-one predictions. Active and prospective parameters occupy separate executables. The trainer holds a read-only active score array for the fixed dataset and executes only the candidate modules during fitting and selection. Acceptance appends ordinary modules and adds their exact score contributions to the cache. The original model is a prefix in every uncompressed warm and repair run.

The published objective uses smoothed scores (a_c=S_c+1), (N=sum_c a_c), and (p_c=a_c/N). For a prospective module with output vectors (v(0),v(1)), force its feature to zero to obtain (a^{(0)}) and (N^{(0)}). With (Delta=v(1)-v(0)), the hidden wish is the exact isolated loss reduction from forcing one in that same context,

[
q=sum_c t_clog!left(1+rac{Delta_c}{a_c^{(0)}}
ight)
  -log!left(1+rac{sum_cDelta_c}{N^{(0)}}
ight).
]

The mixer bit at source (j), address (a), changes its count by ((1-2b)mathbf1[x_j=a]). Its evidence is (q) times the resulting change in the receiving output. A receiving bit uses (q(1-2T[k])mathbf1[s=k]). Output entries use the complete loss difference for an isolated unit score change at the visited address. All three families use the combined active and prospective scores. The vectorized count kernel returns exact integers. Bounded contractions can use FP32 where every product and partial sum is exactly representable. Integer checks cover the larger score sums and products used in comparisons.

Both learners start with ordinary random unary input words, an all-zero receiving LUT, no votes at hidden address zero, and at least one class vote at address one. All entries are editable. The sign learner sums the per-example improvement of flipping each bit and simultaneously flips all entries with a positive sum. Close FP32 comparisons re-evaluate the complete isolated score change. The (H=2) learner uses the archived example-level signed and squared moments with a current positive-evidence gate, resetting the moment pair on a committed bit. It starts fresh for each bank. Every proposal originates from one frozen trace, which is recomputed after committing the batch.

For each attempt we score the initialization and every updated candidate. We retain the candidate with the largest measured development gain, keeping the earlier state on a tie. At the end of the attempt we recompute its gain on the designated incorporation set. Hard-label comparisons near ties resolve the sign by comparing products of exact integer ratios. Soft comparisons use cancellation-aware log ratios and 64- and 128-digit Decimal checks near ties. Unresolved signs abstain. We keep complete trajectories for discarded banks as well.

The primary tasks are exactly the Step 12.6 and 12.7 64-row populations. Majority, parity, and the overlapping teacher occupy the six-bit cube. Triangle and sinusoid use the same 64 real abscissae, 15 thermometer bits, and two-class soft targets. All realizations of the same thermometer code have the same executable output. The relevant population target for that code is the mean target distribution among those realizations.

## B. Discovery from an empty program

The initial comparison gave each candidate bank eight complete-domain fitting passes. We allowed 100 passes per condition and extended selected conditions to 300. Results at the exposure boundary show the most recent completed incorporation. An unfinished attempt is checkpointed so its eighth pass occurs at the same point after a resume. Logical width is capped at 128. Width records at 8, 16, 32, 64, and 128 are saved when the published program actually reaches those values. A 64-example fitting pass excludes candidate comparison work, which is charged separately in the archive.

The entries below show **accuracy or RMSE / count CE / logical width** at the first budget. Exhaustive training accuracy is the exact population accuracy. These runs have no independent validation set.

| Task | Bank size | Sign | (H=2) |
| --- | ---: | --- | --- |
| Majority | 1 | 92.19% / 0.28611 / 7 | 78.13% / 0.37391 / 6 |
| Majority | 4 | 92.19% / 0.32695 / 36 | 100% / 0.20109 / 36 |
| Majority | 16 | 65.63% / 0.69315 / 0 | 98.44% / 0.20461 / 128 |
| Parity | 1 | 50.00% / 0.69315 / 0 | 50.00% / 0.69315 / 0 |
| Parity | 4 | 100% / 0.40547 / 4 | 100% / 0.40547 / 4 |
| Parity | 16 | 100% / 0.28768 / 32 | 100% / 0.28768 / 32 |
| Overlapping teacher | 1 | 85.94% / 0.45553 / 9 | 81.25% / 0.52971 / 4 |
| Overlapping teacher | 4 | 89.06% / 0.47812 / 48 | 87.50% / 0.42063 / 28 |
| Overlapping teacher | 16 | 37.50% / 0.69315 / 0 | 90.63% / 0.36478 / 128 |
| Triangle | 1 | 0.10506 / 0.52946 / 6 | 0.10278 / 0.52984 / 6 |
| Triangle | 4 | 0.12367 / 0.53896 / 24 | 0.05430 / 0.50575 / 44 |
| Triangle | 16 | 0.15641 / 0.56267 / 16 | 0.04350 / 0.50101 / 128 |

The statistical 16-module runs hit the cap after 72 passes on majority and 64 on the teacher and triangle. The four-module majority runs reached widths 8, 16, and 32. The sign teacher reached width 8 with single modules and width 128 with four-module banks after 288 passes. The four-module (H=2) teacher reached 64 at pass 296. Single-module parity reached none of the milestones. Four-module parity accepted just one bank. Its first useful candidate appeared at pass 65, and the bank published at pass 72. Exactly one receiver implemented parity, up to complement. The three silent modules could all be deleted. The 16-module runs produced two copies of that same voting function. Both reached perfect accuracy before the second copy further reduced CE.

Parity gives a structural explanation for the single-module stall. If a mixer count ignores even one input bit, examples with that count are balanced across parity labels. At the uniform active program, the receiving sums on those addresses cancel. A constant output proposal also has balanced evidence. Repeatedly fitting the same inactive configurations therefore produced no movement. Exact analytical receiving and two-class output fitting also failed in the selected single-module parity run. The successful larger banks sampled more mixer configurations and contained a parity-capable receiver. Exact consolidation shows that one ordinary receiver was sufficient to represent the learned function.

The overlapping teacher grew varied predicates. By pass 300, the single-module sign run had accepted 18 banks, including 14 distinct new nonconstant vote functions and four repeated nonconstant votes. Its accepted receivers recovered teacher predicates up to complement in six bank incidences. The four-module sign run added 128 modules of which 70 were silent, eight constant, 16 repeated nonconstant, and 34 new nonconstant. Exact teacher-predicate matching and equality of vote vectors were checked on the complete cube. Added confidence votes and genuinely new functions both occurred.

![Published and prospective trajectories, parity, and triangle refinement](figures/step12a-learning.png)

Thin lines in the left panel trace each prospective development window. Thick steps show published CE.

## C. Prospective dynamics and the role of inertia

The 16-module sign and statistical teacher runs saw the same first frozen evidence. Fifty-seven of 112 receiving entries and 32 of 64 head entries saw nonzero per-example evidence. All 192 mixer entries were initially insensitive. The sign rule changed 20 receiver bits and 16 head bits at once. The statistical rule changed two receiving bits and no head bits. By pass 300 the sign arm had rejected all 37 complete attempts, with 190 harmful transitions among 296 complete-attempt updates. At the first exposure budget its worst working CE was 1.82792. The statistical arm incorporated its first attempt, found a useful candidate on the first update, and published eight useful banks in 64 passes. This was a collective-discovery failure under a sensitive initialization.

A single longer window of 24 passes left the same sign condition empty after four complete attempts. A randomized starting receiver and outgoing tables did produce eight accepted banks in 80 passes, reaching 78.13% at width 128 and CE 0.52670. That control changes the starting computation as a whole, including candidate zero in the selection window. Together the two controls distinguish the failure of the zero-contribution large-bank dynamics from a universal failure of sign-only development.

Smaller banks made statistical history optional in several cases. At 300 passes, the single-module sign teacher reached 87.50%, CE 0.40435, and width 18. The corresponding (H=2) arm reached 85.94%, CE 0.46025, and width 9. The single-module sign triangle reached RMSE 0.04802 at width 19, compared with 0.06389 at width 15 with history. The sign teacher had ten harmful prospective transitions and repeated 223 executables within their attempts. The (H=2) teacher had zero harmful transitions and more repetitions. An unchanging executable can still accrue statistical support.

Seed confirmations at 43 and 44 gave the single-module sign teacher 92.19% and 89.06% accuracy after 300 passes, with CE 0.39833 and 0.39750. The corresponding (H=2) scores were 92.19% and 85.94%, with CE 0.41403 and 0.46697. Single-module sign triangle RMSE was 0.04401 and 0.04606, against 0.06725 and 0.06526 with (H=2). On four-module triangle banks at 100 passes, (H=2) had lower RMSE on all three seeds. On sinusoid, the sign learner reached RMSE 0.05536 with one-module banks and 0.04490 with four-module banks at the later budget. The corresponding statistical values were 0.07617 and 0.04863. These controls establish task- and bank-size-dependent value for history.

Intermediate snapshot selection mattered across policies. For example, 25 of 29 accepted four-module sign banks in the 300-pass cold triangle chose an earlier state over the last development state. The archive records positive candidates, repeated states, family-level evidence magnitude and coverage, and the bit words of every candidate. It also records occupied count addresses and module vote localization at incorporation.

## D. Effective smoothness and warm refinement

For each example and correction (R), let (M=sum_c R_c). When (M>0),

[
p'=rac{Np+R}{N+M}=(1-lambda)p+lambda r,qquad
r=rac{R}{M},qquad lambda=rac{M}{N+M}.
]

Subtracting (p) gives (D_{mathrm{TV}}(p,p')=lambda D_{mathrm{TV}}(p,r)). A zero correction leaves the prediction unchanged. Since (Mle Ck), TV is bounded by (Ck/(N+Ck)). We checked the identity and the width bound independently with random integer score vectors and across the saved incorporations. The denominator gains mass only where the selected executable votes. Appending silent modules raises logical width with no effect on this bound.

On warm triangle, the mean TV of the first and second halves of accepted moves fell from 0.00499 to 0.00165 for single-module sign development, and from 0.00895 to 0.00394 for four-module sign development. For the latter, smoothed mass rose from 67.16 to 78.20, mean new mass fell from 1.62 to 1.45, and the mean mixing coefficient fell from 0.02416 to 0.01839. Successful 16-module statistical banks gave 0.02685 and 0.00427 mean TV in their first and last two moves. The maximum class-width bound was loose throughout. The single-module sign arm abstained on 25 of 64 rows per accepted bank on average, compared with about 12 for four-module sign. Some later banks still moved predictions more than preceding banks. The mature teacher's first and last accepted banks had mean (lambda) of 0.01171 and 0.01515, despite rising active mass.

The warm triangle started from the exact width-64 seed-43 Step 12.6 pass-100 oscillation checkpoint. Its encoding-only floors are CE 0.498119 and RMSE 0.035493. The reference runs use the archived policies and original starting state. Additive methods keep the entire initial program frozen. Exact elementary descent is the offline reference.

| Warm triangle method | Fitting passes used | Width | Mean added vote mass | RMSE | CE above floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial checkpoint | 0 | 64 | 0 | 0.073228 | 0.011407 |
| Fixed simultaneous | 100 | 64 | — | 0.076595 | 0.011838 |
| Fixed module composition | 100 | 64 | — | 0.036007 | 0.000209 |
| Exact elementary descent, 33 edits | 34 | 64 | — | 0.035621 | 0.000064 |
| Sign, (k=1) | 300 | 92 | 17.25 | 0.038726 | 0.001469 |
| Sign, (k=4) | 128 | 128 | 24.56 | 0.037385 | 0.000916 |
| (H=2, k=4) | 136 | 128 | 11.44 | 0.037615 | 0.001107 |
| Sign, (k=16) | 100 | 64 | 0 | 0.073228 | 0.011407 |
| (H=2, k=16) | 32 | 128 | 12.75 | 0.038234 | 0.001335 |
| Analytical table control, (k=1) | 300 | 91 | 22.44 | 0.036832 | 0.000722 |

The analytical control first uses finite mixer interventions. For fixed mixers and output vectors, each count bin contributes an independent sum of wishes. Choosing the sign of that sum is the receiving-table optimum, keeping the current bit on a tie. We then re-execute the fitted receiver and enumerate the four two-class vote vectors independently at the two hidden addresses. This single-receiver control found the best additive triangle endpoint in this study, with 3,543 explicit gain comparisons. It retained the frozen prefix and reduced capacity relative to four-module sign growth. Its score still sat above fixed-width module composition.

The warm overlapping teacher started at 93.75% and CE 0.33463 with width 32. The sign learner with four-module banks reached 98.44% and CE 0.30283 after 100 passes at width 68. At 300 it reached CE 0.26795 and width 112, while accuracy fell to 96.88%. It accepted 20 of 37 attempts. Exact compression reduced the endpoint to 48 modules. The fixed module continuation reached 98.44%, CE 0.32030, and width 32 after 100 passes. A falling global CE allowed individual regressions even when the full domain was known. The last four-module triangle sign incorporation helped the population objective while worsening loss on 14 of 64 rows.

## E. Targeted repair with a frozen defect

We reused the Step 12.6 mixer, receiving, and head plants, the local changed specification, and the learned receiving plant. The known inverse or one-bit specification edit uses the archived reference. The starting defect stays present in the additive program. Region (R) comprises the initially broken or changed examples, and (K) is its complement. The three values per endpoint column are mean loss gain on (R), mean predictive TV on (K), and new classification errors on (K). The additions column shows uncompressed modules added in the one- and four-module arms.

| Frozen start | (lvert R
vert) | One-bit reference (G_R / D_K / 	ext{errors}) | Additive (k=1) | Additive (k=4) | Added modules (k=1 / k=4) |
| --- | ---: | --- | --- | --- | ---: |
| Mixer plant | 8 | 0.4055 / 0.0286 / 0 | 0.2231 / 0.0872 / 7 | 0.3361 / 0.0993 / 4 | 3 / 44 |
| Receiving plant | 10 | 0.4055 / 0.0519 / 0 | 0.3082 / 0.1151 / 4 | 0.4061 / 0.1230 / 4 | 6 / 32 |
| Head plant | 16 | 0.1823 / 0.0389 / 0 | 0.1823 / 0.0597 / 0 | 0.3938 / 0.1000 / 5 | 4 / 40 |
| Changed specification | 10 | 0.4055 / 0.0519 / 0 | 0.4603 / 0.1004 / 5 | 0.6149 / 0.1595 / 7 | 5 / 44 |
| Learned receiving plant | 1 | 0.0690 / 0.0111 / 0 | 0.0000 / 0.0004 / 0 | −0.0488 / 0.0171 / 0 | 1 / 32 |

The single-module head arm was the clean classification repair. It repaired all 16 region errors and preserved all classifications in (K) by pass 56 with three added modules. The single-module mixer and specification arms fixed their regions at the endpoint while introducing seven and five preservation errors. The four-module receiving arm cleared its region and introduced four errors in (K). The learned plant's one failing example remained wrong in both arms. Its four-module corrections abstained on 84.3% of (K) per event on average, yet its one target example lost confidence. Sparse behavior is compatible with poor targeting. The learner observed the ordinary domain CE throughout, with no repair mask or preservation penalty in its training or acceptance.

## F. Exact semantic consolidation

A receiver count function has the canonical form (b+sum_j w_jx_j), with (w_jin{-1,0,1}). The valid range is the whole interval between (b-#{w=-1}) and (b+#{w=1}). We drop zero-contribution modules and pack constant class-vote totals into (max_c A_c) constant modules. For a shared count function we sum the integer class tables over its valid count interval, then implement each class table with level sets (mathbf1[A_c[k]ge r]). At an address attaining its maximum, a class needs at least that many scalar Boolean unit votes. The level sets attain that bound. Identical or complementary predicates can share one physical receiver across compatible output classes. The result is used only if it lowers logical width. This establishes a scalar optimum for a fixed class table. The jointly packed multiclass representation has no corresponding optimality claim.

Algebraic comparisons cover all valid count addresses, including count addresses absent from the thermometer study. Independent packed execution also recovered the original integer class scores on each full study domain. The compression pass reduced width in 62 of the 100 checkpoint records, with some records continuing the same run. Fifty-five had zero removal and 19 had constant savings. No study endpoint produced a reducing shared-mixer replacement. The executable tests verify a shared-count case with different mixer words, complementary predicates, and a repeated vote whose multiplicity must survive.

The uncompressed and online-compressed runs of the 16-module statistical teacher had identical scores through pass 64, when the uncompressed run hit its width cap. Removing 102 silent modules reduced width 128 to 26, compact JSON from 3,258 to 733 bytes, and mixer entries per row from 768 to 156. There were 26 distinct domain contribution functions before compression including the zero function, and 25 afterward. In paired interleaved timing the domain inference took about 159 μs before and 89 μs after. The online-compression control used that same space to continue to pass 100. It accepted 176 of 208 instantiated modules and finished at width 32 and CE 0.33467, versus the uncompressed cap at CE 0.36478. Its width fell mainly through zero removal. The fixed width-32 simultaneous reference at 100 passes reached CE 0.33463 and 93.75% accuracy, compared with the compressed growth control's 90.63%.

Repeated votes have score multiplicity even if their receivers could be evaluated once. Parity's two repeated votes survive exact compression as two votes. In that case deleting 30 silent modules reduced width from 32 to two, which changed fewer wall-clock microseconds because the fixed executor overhead dominated. Compression cannot reduce a class score. Since one module contributes at most one vote per class and example, (wgemax_{x,c}S_c(x)). The cold 300-pass four-module sign teacher had a score lower bound of 40 and compressed from 128 to 55. The warm four-module sign triangle had a lower bound of 74 and compressed from 128 to 102. The distinction between allocated width, semantic functions, exact work, and latency becomes material when many votes repeat.

![Additive step sizes, online width, and training versus withheld accuracy](figures/step12a-dynamics.png)

## G. Observation, efficiency, and scope of the guarantee

The two observation controls use the seed-42 teacher and the four-module sign rule. The split permutes complete input codes with seed 12001. Stochastic development sees 40 codes, incomplete development sees a fixed 20 of those codes, both incorporate on the same 12 other codes, and both have the same 12 untouched evaluation codes. The incomplete condition leaves an additional 20 codes unseen. Training minibatches are size 16 and use the update clock with order seed 12002. We select snapshots on the development codes and test the selected candidate once on the incorporation codes. Diagnostics over the withheld cohort are replayed after the fitting budget closes.

| Condition | Fitting passes | Development accuracy / CE | Incorporation accuracy / CE | Withheld accuracy / CE | Full accuracy / CE |
| --- | ---: | --- | --- | --- | --- |
| Stochastic | 100 | 85.00% / 0.44569 | 83.33% / 0.43823 | 75.00% / 0.56230 | 82.81% / 0.46615 |
| Stochastic | 300 | 92.50% / 0.39284 | 83.33% / 0.39996 | 83.33% / 0.52682 | 89.06% / 0.41929 |
| Incomplete | 100 | 95.00% / 0.34357 | 75.00% / 0.55563 | 50.00% / 0.74008 | 68.75% / 0.55674 |
| Incomplete | 300 | 100% / 0.27338 | 83.33% / 0.50624 | 50.00% / 0.65187 | 76.56% / 0.48782 |

The extra 20 unobserved codes in the incomplete run finished at 65% accuracy and CE 0.59277. Across 13 stochastic and 14 incomplete incorporations, withheld CE regressed four and eight times respectively. Population CE regressed in four incomplete incorporations. Both 300-pass runs processed 19,200 fitting examples. Candidate selection processed 49,520 and 24,760 example visits and incorporation another 444 in each arm. The split-set results are one controlled sample of each regime. The large incomplete training-to-withheld gap demonstrates a transfer failure on this split even though development fit was complete.

### Separate cost comparisons

At equal fitting exposure, the 100-pass cold (k=4,H=2) triangle achieved RMSE 0.05430 with published width 44 and 7,232 selection example visits beyond the 6,400 fitting examples. The archived width-32 simultaneous learner reached RMSE 0.03799 at the same 6,400 fitting examples. At exactly width 32 and the same 72 fitting passes, the constructive learner's CE was 0.50801 and the fixed learner's was 0.49912. On the teacher, the (k=16,H=2) run's first width-128 point at pass 64 had CE 0.36478, while the fixed width-128 learner at that exposure achieved 0.25487. The capacity comparison uses allocated width before offline compression.

At roughly 0.19 CPU seconds, cold (k=4,H=2) teacher growth had CE 0.42063, compared with approximately 0.33 for the locally replayed width-32 module control inside that time budget. At the warm triangle's 100-pass envelope the four-module sign run used about 0.49 CPU seconds and 225 explicit gain comparisons. The module control used roughly 0.23 seconds and 169 comparisons while attaining lower loss. The exact elementary reference used 108,800 explicit comparisons across 34 passes. At a CPU budget of about 0.49 seconds its partial replay was at roughly CE 0.49901, with its better 0.49818 endpoint requiring about 1.8 seconds. All timed comparisons use CPU time on this host from saved executable replays and exclude external diagnostic, charting, and file-writing time. Costs on 64-example populations are sensitive to fixed Python and NumPy overhead.

Constructive training holds moments only for the editable population. The cold (k=4,H=2) teacher at pass 300 instantiated 152 modules, accepted 64, discarded 84, and left four in progress. Its 0.55 CPU seconds averaged about 8.7 ms per accepted module before deleting silent votes. Peak moment storage was 920 bytes, compared with 7,360 bytes for a fixed width-32 teacher. The sign learner has zero persistent moment arrays. The warm (k=4,H=2) triangle used 2,000 moment bytes and its fixed width-64 counterpart used 32,000. Checkpoints separately contain the RNG, current bank, best snapshots, and diagnostic history. The models carry just executable LUT words and their interface. Archived cost records and exact comparison points (historical path `experiments/results/step12a/README.md`)

### What the guarantees establish

For any fixed exhaustive objective, if a candidate has strict gain (G>0), publishing it changes mean CE by exactly (-G). Each permitted compression leaves the entire integer score array invariant, hence leaves that new objective invariant. The resulting published CE sequence is strictly decreasing at accepted events. Rejected attempts leave it constant. Individual examples, classification accuracy, and withheld loss are unconstrained by that proof. Continued additions after perfect classification can further increase confidence and continue lowering hard-label CE.

For any Boolean pattern, use identity on its one bits and negation on its zero bits. Activate the receiver only at the full match count, and map one to a vote for that pattern's class with all other output contributions zero. From any starting program, repeated correct votes strictly increase that pattern's smoothed correct-class probability and leave other patterns unchanged. Finitely many votes overcome every conflicting score on a finite consistent hard-label task. For a soft distribution (t), choose class masses approaching (K t_c) as (K) grows by rounding and respecting each already present positive mass as a lower bound. The normalized masses converge to (t), and pattern-specific votes realize the additions independently. On a repeated encoding this statement applies to the encoding-conditioned target. The constructions establish existence and can require many votes.

The best soft correction can require multiple modules. On a one-pattern task with (t=(0.56,0.44)), the uniform start has no improving single-module vote vector among the four possibilities. A pair supplying total votes ((2,1)) moves the prediction to ((0.6,0.4)) and strictly improves CE. Existence of arbitrarily accurate additive approximations therefore leaves a discoverability question for finite search windows.

The observed limits are distinct. Inertia-free large banks can fail at discovery before the published model receives a single useful update. Small accepted moves can refine a frozen mature function, with a capacity cost relative to editing. Incomplete observation can accept in-sample corrections that fail to transfer. Exact consolidation recovers slack from silent and constant modules, but cumulative confidence votes impose a growing minimum width. The present results establish shallow constructive learning under exhaustive supervision and expose each of those limitations under explicit controls.

## H. Reproduction and verification

The implementation lives in [the shallow executable and prospective learner](../../archive/lcl/constructive.py), the exact consolidator (historical path `lcl/consolidation.py`), the experiment runner (historical path `experiments/step12a_learning.py`), and the audit and plotting driver (historical path `experiments/step12a_analysis.py`). Use NumPy and Matplotlib. The original task encodings, teacher programs, hard-label replays, and Step 12.7 results stay available through the Step 12.6 archive (archive path `experiments/results/step126-tasks/README.md`) and the tags `step126-research` and `step127-research`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
export MPLCONFIGDIR="$work/matplotlib"
for panel in single growth warm repair confirmation observation contingency compression
do
  python -m experiments.step12a_learning --panel "$panel" --destination "$work/runs"
done
python -m experiments.step12a_analysis --archive "$work/runs" --figures "$work/figures"
python -m unittest discover -s tests -q
```

The panel configs specify circuit seeds 42, 43, and 44, exact fork names and hashes, bank size, observation mode, fit budget, window size, and initializer. Each checkpoint contains all prospective executable snapshots, the selected index, accepted active executable, failed attempts, gain diagnostics, and resource counters. Mid-attempt checkpoints include moment state and the circuit RNG. Resume at 300 reuses the unfinished attempt from the 100-pass checkpoint. The standalone `*-active.json` files directly load with `ShallowProgram.from_payload`. A nonempty executable can also be exported to the ordinary packed classifier with `to_model()`. The version-control milestone is `step12a-research`. Run archive and file formats (historical path `experiments/results/step12a/README.md`)

The independent packed audit checked 1,866 completed attempt records across 100 checkpoints, including 1,768 exhaustive gain checks, 1,026 accepted records across all observation regimes, 261 warm and repair prefix checks, and all saved compressed score arrays. Longer checkpoints repeat earlier attempts in those totals. A fresh run matched all 100 checkpoint payloads after removing timing fields and all 68 standalone active executables byte-for-byte. Thirty-four same-host fixed-width reference replays matched their archived CE trajectories and final executable words. Unit checks compare every editable mixer, receiving, and head entry in two hard- and soft-target fixtures with independent full packed execution. They also check empty execution, dynamic insertion, unchanged active scores, soft-target coordination and ties, the additive TV identity, score-exact compression with retained multiplicities, disjoint input-code cohorts, diagnostic immutability, and mid-attempt checkpoint continuation. Constructive verification tests (historical path `tests/test_step12a_constructive.py`)
