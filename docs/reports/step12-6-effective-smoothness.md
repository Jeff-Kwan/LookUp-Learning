# Step 12.6 — Effective Smoothness and the Dynamics of Programmable Learning

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Step 12.5 showed that individually reliable credit can coexist with destructive collective changes. Here the shallow architecture removes approximate credit transmission between banks. Every hidden parameter acts through one receiver, so the relation between isolated evidence and exact classifier behavior is available directly. The investigation separates elementary resolution, the number of independent directions, the geometry of collective changes, and which changes ordinary statistical learning installs.

## A. Mathematical foundations

### Exact first differences

Let \(a_c=S_c+1\), \(N=\sum_c a_c\), and let \(q\) be the target distribution for one example. A hard label is a point mass. The loss is \(L(S)=\log N-\sum_c q_c\log a_c\). Every score is an exact integer and every loss reported by the assays uses FP64 or the independent higher-precision scalar reference.

Write \(d_{ci}=U^{\mathrm{out}}_{ci}(1)-U^{\mathrm{out}}_{ci}(0)\). For a mixer bit with current value \(b\) at input address \(a\) of variable \(j\), the count increment on the frozen example is \(\delta_p=(1-2b)\mathbf1[x_j=a]\). Its change in receiver \(i\) is \(T_i[s_i+\delta_p]-T_i[s_i]\). A receiving bit at \(k\) changes the same feature by \((1-2T_i[k])\mathbf1[s_i=k]\). Both give the class-score vector \(\Delta S_c=d_{ci}\Delta h_i\). An output bit of class \(c\), receiver \(i\), and address \(b\) changes only \(S_c\), by the signed visit indicator for that bit at \(h_i\).

The corresponding loss difference is

\[
\Delta L = \log\!\left(1+\frac{\sum_c\Delta S_c}{N}\right)
 -\sum_c q_c\log\!\left(1+\frac{\Delta S_c}{a_c}\right).
\]

The learner's terminal evidence compares the whole classifier with a given feature forced to 0 and 1. A mixer or receiving edit leaves that feature alone or toggles it. Multiplying the terminal wish by that exact feature change therefore gives the signed opposing loss reduction. Head evidence compares scores with the addressed contribution toggled and has the same interpretation. Soft-target evidence first combines the class-weighted changes for a **single observation**. The learner then accumulates the signed and squared values, preserving the within-observation cross terms. Equality holds in exact arithmetic. The training implementation holds evidence in FP32 with scaled moments, while the audit computes the same quantities independently.

### Exact second differences

For two mixer edits of the same receiver the mixed feature difference is
\[
K^h_{pr}=T[s+\delta_p+\delta_r]-T[s+\delta_p]-T[s+\delta_r]+T[s].
\]
A mixer and receiving edit of that receiver give \((1-2T[k])(\mathbf1[s+\delta_p=k]-\mathbf1[s=k])\). Different receiving addresses cannot both change the same currently visited address if the mixer is fixed. Two pure receiving edits therefore have zero mixed feature and score difference. Body edits of different receivers also add exactly in score space. A hidden edit and an output bit on the same feature can interact at the score level. The mixed contribution of the head bit is its signed difference in address visitation with and without the hidden change. Different receivers' hidden and output changes add. Output edits do not change hidden states, and pure output edits add exactly in score space. Opposite mixer addresses of the same input never co-occur on an example and therefore have zero mixed effect.

Boolean values imply \(|J^h|\le1\) and \(|K^h|\le2\). Opposite parity transitions realize the extremal second difference when both edits move the count and their union restores the original parity. Even when score curvature vanishes, smoothing and cross-entropy can couple additive score changes. In score coordinates,
\[
\partial_c\partial_{c'}L=-N^{-2}+\mathbf1[c=c']q_c/a_c^2.
\]
For two additive score changes \(u,v\), the loss mixed difference is the integral of \(u^\mathsf T\nabla_S^2 L\,v\) over the score parallelogram. Its absolute value is at most \(\|u\|_1\|v\|_1/N_{\min}^2+\sum_c q_c|u_cv_c|/a_{c,\min}^2\), where the minima are over that parallelogram. A score contribution absent from either edit cannot enter the corresponding class-specific term. The norm-denominator term can still couple their total vote changes. Disjoint examples yield zero mixed loss for a given context when neither edit creates a new effect of the other there.

### Multilinear description and a conditional descent certificate

Index a Boolean modification mask by its set of toggled coordinates. For \(F(z)=L(\theta\oplus z)\), the coefficient of \(\prod_{p\in A}z_p\) is
\[
a_A=\sum_{B\subseteq A}(-1)^{|A|-|B|}F(\mathbf1_B).
\]
Substituting at a Boolean vertex sums the coefficients of all subsets of its mask and recovers its loss. This inclusion–exclusion identity also gives uniqueness. In the extension, the probability of each vertex under independent \(\xi_p\sim\mathrm{Bernoulli}(z_p)\) yields the same polynomial by taking expectations of the monomials. The gradient at the origin is the isolated loss difference and the off-diagonal Hessian is the pairwise loss difference there. These are descriptions of Boolean interventions. The executed tables still contain bits.

Order the \(m\) proposed flips and telescope their sequential marginal gains. For flip \(j\), its marginal can differ from its frozen isolated gain by at most the sum of \(|K_{ij}|\) along the previously installed prefix. With a uniform valid bound \(\kappa\) at all these intermediate states,
\[
|G(P)-\sum_{p\in P}G(p)|\le \binom{m}{2}\kappa.
\]
If the isolated sum exceeds the right-hand side, the proposal improves the objective. Summing verified pair-specific maxima is tighter. One can also use the exact structural zeros and additive-score bound above. The measured subcube certificates check every applicable context inside the named cube. Sampling a few pairs at the origin establishes neither the required uniform bound nor a descent guarantee elsewhere.

### Functional resolution and redundancy

For new scores \(S'=S+\Delta S\), write \(D=\sum_c\Delta S_c\). Under valid integer votes,

\[
p'_c-p_c=\frac{\Delta S_c-p_cD}{N+D}.
\]

Adding one vote to \(c\) gives \(D_{\mathrm{TV}}(p,p')=(1-p_c)/(N+1)\). For a general edit, expand using the larger of \(N,N'\) as the denominator and use \(|D|\le\|\Delta S\|_1\) to obtain \(D_{\mathrm{TV}}\le\|\Delta S\|_1/\max(N,N')\). One hidden edit changes each class by at most one. Thus per-example resolution of that edit is bounded by \(C/N\) if the baseline mass controls the comparison. Lower-bounding the mass as width grows is an essential hypothesis. Even tiny probability movement can change loss appreciably if true-class probability is small. If probabilities on the target support stay above \(p_{\min}>0\) before and after, the log difference is bounded by \(D_{\mathrm{TV}}/p_{\min}\) per example because each coordinate changes by at most total variation.

Duplicating receiver and head modules \(r\) times multiplies integer scores and preserves score ranking. With add-one smoothing, the duplicate probabilities are \((rS_c+1)/(r\sum_k S_k+C)\). If original total votes are positive, one replica's edit moves probabilities at most on the order of \(1/r\). When total votes are zero this guarantee vanishes. Replicas' score directions are exactly parallel, and their probability directions are identical in the shared executable. Duplicates each have distinct hidden coordinates. The score Jacobian gains repeated columns and no new score rank. Replicas given the same history and examples can become eligible simultaneously. Editing every copy together generally produces a finite change even as the change from one copy shrinks.

### Verification before training

The independent packed executor checked every elementary entry and pair in the small oracle fixture. Scalar loss and local evidence checks cover hard and soft targets, and the scaled accumulators are compared with unscaled references. A complete five-bit cube verifies every Möbius coefficient, expected loss under independent Bernoulli masks, and the intermediate contexts used by the descent bound. Enumerated bounded three-class count vectors verify the total variation bound and single-vote identity. The duplication check verifies integer score scaling and correspondence of exact columns.

## B. Synthetic tasks and protocol

The fixed budget, declared before observing the learning outcomes, was 100 complete-domain-equivalent passes (6,400 examples) per primary run. The full architecture has six Boolean inputs for the discrete tasks and one programmable hidden bank. Strict majority uses counts \(\{4,5,6\}\), interval uses \(\{2,3,4\}\), parity uses \(\{1,3,5\}\), and the other symmetric task uses \(\{0,2,5\}\). A constructive width-eight program implements each target. The overlapping teacher counts majority on inputs 1–3, parity on inputs 4–6, and an interval on inputs 2, 4, and 6. Opposing unary votes implement the majority of the three features. The exhaustive target agrees with the packed teacher on every pattern. Training only sees the examples and their targets.

For continuous approximation, the triangular and shifted sinusoid targets use the same 64 inclusive grid points in \([0,1]\). Fifteen thermometer bits at \(j/16\), \(1\le j\le15\), create sixteen codes with four grid positions per code. The target row is \((1-f(x),f(x))\) and the predicted value is \(p_1(x)\). A per-code mean minimizes CE when its probability may vary freely. The attainable score lattice relaxes the model by letting each code pick independent integer scores from \([0,w]\). Its optimum adds the output-resolution floor to the encoding floor. These are lower bounds on achievable CE for any model of that width, since they relax executable requirements across codes.

Widths 8 through 128 share mixer, receiver and per-class head prefixes at a fixed seed. The main runs use \(H=2\) and a 64-example exhaustive batch. Three circuit seeds (42–44) vary the executable but not the target domain. Targeted comparisons use \(H=4\), shuffled batches of 16, and fixed incomplete domains. The Boolean incomplete split sets aside 32 distinct patterns. The continuous split holds out eight complete thermometer codes, preventing rows with the same encoding from straddling observed and unobserved domains.

A Boolean width-\(w\) network exposes \(23w\) editable bits. The continuous tasks expose \(50w\) bits. The statistical arrays take ten bytes per entry (two FP32 moments and one signed 16-bit exponent), excluding the Python objects, RNG, executable, and archive compression. There are no moments to allocate before the first observation. Peak runtime memory also includes the materialized evidence and temporary intervention arrays.

### Learning across all widths

The table shows mean full-domain count CE after 100 passes over the three circuit seeds.

| Task | Width 8 | Width 16 | Width 32 | Width 64 | Width 128 |
|---|---:|---:|---:|---:|---:|
| Majority | 0.2434 | 0.1694 | 0.1039 | 0.0628 | 0.0304 |
| Interval | 0.4598 | 0.3367 | 0.2699 | 0.1730 | 0.1205 |
| Parity | 0.3662 | 0.4055 | 0.2310 | 0.1352 | 0.0843 |
| Nonmonotonic symmetric | 0.4809 | 0.3153 | 0.2890 | 0.1817 | 0.0998 |
| Overlapping teacher | 0.4504 | 0.4026 | 0.3332 | 0.2765 | 0.2379 |
| Triangle | 0.5139 | 0.5056 | 0.4991 | 0.5022 | 0.4996 |
| Shifted sinusoid | 0.4216 | 0.4090 | 0.4011 | 0.3977 | 0.3973 |

Parity reached 100% behavioral agreement at every width in every seed. Width 16 ended with less vote mass and worse mean CE than width 8 at the same perfect accuracy. Majority was perfect on all runs from width 16. Interval and the nonmonotonic target reached that point on all runs at widths 64 and 128. The overlapping teacher averaged 83.33%, 86.46%, 95.83%, 97.40%, and 96.88% accuracy with increasing width. All three width-128 students had the same final accuracy while continuing to improve count CE. A known width-eight program fits this target exactly, so the narrow students' errors establish difficulty in discovering computation under this learner and budget.

At width 128, mean RMSE was 0.0416 for triangle and 0.0399 for sinusoid, from 0.0733 and 0.0743 at width eight. Irreducible RMSE from the input encoding alone is 0.03549 and 0.03964, respectively. The width-128 triangle seeds ended at RMSE 0.0358, 0.0357, and 0.0532. The first two were near the relaxed floor and the third retained larger errors despite the same capacity. The width-128 sinusoid runs reached a mean CE near the independently computed relaxation bound of 0.397075. The encoding contributes 0.00623 triangle and 0.00598 sinusoid excess CE over target entropy. Width-eight score quantization adds another 0.00345 and 0.01640, respectively. That quantization penalty falls to zero numerically for triangle at width 128 and below \(2\times10^{-8}\) for sinusoid. The per-width records include MAE, RMSE, maximum local error, entropy, and excess CE. The relaxed lattice grows from 55 distinct one-code probabilities at width 8 to 10,211 at width 128.

Selected continuations show why endpoints and objectives need to be separated. The width-32 interval seed made exactly one edit between passes 100 and 300, raising accuracy from 87.50% to 90.63%. The overlapping teacher rose from 81.25% to 85.94% at width 16 and from 96.88% to 98.44% at width 128 on seed 42. The width-64 triangle outlier instead moved from RMSE 0.07323 to 0.07968 despite 10,605 more edits. At the same initialization, \(H=4\) reached 0.03691 at pass 300. [Width trajectories](figures/step126-width-learning.png) · [Learning versus updates, edits, and CPU](figures/step126-cost-dynamics.png) · [Continuation trajectories](figures/step126-continuation-dynamics.png)

## C. Effective smoothness and redundancy

Naturally wider programs offered finer elementary predictive movements. Among seed-42 overlapping-teacher states matched **exactly at 90.625% accuracy**, the mean elementary TV was 0.02475, 0.00926, 0.00465, and 0.00175 at widths 8, 32, 64, and 128. Those states were first captured at passes 62, 55, 27, and 8. Width 16 did not attain that landmark in the initial budget. Mean smoothed vote mass was 6.03, 12.09, 27.09, and 81.69, and counts of individually useful flips with mean TV at most \(10^{-3}\) were 0, 3, 5, and 140. All four had probability Jacobian rank 64. Their energy-entropy effective ranks increased from 13.18 to 26.42, indicating a less concentrated spectrum within the same dimensional limit. The coarser pass-matched analysis similarly found rank near 64 on Boolean examples and 16 on the continuous tasks with sixteen distinct encoding codes. Absolute width does not count independent directions.

The matched triangle checkpoints span MAE 0.092–0.114 around the 0.11 landmark. Mean single-edit TV falls from 0.01661 to 0.00089 from width eight to 128, while the number of useful flips at TV at most \(10^{-3}\) increases across widths from 0, 0, 9, 115 to 675. Probability rank remains 16. Rank and the effective rank use uniformly weighted example coordinates, with the score and probability components flattened separately. The archived spectra and column-cosine summaries include results with and without zero columns. Hidden Jacobian rank counts receiver-coordinate directions separately. That quantity can grow even when the same parameter effects remain redundant in the readout.

Exact duplication makes the distinction sharper. Duplicating a random width-eight program sixteen-fold reduced mean TV of a nonzero single-copy edit from 0.02225 to 0.00236 and left score rank at 63. The fresh one-pass proposal went from 26 eligible edits at width 8 to 320 at width 128, with all corresponding copies agreeing within each duplicate model. Positive evidence could synchronize changes. Isolated gains summed to 1.045 at width 8 and 4.690 at width 128, while full joint gain went from +0.0360 to −0.5417 nats. Joint predictive TV rose from 0.401 to 0.607. In the learned width-eight teacher student, duplicated score rank stayed at 71, and single-copy active TV went from 0.02923 to 0.00278. One representative head edit had mean TV 0.00437 in one copy at width 128 and 0.05935 when all its copies flipped. Constructive and learned teacher states provided another control: both had zero eligible edits on the fresh one-pass probe at each replication factor, even when the FP64 assays found beneficial fine edits. The one-pass proposals retain the original support threshold, and every duplicate was an observation-only diagnostic.

Matched-fit landscape (archive path `experiments/results/step126-matched-fit-landscape.json.gz`) · Duplication and numerical floors (archive path `experiments/results/step126-redundancy.json.gz`) · [Natural width geometry](figures/step126-natural-geometry.png) · [Duplication figure](figures/step126-redundancy.png)

## D. Landscape evolution

The analyzed neighborhoods include all elementary edits at 70 frozen states, 6,092 stratified pair records, and 213 exact six- to eight-bit cubes. The pair strata overlap by design. Their metadata include families, shared receivers and active examples, selected status, and similarity of isolated effects. Among those pairs, 2,106 had zero score curvature and nonzero per-example loss curvature. Thirty-two reached the Boolean hidden-feature bound \(|K^h|=2\). Thirty-three exhibited destructive joint behavior and 44 improved jointly despite a nonpositive isolated sum. Ten pairs had two predictively inactive isolated directions and a nonzero joint loss effect. For example, two silent mixer flips in the seed-43 width-128 teacher initializer gained 0.00143 nats together.

The exact cubes cover 42,332 vertices and check 285,939 pair faces. Shapes include random bits, same-receiver and distinct-receiver subsets, mixed input/receiving/head bits, and selected learner proposals. Second order improved mean absolute multibit loss prediction in 192 cubes, worsened it in seven, and tied in 14. Across cubes the median error fell from 0.00174 to 0.00028. Over the examined masks there were 698 reversals of a positive isolated sum into a harmful joint effect and 579 complementary gains with a nonpositive isolated sum. Uniform curvature bounded all pair faces but certified just 4,834 of 11,014 beneficial vertices. Pair-specific face maxima certified 8,506. These are exact certificates inside the respective cubes.

The cube graphs contain strict and plateau-aware minima, monotonically accessible better vertices, and minimum maximum-loss paths. Five cubes required a positive barrier to reach any better state and eight required one to reach a cube optimum. A same-receiver cube at width 8 on the seed-42 teacher after pass 50 has 16 better vertices and a minimum barrier of 0.00590 nats. Such optima and barriers are relative to the stated bits and held-fixed context. They establish local accessibility limits for those contexts.

Specialization did not make all available moves uniformly finer. Seed-42 width-128 teacher mass fell from 114.875 at initialization to 22.766 including pseudocounts at pass 100, and mean elementary TV rose from 0.000743 to 0.004383. The maximum per-example isolated loss displacement grew from 0.02062 to 0.11778, even as best mean isolated gain fell from 0.00412 to 0.00275. The widest sinusoid and triangle programs were often close to the approximation floor. Boolean probability mass and use of the readout could change in a different direction after learning. Comparing at the same achieved fit isolates part of the width relationship. Comparing along one trajectory exposes how the trained readout and both moments can change which fine moves are accessible.

Primary landscape and exact cube data (archive path `experiments/results/step126-landscape.json.gz`)

## E. Optimization accessibility

Mean TV defines the horizontal axis of the gain frontiers. The elementary frontier is exact for all editable singleton masks plus the no-op. Exact cube frontiers include every mask of their named bits. The pair frontier is a sampled lower bound. The proposal frontier compares the actual deterministic next mask with keeping the program fixed. Each archive records absolute counts, fractions, and best gain at several displacement scales. Enumerated repair cubes use a separate regional frontier.

At pass 100 on the seed-42 teacher, width 32 had 20 useful isolated flips, three with TV at most \(10^{-3}\). Exact current evidence identified all 20. Seven were blocked by retained opposition and one qualified for joint installation. Width 128 had 87 useful flips, 14 at that scale (0.48% of 2,944 entries), 55 blocked by retained opposition and one selected. Width eight had only three beneficial elementary edits, none below that TV cutoff. At the width-128 triangle checkpoint, 323 of 6,400 edits were beneficial, including 225 (3.52% of all entries) below the same TV cutoff. Retained negative history blocked 227 and the learner selected none. The largest isolated gain was about \(4.91\times10^{-5}\) nats, so many available edits can have very little remaining value. The maximum elementary gain at width 8 was roughly \(6.82\times10^{-4}\).

No retained pre-update entry was already above positive \(H\) in any of the 130 primary, matched-fit, and observation assay states. In exact arithmetic this follows for the fixed-threshold deterministic rule from fresh history. A nonpositive current sum cannot increase \(M\), and its squared evidence cannot decrease \(Q\). A positive current sum that raises positive support to the threshold commits and resets that entry. In particular, the harmful-on-fitting pre-gate cohort stays empty in exact arithmetic even while history delays many useful entries. Of 202 advanced-supported edits in the selected observation-control snapshots, 30 individually harmed the full domain and none harmed its current fitting batch. At initialization of one shuffled parity run, 10 of 13 selected flips individually harmed the full domain. Their joint gain was +0.11951 fitting and −0.01544 over all 64 examples.

These exact fitting and whole-domain sweeps show where accessibility falls away. In exhaustive observation the current evidence can identify useful isolated directions exactly, subject to numerical rounding. History can still block them. Simultaneous commitment can lose the gain predicted by the selected set. Complementary directions can be silent in both isolated tests. These are distinct from the attainable scores of the architecture and from transfer onto held-out examples.

[Gain frontiers and prediction order](figures/step126-frontiers.png)

## F. Statistical dynamics under full, shuffled, and incomplete observation

The width-32 observation comparison holds exposure fixed. Full observation uses one global update per 64 examples. Shuffled and incomplete schedules use four updates per 64 processed examples. The incomplete arm repeats its 32 observed rows twice in each exposure block and learns only from those rows. The table averages all three circuit seeds.

| Task and metric | Exhaustive, full domain | Shuffled B16, full domain | Incomplete, full domain | Incomplete, observed | Incomplete, withheld |
|---|---:|---:|---:|---:|---:|
| Teacher accuracy | 95.83% | 93.23% | 74.48% | 91.67% | 57.29% |
| Teacher count CE | 0.3332 | 0.3410 | 0.4900 | 0.2534 | 0.7266 |
| Parity accuracy | 100.00% | 100.00% | 99.48% | 100.00% | 98.96% |
| Parity count CE | 0.2310 | 0.2217 | 0.1876 | 0.1396 | 0.2356 |
| Triangle RMSE | 0.0380 | 0.0392 | 0.1991 | 0.0367 | 0.2791 |
| Triangle count CE | 0.49912 | 0.49970 | 0.59144 | 0.52538 | 0.65749 |

Shuffled teacher updates improved their fitting batch and harmed the complete domain ten times in 1,200 updates. There were 42 such steps in the incomplete teacher runs. The exhaustive width-32 teacher had no full-domain harmful update in 300 updates across the seeds. The triangle had 12 exhaustive harmful updates across its width-32 seeds despite a positive selected isolated sum each time. Shuffled triangle had 15 fitting-positive, full-domain-negative updates and also showed selected sets that harmed the fitting batch itself. This distinguishes errors in estimating transfer from interference that already exists under the measured population objective. The full-versus-shuffled policy contrast also changes update frequency, so it estimates the effect of both changes.

The width-64 triangle seed 43 illustrates instability even when every update sees the same complete population. At \(H=2\), passes 101–300 made 10,605 edits, including 10,463 consecutive reversals, and 100 updates harmed count CE. The first proposal replayed from pass 100 had 53 individually beneficial edits with summed gain +0.04600. The joint update lost 0.01314 nats and moved probabilities by 0.1400 mean TV. The next update reversed all 53 along with one other edit. From pass 300, the trajectory returned bitwise to the starting executable after four updates. There had already been useful learning and the representation could support a more accurate triangle.

A frozen counterfactual raised the support threshold alone while keeping the exact \(H=2\) state, complete domain, and accumulated moments. After pass 100 this changed the next mask from 53 to eight edits, joint gain from −0.01314 to +0.00674, and mean TV from 0.1400 to 0.02474. After pass 300, the corresponding contrast was 57 to 11 edits, −0.00706 to +0.00784 gain, and 0.1391 to 0.02588 mean TV. This is an exact one-update comparison. In the separate sustained \(H=4\) run from the same initialization, passes 101–300 produced only 16 edits, zero consecutive reversals, and one harmful update. Raising the threshold affected which changes cleared the gate and how many moved together. On the width-32 teacher, \(H=4\) instead delayed learning, finishing at 85.94% versus 93.75% for \(H=2\) on seed 42. There is no uniform threshold advantage across these tasks.

Repeated identical evidence also changes eligibility when the program stays fixed. If a batch contributes \(Z\) and \(V=\sum_x e(x)^2\), then after \(k\) repetitions \(A_k=(M_0+kZ)/\sqrt{Q_0+kV}\). With positive \(Z\) the ratio is asymptotically proportional to \(\sqrt{k}\) even though the learner sees no new patterns. In the width-32 interval continuation, the sole new edit at pass 213 was head entry 83. At pass 100 it had \(M_0=-2.04703\) and \(Q_0=5.26495\), in unscaled units. The unchanged program then observed \(Z=0.08422\) and \(V=0.07686\) each pass, crossing \(H=2\) at 2.00004 as predicted. That one edit improved mean CE by 0.00132. The threshold regulates cumulative history and edit timing. Under repeated exhaustive observation it does not measure additional independent statistical confidence.

[Observation curves](figures/step126-observation-dynamics.png) · Frozen observation replays (archive path `experiments/results/step126-observation-landscape.json.gz`) · Exact triangle cycle and threshold counterfactuals (archive path `experiments/results/step126-cycle-landscape.json.gz`)

## G. Program repair and specification refinement

For each planted defect the constructive inverse restores the reference program word for word. The compositional teacher received a separate tested edit in the mixer, receiving table, and head. A fourth task changes the desired labels using a known receiving table edit and starts with the original correct teacher. A fifth experiment plants a receiving defect in the width-64 seed-42 learned teacher at pass 100, when its behavior agreed on 63 of 64 patterns. Its two arms clear all moments or retain the saved moments on all untouched bits. The externally flipped entry resets both moments and its exponent as an ordinary committed entry would. The learner sees the entire target domain and never selects edits using the offline frontier or the identity of the planted repair.

The repair region \(R\) comprises patterns whose behavior the plant breaks, or whose labels the new specification changes. The preservation region \(K\) comprises all other patterns. Define gains relative to the starting damaged or pre-change program. We report mean positive gain and mean harm over the domain (their difference is net gain), mean loss gain in \(R\), and mean probability TV in \(K\). The preservation error count lists previously correct predictions in \(K\) that the trajectory made incorrect. Probability or loss can also move in \(K\) while every prediction remains correct.

| Starting condition | Patterns in \(R\) | First complete repair update | First exact reference update | Edits through update 100 | Final \(G_R\) | Final \(D_K\) | New errors in \(K\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixer defect, teacher | 8 | 2 | 2 | 1 | 0.4055 | 0.0286 | 0 |
| Receiving defect, teacher | 10 | 1 | 20 | 3 | 0.4055 | 0.0519 | 0 |
| Output defect, teacher | 16 | 1 | 1 | 1 | 0.1823 | 0.0389 | 0 |
| Changed specification | 10 | 3 | — | 3 | 0.5070 | 0.0991 | 16 |
| Learned defect, cleared history | 1 | 2 | — | 63 | 0.4257 | 0.0777 | 1 |
| Learned defect, retained history | 1 | 2 | 2 | 14 | 0.1560 | 0.0373 | 1 |

The pristine teacher's exact mixer, receiving, and output inverse qualified at support 2.105, 3.797, and 4.743, respectively. The mixer and output cases stopped after the one-bit repair. The receiving case first installed a second bit along with the inverse, displacing probabilities in the preservation region by 0.1185 while the labels remained correct. It reached the exact constructive program at update 20. In the changed-specification case the learner never installed the constructive bit. An alternate edit achieved full repair of \(R\) by update three with six new errors in \(K\). The endpoint had sixteen such errors, even though CE improved from 0.5023 to 0.4666. The available one-bit teacher specification achieved 100% accuracy, zero new preservation errors, and CE 0.4749. In this case a lower count CE accompanied worse preservation.

Both learned-program arms found the original repair at update two with support 2.762. Keeping history allowed that inverse to commit alone, giving exact restoration at update two. Clearing caused three additional bits to commit at that update. Continued learning eventually brought one new preservation error to each arm, with larger regional gain, displacement, and turnover in the cleared arm. The constructive inverse alone has \(G_R=0.0690\), \(D_K=0.0111\), and zero new preservation errors. Its local probability regression on some unaffected patterns is part of restoring the exact reference.

The offline neighborhoods test every singleton and 256 states of an explicitly selected eight-bit cube per distinct start. For the learned plant, the examined cube contains a proposal with mean regional gain 0.3203, mean preservation TV 0.0245, and zero new preservation errors. That possibility illustrates an opportunity available to the executable that was separate from the ordinary selected trajectory. For the changed specification, the best repair-region gain inside the chosen cube reaches 0.6068, but the corresponding state creates 10 preservation errors. The frontier displays the tradeoff rather than ranking repairs by a single scalar objective. These are selected defects and diagnostic neighborhoods. They establish concrete behavior and counterexamples without estimating the population frequency of repair.

[Repair/regression figure](figures/step126-repair.png) · Full repair trajectories and frontiers (historical path `experiments/results/step126-repair.json.gz`) · Repair checkpoints and executable pairs (historical path `experiments/results/step126-repairs/README.md`)

## H. Theoretical synthesis

The resolution claim holds under a mass condition. Width produced finer beneficial changes at the same measured fit, and exact duplication provided a controlled demonstration. It did not increase score rank. Proportionally more predictive directions require different computations, and even naturally wider programs reached a domain-imposed limit on ordinary rank. The growth of effective rank at matched teacher accuracy gives a separate sense in which useful directions broadened.

The stronger claim that widening makes ordinary adaptive trajectories smooth fails in the tested cases. Replicated edits have identical directions and can synchronize. Early specialization changes vote mass and class-specific sensitivity, and can make an individual edit coarser even at fixed width. Joint score and loss interactions can destroy gains from uniformly useful elementary edits under exhaustive observation. Second order improves local prediction in most examined cubes, while higher terms or movement into another context can still reverse its prediction. Historical accumulation can bypass a temporary support bottleneck given repeated examples, or block genuine low-gain opportunities well into training. Incomplete observation introduces another limitation that is independent of this executable geometry.

The results suggest testing whether vote mass and correlations among active directions predict which trained programs retain a fine improvement frontier, and whether the span of beneficial effects matters more than their number. A second hypothesis is that opportunity widths measured at equal fit overstate actual refinability when the learner repeatedly selects highly overlapping directions. A third is that naturally discovered modular boundaries would show fewer preservation regressions around a region-specific target change. The exact perturbation instruments developed here can measure these properties with the existing architecture and learner.

## I. Reproduction and archives

The task inventory (archive path `experiments/results/step126-tasks/README.md`) includes exact teacher executables and ordered input/target records. Training checkpoints include the packed model, optimizer arrays, full trajectories, and next exposure cursor. Checkpoint verification reloaded and rescored all 132 reported training-run endpoints and checked independent uninterrupted versus resumed runs. The synthetic hard-label parity receipt (archive path `experiments/results/step126-hard-reference.json`) compares all 1,500 decisions across 15 runs with Step 12.5 and verifies endpoint executables and moment arrays through their combined fingerprints. An early legacy-parity command also read the cached MNIST data. The experimental analyses and the parity receipt here use the synthetic tasks.

Training reports distinguish examples processed, global updates, committed edits, training CPU and wall time, and worker peak RSS. Each logged update includes family support, current opposing-evidence scales, time since commits, consecutive reversals, functional movement, exact actual and isolated fitting gains, and a mask digest. The separate landscapes include exact application of those masks in the sampled cases, raw stratified pair records, cubical states and barriers, context bounds, votes and probability normalization summaries, and multiple frontiers.

The full command block below regenerated all thirteen result archives in a fresh directory and reproduced their measurements, masks, and decisions. Runtime metadata and file paths recorded the new run. All 120 tests passed.

Width seed 42 (historical path `experiments/results/step126-width-seed42.json.gz`) · Width confirmations (archive path `experiments/results/step126-width-confirmation.json.gz`) · Support and observation controls (archive path `experiments/results/step126-controls-seed42.json.gz`) · Observation confirmations (archive path `experiments/results/step126-controls-confirmation.json.gz`) · Selected continuations (archive path `experiments/results/step126-learning-continuation.json.gz`) · Wide-triangle H4 continuation (archive path `experiments/results/step126-wide-triangle-H4.json.gz`) · Checkpoint inventory (historical path `experiments/results/step126-checkpoints/README.md`)

From the tagged repository root, reproduce in a scratch destination as follows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d /tmp/lcl-step126.XXXXXX)
learn126() {
  local run_name=$1
  shift
  python -m experiments.step126_learning "$@" --checkpoint-dir "$work/checkpoints" \
    --output "$work/step126-$run_name.json.gz"
}
learn126 width-seed42 --panel width --seed 42 --tasks-dir "$work/tasks"
learn126 width-confirmation --panel width --seed 43 --seed 44
learn126 controls-seed42 --panel controls --seed 42
learn126 controls-confirmation --panel controls --seed 43 --seed 44
learn126 learning-continuation --panel continuation --resume --exposures 300
learn126 wide-triangle-H4 --panel wide-triangle --exposures 300

python -m experiments.step126_landscape --checkpoints-dir "$work/checkpoints" \
  --output "$work/step126-landscape.json.gz"
python -m experiments.step126_landscape --panel controls --checkpoints-dir "$work/checkpoints" \
  --output "$work/step126-observation-landscape.json.gz"
python -m experiments.step126_landscape --panel matched-fit --checkpoints-dir "$work/checkpoints" \
  --width-archive "$work/step126-width-seed42.json.gz" \
  --matched-checkpoints-dir "$work/checkpoints/matched-fit" --output "$work/step126-matched-fit-landscape.json.gz"
python -m experiments.step126_landscape --panel cycle --checkpoints-dir "$work/checkpoints" \
  --output "$work/step126-cycle-landscape.json.gz"

python -m experiments.step126_redundancy \
  --learned "$work/checkpoints/teacher-w8-s42-h2-full-e100.npz" --output "$work/step126-redundancy.json.gz"
python -m experiments.step126_repair \
  --learned "$work/checkpoints/teacher-w64-s42-h2-full-e100.npz" \
  --models-dir "$work/repairs" --output "$work/step126-repair.json.gz"
python -m experiments.step126_reference --output "$work/step126-hard-reference.json"

python -m experiments.step126_learning_figures --results "$work" --figures "$work/figures"
python -m experiments.step126_geometry_figures --landscape "$work/step126-landscape.json.gz" \
  --redundancy "$work/step126-redundancy.json.gz" --figures "$work/figures"
python -m experiments.step126_repair_figure --archive "$work/step126-repair.json.gz" \
  --output "$work/figures/step126-repair.png"
python -m unittest discover -s tests
```

The versioned implementation and results are under `step126-research`. [Figure inventory](figures/README.md)
