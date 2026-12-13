# Step 12 — Programmable LUT Layers and Statistical Learning Evidence

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Step 12 restored a freely programmable receiving table after each dense unary mixer and replaced the inherited LUT-3 classification head with a dense unary count projection. The receiving tables learned useful operating points and polarities under the new head, with a smaller reproducible benefit from departures from monotonic steps. The dense head trained faster and yielded higher accuracy for the matched programmable architecture, while the inherited head retained lower validation cross-entropy. Self-normalized receiving evidence made weak repeated observations actionable and increased the number of edits. Its sustained learning benefit was mixed.

## A. Architectural implementation

A hidden receiver computes an exact count \(s_i=\sum_j U_{ij}(x_j)\) of unary Boolean contributions and reads \(y_i=T_i[s_i]\). For fan-in \(n\), all \(n+1\) entries of \(T_i\) may be trainable. Initialization is the upward threshold at \(\lceil n/2\rceil\). Subsequent receiving updates may change any addressed entry, including addresses on either side of the midpoint. Boolean tables remain the entire executable state. Count and activation sensitivity use exact integer addresses, including zero sensitivity for unreachable endpoint moves.

The primary geometry is \(784\rightarrow128\rightarrow10\). The dense output scores are exact counts \(S_c=\sum_j U^{\rm out}_{cj}(h_j)\) with a reproducibly randomized two-entry unary table for every class and final feature. Each class has 128 contributions, keeping scores within 0–128 and keeping the logit scale at \(\beta=1/32\). This head has 2,560 adjustable bits in 1,280 tables, compared with 10,240 bits in the inherited head's 1,280 LUT-3 tables. Its score family is affine in the final Boolean features, so it cannot implement nonlinear interactions that the inherited head can compute. The packed executable format supports both heads, and their hidden mixer and receiving initializations match at a given architecture and seed.

Entry evidence for a receiving address is the batch sum of \(q\) at that address. The bit effect is the sum times \(1-2T_i[k]\). Greedy mixer fitting first evaluates contributions under the frozen receiving LUT using the adjacent-count differences. Conditional receiving fitting then groups the same frozen wishes according to the mixer's proposed counts. Historical evidence is applied once at the chosen addresses, even when conditional fitting recomputes evidence for changed receivers. The trainer prepares all bank and head transitions before installing them together. The head and mixer retain ordinary pressure at \(H=32\), and the selectable statistical transition acts only on receiving entries.

This is the Boolean repair interpretation from Step 11 in its separable form. A repair flips the output for examples visiting a changed address. Its gain is \(\sum_x q(x)(1-2F(x))R(x)\) on the frozen batch. Different receiving addresses partition the examples under fixed counts, which makes their edit evidence separable. Changing the mixer can alter that partition and is the reason for fitting the receiving table conditionally. See `lrp/learner.py`, `lrp/unary_head.py`, and `lrp/statistical.py` in `step12-research`.

## B. Programmable activation learning

The seed-42 architecture matrix held width, data, and initial hidden tables fixed. The inherited head finished at 85.66% with a fixed threshold and 85.24% with trainable receiving LUTs. Their validation CE was 0.9546 and 0.9603. The fixed-threshold run is the exact Step 11 width-128 archive. With the dense unary head, making the receiving table trainable moved the seed-42 result from 85.48% and 1.2740 CE to 86.90% and 1.1239 CE. By epoch one, the same dense pair was at 58.98% and 82.72%, respectively. Free receiving tables were especially useful when the readout depended directly on the representation.

On the fixed 2,048-example training probe, the ordinary programmable unary model had changed 946 of the bank's 100,480 valid activation entries. The probe visited 933 of those changed addresses. Twenty-five of 128 receivers had a function which differed from every upward threshold on its occupied support, with 20 showing multiple positive runs and five showing an internal zero interval. The closest upward thresholds by Boolean agreement still disagreed on 5.079% of the observed receiver/example outputs. Replacing the learned functions with those thresholds raised validation CE by 0.0977 and lowered accuracy by 0.58 points. Restoring the original midpoint thresholds instead raised CE by 0.2997 and lowered accuracy by 1.68 points. Those interventions hold the trained mixer and readout fixed. The upward-threshold comparison mixes the effects of learned operating points, reversed polarity, and nonmonotonic behavior. Section G separates them with an additional polarity-matched intervention.

The inherited head's programmable run changed only 22 receiving entries in seed 42. Its closest thresholds disagreed on 166 of 262,144 probe outputs, and their replacement changed validation CE by −0.00015. The presence of programmable addresses alone did not guarantee that the fitted network used them. Architecture runs (archive path `experiments/results/step12-architecture.json.gz`) · Program diagnostics (archive path `experiments/results/step12-program-diagnostics.json.gz`)

## C. Output projection and exact terminal evidence

For each class and current Boolean contribution, the training code calculates the isolated loss difference \(\mathcal L(v=0)-\mathcal L(v=1)\), with \(\mathcal L=L_{\rm CE}/\beta\). It reuses the two shared class cases and aggregates them at the two input addresses per feature. A constant unary contribution can still receive evidence for editing one address. It contributes zero to that feature's intervention while it stays constant.

For a complete final-feature intervention the coefficient vector \(w_j\) changes class scores simultaneously. Let \(p\) be the current softmax and \(P_+\), \(P_-\) be the probability mass in the classes where \(w_{cj}=+1\) and \(-1\), respectively. Forcing the feature to its opposite changes the denominator by a factor of \(1+P_+\operatorname{expm1}(\beta)+P_-\operatorname{expm1}(-\beta)\) for zero-to-one, with the signs exchanged for one-to-zero. The corresponding true-class term gives the complete scaled loss difference. Two vectorized reductions and stable log-ratios provide all feature interventions without constructing a score vector for each feature or rerunning the body. Scores shifted equally across classes leave CE unchanged exactly.

The true-class term and log normalizer each change by at most \(\beta\) under a single-feature force, so \(|\Delta_j|\le2\) in scaled CE units. The bounded terminal wish is \(\Delta_j/2\). Earlier banks still use bounded graded propagation through their locally sensitive input connections. On mature joint seed-42 models, the dense head had mean \(|q|=0.32769\) on the fixed 512-example credit assay versus 0.07691 under the inherited propagation. The dense direction matched the full-feature CE intervention throughout the jointly informative probe. The inherited direction matched on 99.78%, with a much smaller magnitude. The head architecture, aggregation of per-vote evidence, and terminal scaling all differ here. The experiment does not isolate the performance effect of exactness from the magnitude of its evidence.

At matched width and trainable families, the dense unary head reached 86.90% versus 85.24% for the inherited head on seed 42. Validation CE was 1.1239 versus 0.9603. The score scale was held fixed and the affine count head had tighter fitted score margins. Mean true-class minus strongest-rival margin was 25.85 votes for the dense head and 31.31 for the inherited one, with ties on 1.48% and 0.94% of validation images. Its five-epoch training CPU was 12.21 s versus 18.37 s. Separate frozen workload medians for projection, direct plus terminal evidence, and output-entry evidence were approximately 0.80, 2.19, and 0.26 ms for the dense head versus 3.20, 10.66, and 2.32 ms for the inherited head. Head and credit diagnostics (archive path `experiments/results/step12-program-diagnostics.json.gz`)

Output replay measured collective score effects. In the dense fixed-threshold run, isolated output edits summed to positive gain while the actual joint head update raised CE on seven of 25 sampled updates. The largest increase was 8.05 total nats on one minibatch. In the two jointly trainable dense one-bank arms there were zero such reversals on the same sampling schedule. This instability motivated a targeted read-only control. On eight matched epoch-one and epoch-five replays, exact classwise reconsideration reduced head-only harm from three batches to zero on synthesis data and from three to one on the separate batch. It beat ordinary fitting on five of eight pairs on each split. In a separate exact replay of the worst recorded update, it reduced the accepted head edits from 120 to 28 and changed the joint gain from −8.05 to +7.29 nats on the update batch and from −8.48 to +6.31 on the separate batch. Its median selection CPU rose from 0.17 to 9.39 ms. This limited assay establishes attainable local improvements. It leaves sustained results under classwise fitting unresolved. Classwise control (archive path `experiments/results/step12-output-control.json.gz`)

## D. Statistical evidence

Self-normalized support keeps FP32 \(M=\sum_t Z_t\) and \(Q=\sum_t Z_t^2\) for each programmable receiving address. Each observation \(Z_t\) is the minibatch's full signed opposing sum at that address. For the experimental one-sided episodes, nonpositive accumulated \(M\) resets both accumulators. Unvisited and zero-evidence batches preserve the evidence. An entry may flip when \(M/\sqrt Q\ge2\) and the current \(Z_t>0\), then both accumulated values reset. Positive uniform rescaling cancels from the ratio. The threshold is a fixed support convention set before training. Batch correlation, revisitations after the context changes, and repeated testing preclude a calibrated confidence interpretation.

The four controlled threshold, interval, parity, and nonmonotonic targets all learned after four equal positive batches of opposition 0.125 with statistical support. Ordinary inertia held its initialization over those four observations. At opposition 8 per batch, both policies fit all four in four observations. Alternating signs and resets, zero or sparse visits, a large isolated observation, uniform rescaling, and time-varying scale are checked separately. The FP32 statistic is scale-invariant over the tested machine range. Sufficiently small squared evidence can underflow and sufficiently large sums can overflow in finite precision.

The frozen assay used the same batches and frozen wishes for both policies, starting their memories at zero in fresh, epoch-one, and epoch-five ordinary programmable contexts. At unit evidence scale ordinary accumulated 122, three, and zero commits over 16 batches. Statistical support committed 1,385, 207, and 40. It first committed on batch five of each empirical stream. Four equal positive observations can reach the threshold. In the empirical streams the largest support after four batches was 1.99944, 1.98972, and 1.90259 for the three contexts. Statistical choices were bitwise unchanged when frozen evidence was uniformly scaled by 0.25 or 4. Ordinary commits at the same scales were zero in all contexts at 0.25 and 1,165, 127, and 30 at 4. The exact next-batch CE sign was favorable for 9 of 12 commit batches in the mature context. Mean next-batch gain there was 0.000115 CE per example. Early and fresh contexts gave larger average gains of 0.000810 and 0.010069. Controlled and frozen statistical probe (archive path `experiments/results/step12-statistical-probe.json.gz`)

During seed-42 joint training, statistical support committed 3,145 receiving edits versus 988 with ordinary evidence. Of the statistical edits, 1,667 had a current opposing observation below one unit. Mean statistical commitment age was 26.8 minibatches since the episode began, counting elapsed zero-evidence batches. The age data are separate from visit counts. Validation CE was 1.1219 versus 1.1239. With frozen mixers the corresponding edit totals were 3,523 and 1,336, and validation CE was 1.8154 versus 1.8128. The statistical arms used 803,840 bytes of evidence memory for the 100,480 addresses, versus 401,920 bytes of ordinary receiving pressure. Episode ages cost another 401,920 bytes for diagnostics. The common trainer also retains a zeroed ordinary receiving-pressure array on statistical runs so the same model and ordinary checkpoint layout can be used.

The first receiving edits appeared at update seven under ordinary pressure and update five under statistical support in both matched seed-42 pairs. In epoch five the frozen mixer visited 6,104 distinct receiver/address pairs in each arm. The ordinary and statistical joint learners visited 11,184 and 11,454. Over their five-epoch trajectories, 121,241 joint and 196,903 frozen-mixer statistical episodes reset after the signed evidence became nonpositive. Around 60% and 57% of positive support observations fell between 1 and 1.5 in those two conditions.

In sampled actual updates with a frozen mixer, eight of 22 statistical receiving repairs improved CE on the separate training batch, with mean gain −0.000081 per example. Eight of 12 ordinary repairs improved it, with mean +0.000528. For joint training the corresponding counts were 11 of 20 and eight of nine, with mean gains +0.000243 and +0.000529. No consecutive receiving-entry reversals were recorded within epochs for these four seed-42 arms. The replay batch was a distinct minibatch selected in advance. Later training shuffles could share examples with that fixed batch. This supports sensitivity to weak recurring evidence, with inconsistent evidence that the additional changes improve sustained learning. The archives separate visitation in batches and examples, evidence sign and magnitude, episode resets, motion, and subsequent CE effects. Training statistics (archive path `experiments/results/step12-statistics.json.gz`)

## E. Computational composition

The second bank started as exact identity. For each coordinate, constant contributions establish a count one below its midpoint, and the diagonal unary contribution raises the count by one when the input is one. Both mixers and both receiving LUTs could then learn under the shared frozen-evidence transaction.

Across seeds 42–44, the ordinary two-bank model averaged **88.71% and 1.0157 CE**, compared with **87.37% and 1.1358 CE** for its matched ordinary single bank. It improved both measurements on each seed. Restoring only the fitted second bank to its exact initial identity, with the first bank and output head fixed, raised validation CE by 1.062, 1.059, and 1.040. Accuracy fell by 30.94, 56.36, and 45.08 points. Restoring just the newly active dependencies of that bank also raised CE by more than 1.10 on all three seeds. The second bank learned 2,425, 2,223, and 2,137 newly active dependencies and changed only two, one, and zero receiving entries. It remained an upward threshold on occupied counts. Restoration establishes reliance on learned second-bank computation, primarily in the mixer.

On seed 42, the statistical two-bank arm finished at 87.82% and 1.0396 CE. It also depended on the fitted second bank. Identity restoration reduced accuracy by 40.46 points and raised CE by 1.0180. The strongest earlier-layer difference was sensitivity. On the fixed probe the end-of-run first-bank sensitivity fraction was about 2.43% with ordinary evidence and 21.29% with statistical evidence. Nonzero first-bank wishes covered about 40.2% and 39.4% of the separate 512-example credit probe, respectively. The first bank started with 6.34% sensitivity and almost full wish coverage. Statistical fitting increased the number of sensitive sample positions in the first bank while the downstream route for credit still covered a similar number of examples. It did not improve the final two-bank result.

The ordinary seed-42 bank outputs retained 1,829 and 994 distinct representations on 2,048 probe images, in depth order. The corresponding statistical counts were 2,048 and 1,193. Greater diversity did not entail lower CE. Two-bank runs (archive path `experiments/results/step12-composition.json.gz`) · Depth confirmation (archive path `experiments/results/step12-depth-confirmation.json.gz`) · Restoration (archive path `experiments/results/step12-composition-diagnostics.json.gz`) · Confirmed restoration (archive path `experiments/results/step12-depth-restoration-confirmation.json.gz`)

## F. Measured learning results

All conditions used width 128 and five epochs. Both hidden families means the mixer and receiving LUT were trainable. In all rows the readout was trainable, and the mixer, where trainable, used ordinary greedy inertia. Train CE is the end-of-epoch result over the full training fold. CPU sums batch preparation and training-update computation, with diagnostic passes and evaluations recorded separately. Wall time includes scheduler contention. The inherited/fixed seed-42 row is from the corresponding Step 11 result, with its recorded timing convention.

| Hidden banks | Head | Trainable hidden LUT families | Receiving adaptation | Seed | Epochs | Train CE | Val CE | Val accuracy | Train CPU s |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Inherited LUT-3 | Mixer | Fixed | 42 | 5 | 0.9435 | 0.9546 | 85.66% | 18.10 |
| 1 | Inherited LUT-3 | Both | Ordinary | 42 | 5 | 0.9483 | 0.9603 | 85.24% | 18.37 |
| 1 | Dense unary | Mixer | Fixed | 42 | 5 | 1.2662 | 1.2740 | 85.48% | 10.96 |
| 1 | Dense unary | Both | Ordinary | 42 | 5 | 1.1142 | 1.1239 | 86.90% | 12.21 |
| 1 | Dense unary | Both | Statistical | 42 | 5 | 1.1129 | 1.1219 | 87.08% | 13.26 |
| 1 | Dense unary | Receiving only | Ordinary | 42 | 5 | 1.8089 | 1.8128 | 68.36% | 5.66 |
| 1 | Dense unary | Receiving only | Statistical | 42 | 5 | 1.8117 | 1.8154 | 68.08% | 6.68 |
| 1 | Inherited LUT-3 | Both | Ordinary | 43 | 5 | 0.9657 | 0.9727 | 85.46% | 18.70 |
| 1 | Dense unary | Mixer | Fixed | 43 | 5 | 1.2783 | 1.2872 | 84.82% | 11.01 |
| 1 | Dense unary | Both | Ordinary | 43 | 5 | 1.1308 | 1.1412 | 87.48% | 12.22 |
| 1 | Dense unary | Both | Statistical | 43 | 5 | 1.1091 | 1.1192 | 87.00% | 13.33 |
| 1 | Inherited LUT-3 | Both | Ordinary | 44 | 5 | 0.9702 | 0.9757 | 85.80% | 18.47 |
| 1 | Dense unary | Mixer | Fixed | 44 | 5 | 1.3812 | 1.3879 | 69.74% | 10.74 |
| 1 | Dense unary | Both | Ordinary | 44 | 5 | 1.1328 | 1.1422 | 87.74% | 11.95 |
| 1 | Dense unary | Both | Statistical | 44 | 5 | 1.1183 | 1.1261 | 87.52% | 12.53 |
| 2, identity start | Dense unary | Both | Ordinary | 42 | 5 | 0.9947 | 1.0052 | 88.84% | 16.31 |
| 2, identity start | Dense unary | Both | Statistical | 42 | 5 | 1.0283 | 1.0396 | 87.82% | 22.08 |
| 2, identity start | Dense unary | Both | Ordinary | 43 | 5 | 1.0065 | 1.0173 | 88.12% | 15.39 |
| 2, identity start | Dense unary | Both | Ordinary | 44 | 5 | 1.0174 | 1.0244 | 89.16% | 15.09 |

In the matched programmable single-bank pairs, the unary learner improved mean accuracy from 85.50% to 87.37% and increased CE from 0.9696 to 1.1358. In the matched unary-head pairs, programmable receiving LUTs raised accuracy on every seed and reduced mean CE from 1.3163 to 1.1358. The seed-44 fixed-threshold run deteriorated after epoch three and ended at 69.74%. Keeping that trajectory exposes an initialization sensitivity hidden by seed 42 alone. The shallow statistical condition lowered validation CE on all three programmable pairs, on average from 1.1358 to 1.1224, with a mean accuracy change from 87.37% to 87.20%. Its CE advantage and increased plasticity did not carry over to the two-bank trial.

Recorded CPU by major stage distinguishes nested components. For the seed-42 ordinary programmable single-bank pair, moving from LUT-3 to the unary head reduced timed head-forward work from 1.89 to 0.49 s and direct objective credit from 1.69 to 0.20 s. Terminal intervention work fell from 4.53 to 1.12 s and output-entry grouping from 1.44 to 0.17 s. In the dense case body forward took about 2.10 s, mixer evidence 2.66 s, and frozen receiving evidence 0.20 s. The ordinary optimizer stage took 4.59 s, with 2.12 s in greedy selection, 0.19 s regrouping proposed counts, 1.58 s in ordinary pressure transitions, and the remaining time in overhead and output fitting. Receiving pressure accounted for 0.34 s within the ordinary pressure total. Statistical receiving transitions themselves cost 0.92 s in the matched joint run. Training wall time was 34.31 s for the ordinary programmable unary run and 34.69 s for its statistical match during concurrent sweeps. Worker peak RSS in the same order was 198,044 and 209,396 KiB. These high-water marks include Python, prepared data and temporary diagnostics. CPU and wall figures for other conditions and finer optimizer timing keys are in the run archives.

Quarter-epoch evaluations include fixed-probe train CE, validation CE and accuracy, count margins, ties, prediction distributions, per-family committed edits, reversals and sampled functional movement. The normalized data include CE against global updates and training CPU, and accuracy against processed examples. [One-bank curves](figures/step12-curves-w128-d1-e5.png) · [Two-bank curves](figures/step12-curves-w128-d2-e5.png) · Normalized trajectories (archive path `experiments/results/step12-curves.json.gz`)

## G. Learned program analysis

Restoring the original model body in the seed-42 ordinary dense model, while leaving its trained readout intact, raised validation CE by 0.9700 and reduced accuracy by 51.94 points. Restoring the mixer alone raised CE by 0.8049 and reduced accuracy by 37.34 points. The trained readout contained 639 identity and 641 negative unary contributions and zero constant contributions. Its initialization had 331 constant-zero and 308 constant-one contributions. The classification behavior depended on the learned body and a class-specific readout that used its features actively.

The closest-threshold experiment fit Boolean agreement on 2,048 training examples without consulting labels. It evaluated the fitted replacements on 5,120 separate training examples and the full validation fold. Restricting replacements to upward thresholds raised validation CE by 0.0977, 0.1702, and 0.1652 across the three ordinary single-bank models, with matching effects on the separate training examples. As a sensitivity check, permitting either orientation reduced those CE penalties to 0.0055, 0.0210, and 0.0143. Their separate-training penalties were 0.0059, 0.0228, and 0.0142. The effect on validation accuracy ranged from zero to a 0.12-point decrease. In the statistical arms, the corresponding either-orientation CE penalties were 0.0049, 0.0074, and 0.0067. Most of the loss of substituting an upward threshold came from learned polarity and a shifted operating point. The smaller CE penalties with both orientations quantify behavior beyond either monotone step.

One concrete ordinary receiving LUT, index 30 in the seed-42 single bank, emitted zero on occupied counts 376–384, one at 387–409, zero at 410–427, then one at 428–432. The two middle runs each covered roughly a thousand examples in the fixed probe. This observed table has genuine nonmonotonic structure. A different statistical receiver emitted one through counts 365–403 and zero at 404–431. A single downward step represents the latter function on occupied support. Counting both as equally complex because each differs from the initial upward threshold overstates learned nonmonotonic computation.

The two-bank interventions identify a different division of labor. The second-bank mixer added thousands of useful input dependencies even when its receiving functions stayed close to identity-initialized thresholds. The useful learned transformations seen in this step involve both changes to the interpretation of counts and changes to which inputs contribute. Shallow confirmations (archive path `experiments/results/step12-program-confirmation.json.gz`) · Threshold orientation assay (archive path `experiments/results/step12-threshold-orientation.json.gz`)

## H. Hypothesis assessment

| Hypothesis | Assessment | Basis |
|---|---|---|
| H12.1 Programmable receiving computation | Supported | Trainable receiving LUTs improved all three unary-head pairs. Label-free restoration to either-orientation steps repeatedly raised CE slightly, with larger effects from restricting polarity or restoring the original threshold. |
| H12.2 Simple dense readout | Supported | The 2,560-bit readout trained faster and yielded higher accuracy on the three matched programmable pairs. The inherited readout retained lower CE at the same scale. |
| H12.3 Exact terminal evidence | Supported | The bounded dense intervention matched independent complete-classifier reevaluation to FP32 precision and sustained useful learning. The performance contribution of exactness alone remains unidentified because the head and evidence scale changed together. |
| H12.4 Statistical inertia | Supported within scope | Self-normalized support enabled weak repeatable edits under uniform rescaling and improved CE in the matched shallow joint runs. Frozen-mixer and two-bank results failed to show that benefit, and increased edits often had smaller transfer gains. |
| H12.5 Programmable compositional learning | Supported | Ordinary identity-initialized two-bank models improved both metrics across all seeds. Restoring the second bank removed substantial learned function, principally from the mixer. |

## I. Minimal supported methodology

Use the dense unary output projection with exact bounded final-feature evidence and freely programmable receiving LUTs. Combine conditional receiving fitting, ordinary greedy mixer fitting, FP32 evidence, and simultaneous commits. Use ordinary entry pressure as the simplest sustained reference. The statistical receiving rule remains an isolated experimental comparison for weak evidence and shallow CE. The classwise greedy control is a diagnostic for fixed-threshold output instability. The composition results favor a two-bank identity-initialized option when additional training CPU is available. Later-bank receiving edits had little measured influence in that comparison, which leaves open how to learn more useful nonmonotonic receiving computation deeper in the program.

## J. Reproduction and limitations

The research snapshot is `step12-research`. The exact width-128 fixed-threshold baseline is in `step11-research`, and Step 10.7 arithmetic and continuation are checked against `step107-research`. The environment used Linux x86-64, Python 3.14.7, NumPy 2.5.3 and single-threaded OpenBLAS, with up to four worker processes. Shape and data were fixed at width 128, MNIST 55,000/5,000, grayscale at least 128, split seed 42, order seeds 4201–4205, minibatch 512 with 216 examples in the tail, 108 updates per epoch, and untouched official test data. Diagnostic threshold replacements and frozen credit assays use the specified training examples and validation separately.

The suite verifies exact packed counts, independent CE interventions, the terminal bound and zero credit for uniform class-score shifts, arbitrary receiving LUT addresses and adjacency, conditional evidence grouping and one-time use, statistical episodes and scale behavior, simultaneous proposals, and diagnostic read-only operation. On a 5,120-example deterministic training subset, a one-to-five epoch continuation exactly reproduced the two-bank statistical executable, ordinary pressures, receiving evidence and ages, and validation trajectories. The exported full epoch-one statistical checkpoints were also verified against exact one-epoch replay. Baseline equivalence (archive path `experiments/results/step12-equivalence.json`) · Continuation check (archive path `experiments/results/step12-resume.json`)

The inherited-head comparison changes capacity and terminal evidence magnitude. Closest-threshold interventions measure reliance on the fitted tables at frozen neighboring state. Statistical episodes used one prespecified threshold, without formal confidence interpretation. The frozen-mixer statistics and statistical depth control use one circuit seed each. The classwise output contingency was tested on frozen states only. The experiment focused on depth two with identity initialization, and did not add a random-depth, four-bank, broad width, independent-fitting or support-threshold sweep. Five epochs give a finite learning window.

From the `step12-research` checkout with the MNIST files in `data/mnist`, these
commands reproduce the learning panels and the diagnostic artifacts. Use
a different results directory when keeping the checked-in measurements.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
results=experiments/results
checkpoints="$results/step12-checkpoints/epoch5"
early="$results/step12-checkpoints/epoch1"
models="$results/step12-models/epoch5"
old_reference=experiments/results/step11-composition.json.gz

learn() {
  python -m experiments.step12_learning --epochs 5 --checkpoints-dir "$checkpoints" \
    --first-epoch-dir "$early" --models-dir "$models" "$@"
}
learn --condition legacy-lut --condition dense-fixed --condition dense-lut --seed 42 \
  --workers 3 --legacy-reference "$old_reference" --output "$results/step12-architecture.json.gz"
learn --condition dense-activation --condition dense-activation-stat --condition dense-lut-stat \
  --seed 42 --workers 3 --output "$results/step12-statistics.json.gz"
learn --condition dense-two --condition dense-two-stat --seed 42 --workers 2 \
  --output "$results/step12-composition.json.gz"
learn --condition legacy-lut --condition dense-fixed --condition dense-lut --condition dense-lut-stat \
  --seed 43 --seed 44 --workers 4 --output "$results/step12-confirmation.json.gz"
learn --condition dense-two --seed 43 --seed 44 --workers 2 --output "$results/step12-depth-confirmation.json.gz"

python -m experiments.step12_statistical_probe --batches 16 \
  --checkpoint "$early/dense-lut-42.json.gz" --checkpoint "$checkpoints/dense-lut-42.json.gz" \
  --output "$results/step12-statistical-probe.json.gz"
python -m experiments.step12_output_control --early-checkpoint "$early/dense-fixed-42.json.gz" \
  --late-checkpoint "$checkpoints/dense-fixed-42.json.gz" --output "$results/step12-output-control.json.gz"
```

```sh
inspect() { python -m experiments.step12_diagnostics "$@"; }
legacy_cp=experiments/results/step11-checkpoints/epoch5/greedy-wide-42.json.gz
inspect --checkpoint "$legacy_cp" --checkpoint "$checkpoints/legacy-lut-42.json.gz" \
  --checkpoint "$checkpoints/dense-fixed-42.json.gz" --checkpoint "$checkpoints/dense-lut-42.json.gz" \
  --checkpoint "$checkpoints/dense-lut-stat-42.json.gz" --checkpoint "$checkpoints/dense-activation-42.json.gz" \
  --checkpoint "$checkpoints/dense-activation-stat-42.json.gz" --output "$results/step12-program-diagnostics.json.gz"
inspect --checkpoint "$checkpoints/dense-lut-43.json.gz" --checkpoint "$checkpoints/dense-lut-stat-43.json.gz" \
  --checkpoint "$checkpoints/dense-lut-44.json.gz" --checkpoint "$checkpoints/dense-lut-stat-44.json.gz" \
  --output "$results/step12-program-confirmation.json.gz"
inspect --both-orientations --checkpoint "$checkpoints/dense-lut-42.json.gz" \
  --checkpoint "$checkpoints/dense-lut-stat-42.json.gz" --checkpoint "$checkpoints/dense-lut-43.json.gz" \
  --checkpoint "$checkpoints/dense-lut-stat-43.json.gz" --checkpoint "$checkpoints/dense-lut-44.json.gz" \
  --checkpoint "$checkpoints/dense-lut-stat-44.json.gz" --output "$results/step12-threshold-orientation.json.gz"
inspect --checkpoint "$checkpoints/dense-two-42.json.gz" --checkpoint "$checkpoints/dense-two-stat-42.json.gz" \
  --output "$results/step12-composition-diagnostics.json.gz"
inspect --checkpoint "$checkpoints/dense-two-43.json.gz" --checkpoint "$checkpoints/dense-two-44.json.gz" \
  --output "$results/step12-depth-restoration-confirmation.json.gz"

python -m experiments.step11_equivalence --output "$results/step12-equivalence.json"
python -m experiments.step12_curves
python -m unittest discover
```

To continue a saved run, copy its matching checkpoint to a working
checkpoint directory and run the corresponding condition and seed with
`--resume`. Retain the same training subset and order. For the subset
replay recorded here, use `--condition dense-two-stat --seed 42
--train-limit 5120 --validation-limit 512 --workers 1`, run once for
five epochs and again in a separate directory for one epoch followed
by `--epochs 5 --resume`. Compare the two loaded executables, ordinary
pressures, and `optimizer_memory` values. The two full seed-42 single-bank
statistical conditions were also resumed from their exported epoch-one
files and reproduced all scientific endpoints exactly.
[Experiment inventory](../../experiments/results/README.md) ·
Portable executables (archive path `experiments/results/step12-models/README.md`) ·
Optimizer checkpoints (archive path `experiments/results/step12-checkpoints/README.md`)
