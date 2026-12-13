# Step 12.2 — Statistical evidence and executable commitment in LCL

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Supervision

LCL still computes Boolean receiving tables over exact unary contribution counts and uses the dense unary class projection from Step 12.1. The new objective treats add-one-smoothed class counts as categorical probabilities, \(p_c=(S_c+1)/(\sum_k S_k+C)\). Raw-count softmax is a matched comparison. All experiments evaluate both probability mappings on each learned executable, with the same predictions from class-count argmax. Both cross-entropies are reported in nats per example.

An isolated output edit changes one class count. A final-hidden-feature intervention changes the whole vector by \(w_{cj}=U^{\rm out}_{cj}(1)-U^{\rm out}_{cj}(0)\). Given the forced-zero correct-class mass \(a=S_y^{(0)}+1\) and total mass \(N=\sum_cS_c^{(0)}+C\), terminal evidence uses the exact finite difference
\[
q_j=\log\frac{1+w_{yj}/a}{1+(\sum_c w_{cj})/N}.
\]
The array implementation uses \(\log1p\) and keeps the signed count differences in integer arithmetic where they fit. The two class cases for a current zero and a current one are reused across all contributions. It applies the raw finite difference as terminal credit without another normalizer. Zero counts give a finite uniform distribution. A common offset changes the normalized count probabilities, whereas it cancels for the raw-softmax comparison.

On the same first 512 inputs and initial executable, mean absolute true-class contribution credit was 0.89185 under raw softmax and 0.01401 under count normalization. Rival means were 0.09916 and 0.00155. Raw terminal credit averaged 0.64572 in magnitude and covered 99.89% of feature examples. Count credit averaged 0.00831 and covered 90.34%. The count zeros include mathematically exact cancellations. They persist in independent scalar re-evaluation. Count credit had more comparable magnitudes on correct and incorrect predictions than raw softmax. The initial exact terminal check agreed in sign on every jointly nonzero sampled case for both objectives.

With ordinary greedy fitting at the historical \(H=32\), the count learner made slow progress. It reached 12.04% after one full epoch and 53.08% after five, compared with 78.44% and 85.48% for raw softmax. The fixed 512-example count calibration probe had ordinary eligible counts of zero in every family under \(H=32\). The maximum positive pooled output observation was 0.50795. A single calibration selected \(H_{\rm abs}=0.15987452864646912\), the 99.5th percentile of strictly positive pooled opposing sums on those 512 frozen examples. It admitted 52 mixer, 23 receiving and 204 output entries in the read-only eligibility check. Every calibrated run used the same global threshold. The count-normalized model at historical H reduced held-out mean class-score mass from the raw learner's 944.78 to 518.01. Lower mass can reduce normalized loss by suppressing rivals even when ranking quality lags. Supervision runs (archive path `experiments/results/step122-supervision.json.gz`) · Frozen calibration (archive path `experiments/results/step122-calibration.json`)

By epoch five the stochastic and deterministic statistical heads brought mean held-out score mass down to 33.48 and 27.50. In the deterministic case the mean true-class count was 11.81 and the mean rival count 1.74. It produced zero class scores for 23,739 of 50,000 validation example/class pairs. Relative to the ordinary raw-softmax reference, this is chiefly rival suppression. Count mapping expected calibration error remained approximately 0.49 for the deterministic scores, while raw-softmax mapping on those same scores gave approximately 0.054. The lower count CE therefore came with substantial underconfidence under the optimized probability mapping. Neither the shifted exponentials nor count probabilities underflowed in the Stage A endpoint probes. Their largest within-example count gaps were 22 and 43. The mathematical smoothness of count normalization is established, while a saturation problem is not the measured explanation for Stage A's weak H32 trajectory.

## B. Backward propagation

The signed score of a local intervention is the sum of downstream wishes times each consumer's finite Boolean difference. The sensitive-consumer control divides by the observed total absolute sensitivity. Fixed fan-out divides by the receiver count of the downstream bank, including insensitive consumers, and bounds maximum absolute propagated credit at the downstream maximum. Raw addition omits the division. In a sequential computation with fixed widths, raw and fixed-fan-out credit at a parameter family differ by the product of downstream widths on the same executable traces. This is a relationship about the frozen additive behavioral objective. A simultaneous end-to-end intervention in a reconvergent network can have further interactions.

A matched stochastic raw-versus-fixed control used the first 16 full 128-example minibatches, two width-128 banks, exact identity at the second bank, and identical PCG64 state. First-bank raw evidence was exactly 128 times fixed-fan-out evidence on the tested traces. Support, eligibility and accepted entries all agreed. The mantissas and expected exponent shifts agreed after scaling. The complete executables and RNG state matched after 167 commitments across the five parameter families. This verifies the intended numerical relationship in an actual short trajectory on a safe geometry. It leaves deeper raw-addition range and scale invariance under nonbinary factors open. Sensitive averaging instead changes per-example and per-feature ratios, so the same argument does not apply to it. On the selected post-update near-identity trace, 77.78% of first-bank receiver examples had a sensitive consumer and 4.07% of the sensitive cases canceled to zero. The sampled independent full-classifier interventions agreed in sign with all three local implementations on 158 jointly nonzero cases. Pearson correlation was 0.983 for sensitive averaging and essentially 1.000 for fixed and raw addition in that trace. Matched backward and frozen controls (archive path `experiments/results/step122-frozen-controls.json.gz`)

In the seed-42 five-epoch two-bank pair at one-in-64 commitment, fan-out addition reached 82.12% and count CE 1.2071, compared with 81.16% and 1.2258 for sensitive averaging. These differences are small and from one circuit seed. They support use of the simpler fixed factor in this experiment. Removing it did not change statistical decisions in the matched safe replay.

## C. Global statistical learning

The same count-address or unary-address reductions produce \(M\gets M+\sum e(x)\) and \(Q\gets Q+\sum e(x)^2\) for mixers, receiving LUTs, and the dense output. For a mixer entry the ternary adjacent difference yields \(e^2=q^2|D|\) on examples that address it. The array kernels reduce the two addresses directly. This avoids recovering small addressed contributions by subtracting a large complement and avoids example-by-parameter tensors. No optimizer branch skips evidence because an entry is below threshold or misses its random draw.

Each scaled moment record stores FP32 mantissas and a binary exponent. Batch wishes are rescaled before squaring. Entry histories are merged by aligning mantissas to compatible powers of two. A group with unusually broad exponents is reduced in bands so tiny evidence at a different address keeps its own scale. Controlled fixtures cover tiny and very large co-occurring evidence, split frozen streams, and negative episodes. These are numerical operations, with no learning gain or threshold attached to the choice of scale. Within a single entry, evidence far smaller than a dominant history may round away. Fixed numerical scaling also cannot recover a wish already equal to zero. Retained signed history is unchanged by a zero observation and is cleared only on commitment. \(M/\sqrt Q\) remains a support statistic and has no confidence-level interpretation.

In the frozen history assay, current count wishes were held fixed while the same eight later training batches were accumulated either into retained moment state or into zero memory. The mature stochastic single-bank mixer had 2,492 supported positive-current entry-batches with history and 20 with zero history. Those candidate sets did not overlap. In the two-bank fan-out model, the second-bank mixer had 530 historical versus 614 fresh-supported entry-batches. Of the fresh candidates, 603 were blocked by history and 554 remained negative even after the new observations. Meanwhile 519 other candidates relied on old support. Retained history can make weak consistent edits available, and it can obstruct other edits when contexts change. These are fixed-executable opportunity counts and do not predict the effect of discarding memory. Evidence assay (archive path `experiments/results/step122-evidence.json.gz`)

## D. Probabilistic adaptation

The global alternative allows a Boolean entry to change if its current opposing observation is positive and its accumulated support is at least four. At \(\eta=1/64\), eligible entries commit independently with probability \(\eta\). \(\eta=1\) is the deterministic control. Configurations with ordinary probabilistic eligibility use rectified absolute pressure, hold deferred entries at their absolute threshold, and reset committed entries. They have neither marginal-greedy selection nor conditional receiving fitting. Greedy controls retain their ordinary cost and conditional receiving update. All paths build proposals from one frozen trace and install the resulting layers and output together.

The first 8,192-example pilot reached 69.53% for deterministic statistical adaptation and 40.04% for \(\eta=1/64\). Historical ordinary probability committed zero output entries there. The slower onset of the initially specified stochastic rule motivated one directed comparison at \(\eta=1/16\). No support-threshold sweep was used. Statistical evidence reaches eligibility well before a Bernoulli draw if current support remains favorable. This makes onset delay a distinct mechanism from absent evidence, poor transfer, or numerical loss.

In the disjoint checkpoint-anchored replay, the first 64 deterministic updates in epoch two all improved count CE on their own minibatch and four harmed the separate 512-example training probe. The worst holdout update committed 12 edits. It improved same-batch CE by 0.003312 nats per example and worsened separate CE by 0.000270. All 12 isolated edits helped the update batch and five helped the separate batch. The isolated gains summed to +0.003501 on the update batch and −0.000283 on the separate one. In this case the observed harm came from transfer to other examples. The interaction was small and favorable on the separate examples. Thinning the same eligible set at \(1/64\) reduced realized edits to 0.1875 per draw on average over the matched replays. This reduces the size of the intervention. Reliability of the individual edits still depends on the data and the frozen evidence.

The calibrated ordinary probability arm presents a different failure. It committed 845,842 edits over five epochs, compared with 15,381 under matched statistical probability. It moved 9.83% of hidden outputs on the sampled updates on average. Committing all its eligible edits in a frozen replay harmed 23 of 25 update batches and all 25 separate probes. At update 538, a sample of 12 edits summed to +0.00167 isolated holdout gain and changed to −0.00087 when installed jointly. The full actual update gave −0.01811 and all 18,320 eligible changes gave −0.22946. The calibrated threshold flooded eligibility, so even a small commitment probability allowed substantial collective interference.

In the statistical arms, \(\eta=1\) committed 15,558 entries across five epochs, close to the stochastic arm's 15,381. The stochastic arm waited on average about 233 updates after first mixer eligibility, 194 for receiving entries, and 102 for output entries. The deterministic control had zero wait. Sampled hidden movement averaged 0.081% with thinning and 0.049% with immediate commitment. Separate-batch harm occurred in six and five of 25 sampled updates, respectively. On these trajectories stochastic thinning primarily delayed adaptation. It did not improve sampled composability. The result depends on the number of entries that statistical support admits.

For a fixed eligible set the expected number of commits is \(\eta K\), and simultaneous pairs become less likely at \(\eta^2\). The archived redundant-edit fixture verifies that joint gains can depart from the sum of isolated gains, and the complementary-edit fixture shows that local sensitivity can exclude an entire useful combination. These limits remain even with exact statistical support. Pilot (archive path `experiments/results/step122-pilot.json.gz`) · Frozen collective replays (archive path `experiments/results/step122-frozen-controls.json.gz`)

## E. Initialization and batch dynamics

The initialization panel held the deterministic statistical learner, training order, and circuit seed fixed. The compared receiving tables were midpoint, independent random bits, parity, and a random-run table. For runs, the transition probability was set before training to the reciprocal of twice the median within-receiver count standard deviation over the first 512 training examples, capped at one. The initial receiving bit was fair. Identity remained exact in later banks of the composition comparisons. These initializations change observed address-to-output coherence while leaving every valid receiving address trainable.

All four initializations visited 4,864 receiver/address pairs on the same training probe. The random-run transition probability was 0.0871533, from a median count standard deviation of 5.7370. The midpoint learner started fastest, reaching 79.66% at epoch one compared with 72.62% for runs. Random runs finished at 85.54% and 1.1104 count CE, ahead of random bits at 84.70% and 1.1284, midpoint at 84.62% and 1.1417, and parity at 81.60% and 1.2368. This is a single-seed ordering.

Initial sampled adjacent sensitivity was 6.30% for midpoint, 16.94% for runs, 75.70% for independent bits, and 100% for parity. The final values were 4.68%, 4.67%, 9.14%, and 22.32%. Midpoint and random runs reached similar *observed* sensitivity with different transition densities over the full table. Parity started with almost one bit of average feature entropy and gave the weakest endpoint. The data favor coherence and useful sensitivity together. Highest initial sensitivity and entropy were insufficient. Initialization runs (archive path `experiments/results/step122-initialization.json.gz`)

For the stochastic rule, a 128-example batch uses one draw per entry at \(\eta=1/64\). A 512-example batch uses 540 updates across five epochs, versus 2,150 at batch 128 and 4,300 at batch 64. At fixed \(\eta\), larger batches reduce the number of opportunities to install supported changes. The matched-exposure control used \(1-(1-1/64)^{B/128}\) for each actual batch length, including the last batch. At batch 512, this is approximately 0.06105 for a full batch and 0.02622 for the 216-example tail. This preserves the nominal probability of no commitment over equal exposure for an entry that stays eligible. It does not equate the evolving supports or the serial order of changes.

At batch 512 with fixed probability, the seed-42 endpoint was 78.76% and count CE 1.6319. Matching the nominal opportunities yielded 82.12% and 1.2465, close to 82.02% and 1.2459 at batch 128. The two batch-512 runs needed about 26.5 training CPU seconds each versus 70.2 at batch 128 in this implementation. These are two different trajectories. An entry's current evidence, support and downstream sensitivity can all change between draws. At batch 64 the stochastic learner reached 83.34% and 1.2131, using 126.22 training CPU seconds. In the same-exposure 512 control, the model dipped to 75.92% at epoch three and made 16,489 total edits versus 15,381 for batch 128. The useful throughput tradeoff at batch 512 still leaves different learning histories. Batch runs (archive path `experiments/results/step122-batches.json.gz`)

## F. Sustained learning

Every full comparison in the table used width 128, 55,000 training images per epoch, and the same 5,000-example validation set. Count CE and raw CE are two evaluations of each fitted set of integer scores. For the matched-batch rule, the table shows the nominal full-batch probability. The exact calibrated absolute threshold appears in the reproduction commands.

| Circuit | Banks | Objective | Backward | Evidence | Commitment | H | η | Batch | Epochs | Val count CE | Val raw CE | Val accuracy | CPU s |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw-greedy-42` | 1 | Softmax | — | Absolute | Greedy | 32 | — | 128 | 5 | 2.2395 | 0.4434 | 85.48% | 24.55 |
| `count-greedy-42` | 1 | Count | — | Absolute | Greedy | 32 | — | 128 | 5 | 2.1594 | 2.9583 | 53.08% | 19.36 |
| `count-greedy-cal-42` | 1 | Count | — | Absolute | Greedy | 0.15987 | — | 128 | 5 | 1.9484 | 12.4929 | 47.76% | 112.89 |
| `stat-42` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/64 | 128 | 5 | 1.2459 | 0.6512 | 82.02% | 70.22 |
| `stat-deterministic-42` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.1417 | 0.5420 | 84.62% | 66.10 |
| `count-abs-prob-cal-42` | 1 | Count | — | Absolute | Bernoulli | 0.15987 | 1/64 | 128 | 5 | 1.9648 | 2.1516 | 46.46% | 50.58 |
| `count-abs-prob-42` | 1 | Count | — | Absolute | Bernoulli | 32 | 1/64 | 128 | 5 | 2.1753 | 3.6941 | 47.14% | 50.91 |
| `stat-high-eta-42` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/16 | 128 | 5 | 1.1638 | 0.5624 | 85.02% | 69.86 |
| `stat-deterministic-two-42` | 2 | Count | Fan-out | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.0874 | 0.6889 | 83.34% | 80.98 |
| `stat-two-42` | 2 | Count | Fan-out | Statistical | Bernoulli | 4 | 1/64 | 128 | 5 | 1.2071 | 0.7991 | 82.12% | 83.87 |
| `stat-two-sensitive-42` | 2 | Count | Sensitive | Statistical | Bernoulli | 4 | 1/64 | 128 | 5 | 1.2258 | 0.8680 | 81.16% | 85.52 |
| `stat-deterministic-random-42` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.1284 | 0.5518 | 84.70% | 66.89 |
| `stat-deterministic-parity-42` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.2368 | 0.6288 | 81.60% | 64.81 |
| `stat-deterministic-runs-42` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.1104 | 0.5474 | 85.54% | 65.79 |
| `stat-b64-42` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/64 | 64 | 5 | 1.2131 | 0.5862 | 83.34% | 126.22 |
| `stat-b512-42` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/64 | 512 | 5 | 1.6319 | 1.3653 | 78.76% | 26.48 |
| `stat-b512-matched-42` | 1 | Count | — | Statistical | Bernoulli | 4 | 0.06105¹ | 512 | 5 | 1.2465 | 0.6412 | 82.12% | 26.41 |
| `raw-greedy-43` | 1 | Softmax | — | Absolute | Greedy | 32 | — | 128 | 5 | 2.2384 | 0.6362 | 80.34% | 33.77 |
| `stat-43` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/64 | 128 | 5 | 1.2443 | 0.6272 | 82.04% | 70.24 |
| `stat-deterministic-43` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.1230 | 0.5373 | 85.10% | 66.69 |
| `raw-greedy-44` | 1 | Softmax | — | Absolute | Greedy | 32 | — | 128 | 5 | 2.2420 | 0.4984 | 84.74% | 26.55 |
| `stat-44` | 1 | Count | — | Statistical | Bernoulli | 4 | 1/64 | 128 | 5 | 1.2459 | 0.6548 | 82.12% | 68.79 |
| `stat-deterministic-44` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 5 | 1.1011 | 0.5402 | 85.22% | 65.02 |
| `stat-deterministic-42` | 1 | Count | — | Statistical | Immediate | 4 | 1 | 128 | 15 | 1.0514 | 0.4927 | 86.24% | 192.77 |
| `count-abs-prob-cal-42` | 1 | Count | — | Absolute | Bernoulli | 0.15987 | 1/64 | 128 | 15 | 2.0259 | 2.1529 | 44.62% | 150.54 |

¹ The probability for a 216-example tail was 0.02623. All other stochastic rows used fixed probability per update.

Across seeds 42–44, mean validation accuracy was **84.98%** for deterministic statistical commitment, **82.06%** at one-in-64, and **83.52%** for raw-softmax greedy. Mean count CE was 1.1219, 1.2454, and 2.2400, respectively. Mean raw CE was 0.5398, 0.6444, and 0.5260. The deterministic condition improved accuracy and count CE over one-in-64 on every seed. Raw-softmax greedy had the highest seed-42 accuracy and lower mean raw CE. Seed confirmation (archive path `experiments/results/step122-confirmation.json.gz`)

The deterministic seed-42 continuation improved validation count CE from 1.1417 at epoch five to 1.0724 at epoch ten and 1.0514 at epoch fifteen. Final accuracy was 86.24%. The calibrated absolute probability arm finished at 44.62% and 2.0259 CE after ranging from 39.20% to 65.78% over the full fifteen epochs. Continued exposure preserved the difference between sustained refinement and recurring overplasticity. [Continuation curves](figures/step122-continuation.png)

At seed 42, the directed \(\eta=1/16\) comparison finished at 85.02% and 1.1638 count CE. It closed the early gap with immediate commitment and landed between the two reference probabilities in count CE. Mean mixer delay since first eligibility fell from about 233 to 105 updates when raising the probability from 1/64 to 1/16. Those elapsed durations can include temporarily unsupported minibatches. Earlier installation of supported edits was the measured change in adaptation timing.

The small absolute threshold exposed a separate failure in the greedy control too. It led to 427,448 output commits and 126,122 consecutive output reversals over five epochs, with 47.76% validation accuracy. The stochastic absolute control made 101,162 mixer changes in epoch one and 186,810 in epoch five, with consecutive mixer reversals increasing from 46 to 310. Historical \(H=32\) ordinary probability made no mixer or receiving edits in its first two full epochs. That contrast separates insufficient eligibility from overplasticity after calibration.

For composition, matched seed-42 stochastic one/two-bank accuracy was 82.02%/82.12%, and matched deterministic accuracy was 84.62%/83.34%. Both two-bank conditions lowered count CE. With the first bank and readout frozen, restoring identity to the second bank dropped accuracy by 57.38 points in the stochastic fan-out arm and 51.04 points in the deterministic arm. Reverting just that bank's mixer dropped it by 57.48 and 47.56 points. Reverting its receiving LUTs dropped it by 0.98 and 0.42 points, respectively. The separate 512-example training probe showed a similar dependence. Those are interventions on co-adapted models. They demonstrate useful second-stage mixer computation while the two-bank comparisons show limited net validation accuracy gain from training deeper. Restoration data (archive path `experiments/results/step122-restoration.json.gz`)

At seed 42 and batch 128, five ordinary raw-softmax epochs used 24.55 s of training CPU. The stochastic statistical arm used 70.22 s and the deterministic arm 66.10 s. In the latter, 24.64 s were grouped entry evidence and 35.60 s were the optimizer stage. The new rule is simpler in what it accepts but costs more here because it gathers squared evidence and updates scaled history over every adjustable entry. The recorded process high-water RSS is about 171–173 MiB for the one-bank statistical pair. It includes the prepared schedule, diagnostics, and earlier conditions on reused workers. The batch-512 speedup demonstrates how changing execution frequency can improve this particular implementation cost.

The regular probe trajectories contain both validation mappings, accuracy, fixed-training CE and full-training CE at epoch boundaries, margins, ties, mass and calibration, per-family eligibility and resets, and hardware measurements. Sampled actual and counterfactual function changes use a fixed training probe. It may share examples with later reshuffled minibatches. The separately constructed anchored replay uses disjoint same-epoch training batches. Machine-readable curves (archive path `experiments/results/step122-curves.json.gz`)

## G. Minimal supported methodology

The strongest replicated simple method combines add-one count CE, fixed fan-out addition, global example-level statistical support at four, and deterministic commitment with positive current opposition. It learned all LUT families without marginal selection, additive write costs or conditional receiving fitting. Deterministic commitment exceeded one-in-64 commitment on each shallow circuit seed in both accuracy and count CE. It did not exceed the raw-softmax greedy control on every seed or every probability metric. The raw learner remains the comparison for predictive loss under raw logits and for efficiency. These experiments changed supervision and optimizer together, so the endpoint comparison between those two learners cannot attribute their difference to either component alone.

Stochastic commitment remains a useful way to control update frequency, especially when using large minibatches or when eligibility floods the step. Here the candidate count set by the memory rule mattered more than hypothetical pairwise thinning. The fixed-statistical-threshold runs did not motivate a new behavioral acceptance filter, conditional variant or support-threshold sweep. A single global absolute calibration was enough to diagnose why that reference struggled. The random-run initialization is promising on seed 42. Midpoint is the confirmed reference. Evidence for useful additional computation at depth comes chiefly from second-bank mixers. Training deeper did not produce a reliable accuracy premium in the measured single-seed composition runs.

The remaining questions include probability calibration under finite nonnegative counts, whether changing support retention can remove stale opposition without losing useful history, and the compute cost of refreshing every moment on every update. The numerical range control, stochastic independence, and exact local evidence are verified within the tested workload. They do not guarantee favorable collective interactions or transfer to other examples. The initialization, batch and composition comparisons used one circuit seed, and no broader architecture or alternate alphabet was tested. Fifteen epochs bound the observed learning window rather than establishing convergence.

## H. Reproduction

The architecture reference remains at `step121-research`. The trained Step 12.2 conditions and code are at `step122-research`. All full runs used the binarized 55,000/5,000 split with split seed 42, pixel threshold 128, and circuit seeds named in the table. Epoch shuffle seeds are 4201–4215, retaining the established first five. The stochastic seed is 122,000 plus circuit seed. The official test split remained reserved. Training uses independent processes and single-thread BLAS. The report records CPU from the timed training loop and high-water memory of the worker, including Python and prepared inputs. Absolute CPU comparisons are subject to the reported implementation and workload.

All 54 active tests passed. The package suite verifies normalized probabilities and loss on zero counts, exact direct score and feature interventions, forward and backward arithmetic, example-level scaled moments for all editable families, held-state partitioning and scale invariance, reproducible draw rates, negative and zero history, conditional reference compatibility, frozen simultaneous commit, and diagnostic immutability. A real five-epoch 2,048-example two-bank stochastic verification compared continuous training with a one-to-five epoch restart. Executable bits, pressure, every scaled moment, PCG64 state, and recorded trajectory matched exactly. Continuation verification (archive path `experiments/results/step122-resume.json`)

From the repository root with MNIST present:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
results=experiments/results
cp5="$results/step122-checkpoints/epoch5"
cp15="$results/step122-checkpoints/epoch15"
m5="$results/step122-models/epoch5"
m15="$results/step122-models/epoch15"
early="$results/step122-checkpoints/epoch1"
h=0.15987452864646912

learn() {
  python -m experiments.step122_learning --epochs 5 --checkpoints-dir "$cp5" \
    --models-dir "$m5" "$@"
}
python -m experiments.step122_learning --calibrate --output "$results/step122-calibration.json"
learn --condition raw-greedy --condition count-greedy --early-dir "$early" --workers 2 \
  --output "$results/step122-supervision.json.gz"
python -m experiments.step122_learning --condition stat --condition stat-deterministic --condition count-abs-prob \
  --epochs 1 --train-limit 8192 --validation-limit 512 --workers 3 \
  --checkpoints-dir artifacts/step122-pilots/checkpoints --models-dir artifacts/step122-pilots/models \
  --output "$results/step122-pilot.json.gz"
learn --condition stat --condition stat-deterministic --condition count-abs-prob-cal --condition count-abs-prob \
  --calibrated-h "$h" --early-dir "$early" --workers 4 --output "$results/step122-adaptation.json.gz"
learn --condition count-greedy-cal --calibrated-h "$h" --early-dir "$early" --workers 1 \
  --output "$results/step122-calibrated-reference.json.gz"
learn --condition stat-two --condition stat-two-sensitive --early-dir "$early" --workers 2 \
  --output "$results/step122-backward.json.gz"
learn --condition stat-high-eta --condition stat-deterministic-two --workers 2 \
  --output "$results/step122-directed.json.gz"
learn --condition stat-deterministic-random --condition stat-deterministic-parity \
  --condition stat-deterministic-runs --workers 2 --output "$results/step122-initialization.json.gz"
learn --condition stat-b64 --condition stat-b512 --condition stat-b512-matched --workers 2 \
  --output "$results/step122-batches.json.gz"
learn --condition raw-greedy --condition stat --condition stat-deterministic --seed 43 --seed 44 \
  --workers 3 --output "$results/step122-confirmation.json.gz"

mkdir -p "$cp15"
cp "$cp5/count-abs-prob-cal-42.npz" "$cp5/stat-deterministic-42.npz" "$cp15/"
python -m experiments.step122_learning --condition count-abs-prob-cal --calibrated-h "$h" \
  --epochs 15 --resume --workers 1 --checkpoints-dir "$cp15" --models-dir "$m15" \
  --output "$results/step122-extended-absolute.json.gz"
python -m experiments.step122_learning --condition stat-deterministic --epochs 15 --resume --workers 1 \
  --checkpoints-dir "$cp15" --models-dir "$m15" --output "$results/step122-extended-statistical.json.gz"
```

The read-only and plotting commands use the completed checkpoints above:

```sh
python -m experiments.step122_controls --anchor "$early/stat-deterministic-42.npz" \
  --output "$results/step122-frozen-controls.json.gz"
python -m experiments.step122_evidence --checkpoint "$early/stat-42.npz" --checkpoint "$cp5/stat-42.npz" \
  --checkpoint "$early/stat-deterministic-42.npz" \
  --checkpoint "$cp5/stat-deterministic-42.npz" --checkpoint "$cp5/stat-two-42.npz" \
  --checkpoint "$cp5/stat-two-sensitive-42.npz" --output "$results/step122-evidence.json.gz"
python -m experiments.step122_restoration --checkpoint "$cp5/stat-42.npz" \
  --checkpoint "$cp5/stat-two-42.npz" --checkpoint "$cp5/stat-two-sensitive-42.npz" \
  --checkpoint "$cp5/stat-deterministic-42.npz" --checkpoint "$cp5/stat-deterministic-two-42.npz" \
  --output "$results/step122-restoration.json.gz"

python -m experiments.step122_curves \
  --panel supervision:supervision,calibrated-reference \
  --panel adaptation:adaptation,directed/stat-high-eta \
  --panel composition:backward,directed/stat-deterministic-two,adaptation/stat,adaptation/stat-deterministic \
  --panel initialization:adaptation/stat-deterministic,initialization \
  --panel batch-dynamics:adaptation/stat,batches \
  --panel confirmation:supervision/raw-greedy,adaptation/stat,adaptation/stat-deterministic,confirmation \
  --panel continuation:extended-statistical,extended-absolute \
  --output "$results/step122-curves.json.gz"
python -m unittest discover
```

For the stochastic restart verification, use `--condition stat-two
--train-limit 2048 --validation-limit 256 --workers 1` in separate
checkpoint directories. Compare a continuous five-epoch run with a
one-epoch run followed by `--epochs 5 --resume`. Complete optimizer
state includes normalized first and second moments, per-entry exponents,
and PCG64 state. Checkpoint files (archive path `experiments/results/step122-checkpoints/README.md`) ·
Executable exports (archive path `experiments/results/step122-models/README.md`)
