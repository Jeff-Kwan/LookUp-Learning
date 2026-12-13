# Step 12.3 — Efficient statistical learning and computational composition

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Step 12.2 established that a shared two-moment learner can train every executable Lookup–Count–Lookup (LCL) table family. The next question was whether the cost belonged to the statistic or to its implementation. With that question isolated in a tagged replay, the investigation compared supervision, support and batch dynamics, sign history, and programmable composition.

## Experimental protocol

The principal panel used width 128 and the stratified MNIST split of 55,000 training and 5,000 validation examples, binarized at pixel intensity 128. The split seed was 42. Epoch order came from seeds 4201 onward, including the same image order across minibatch sizes. The official test partition was held out throughout. Each new condition received five full epochs. Related conditions shared circuit seeds, first-bank construction, and class projection wherever the design allowed. Count CE and raw-softmax CE are measured in nats per example on the same learned integer scores, whose argmax gives the same predictions under both mappings.

The engineering and architecture references use deterministic exact magnitude history, count supervision, midpoint first-bank initialization, global support four, and batch size 128. Architecture runs hold that learner fixed. Fan-out division is the sequential default, and the connectivity experiment has an explicit raw-additive sequential control. The fixed first 2,048 training examples are used for representation measurements and fitting diagnostic thresholds. The next 512 form a separate training probe. At the first update and quarter boundaries, sampled replays measure exact isolated and joint gain, actual simultaneous edits, and movement on up to 64 examples from the update and separate batches. The restoration assay uses the full separate probe and validation partition. Validation curves use all 5,000 examples at each quarter, and full training metrics are saved at each epoch boundary.

## A. Exact statistical learning is 1.89× faster on the matched replay

For each addressed LUT entry, the optimizer still retains signed evidence \(M\) and squared example evidence \(Q\). An accepted bit change resets both. A batch can have zero signed sum and positive squared sum, so cancellation still contributes to the state. The mixer reuses each ternary count sensitivity for \(qD\) and \(q^2|D|\), groups both into the selected unary addresses with the existing FP32 reductions, and removes redundant materialization during table selection. Alignment now uses ordinary multiplication by exact binary powers where both factors and their squares are normal. Wide exponent differences still use the original scaled fallback. Commitment clears accepted entries in the freshly merged state and defers full support materialization to diagnostics.

The deterministic gate compares \(M^2\) with \(H^2Q\) in the normalized representation for positive \(M,Q,Z\), where \(Z\) is current signed evidence. Values near the old FP32 boundary and outside the safe square range use the original rounded ratio for compatibility. Explicit support remains available in diagnostic and stochastic paths. Stage timing below groups some work into inclusive boundaries, so substage totals should not be added to their parent.

| Five-epoch seed 42 replay | Tagged Step 12.2 | Step 12.3 |
| --- | ---: | ---: |
| Training CPU seconds | 52.34 | 27.72 |
| Minibatch wall seconds | 53.50 | 34.12 |
| Worker wall seconds, with evaluation and saves | 61.47 | 46.15 |
| Peak process RSS, MiB | 179.75 | 179.97 |
| Forward CPU seconds | 2.66 | 3.02 |
| Exact direct terminal interventions and projection backward CPU seconds | 1.12 | 1.26 |
| Hidden backward CPU seconds | 0.015 | 0.016 |
| Grouped evidence CPU seconds | 19.75 | 13.28 |
| Mixer grouping CPU seconds | 17.40 | 10.88 |
| Receiving grouping CPU seconds | 1.43 | 1.39 |
| Head grouping CPU seconds | 0.90 | 0.98 |
| Optimizer and simultaneous publication CPU seconds | 28.03 | 9.30 |

This replay used Python 3.14.7, NumPy 2.5.3, and one BLAS thread on the four-CPU x86-64 host. Step 12.2's original 66.10-second number was measured separately. The contemporary before-and-after comparison is 52.34 to 27.72 CPU seconds, a 47.0% reduction at the same 2,150 updates and 275,000 examples. The 25-second target remained 2.72 seconds away. Per-update packed eligibility and commitment fingerprints, sampled support and behavior, quarter and epoch measurements, and the final packed program, all FP32 mantissas and exponents, and RNG state matched. Both learned executables scored 85.68% on training and 84.62% on validation, with validation count CE 1.14168 and raw CE 0.54202. Exact replay and timings (archive path `experiments/results/step123-equivalence.json`)

| Frozen profile, median CPU ms per update | Tagged | Optimized |
| --- | ---: | ---: |
| Count, fresh complete update | 22.40 | 11.72 |
| Count, mature complete update | 29.67 | 14.57 |
| Raw-softmax credit, complete update from the mature executable with fresh memory | 22.25 | 12.30 |
| Four random banks, fresh complete update | 39.13 | 23.96 |
| Mature mixer grouping | 9.89 | 5.90 |
| Mature scale alignment across families | 8.41 | 1.98 |
| Mature eligibility across families | 1.24 | 0.40 |
| Mature reset across families | 1.48 | 0.13 |

The profiles verified bitwise equality of grouped moments, opposing wishes, retained state, eligibility, accepted entries, and support. Replacing the shared four-case contraction with separate signed and squared contractions changed 1,755 FP32 lattice values in the fresh reference and 779 in the mature reference. Using a wide bincount reduction also changed the order of rounding and was slower than the existing indexed receiving accumulation. The optimized path keeps both original reduction orders. Most savings came from table selection and scale alignment. State arrays still use 10 bytes per entry, or 3,037,440 bytes for the one-hidden-bank model. Traced mature step peak fell from 10.50 to 9.50 MB and optimizer-only peak from 7.23 to 6.23 MB. Isolated mixer grouping used 5.82 MB versus 5.26 MB due to the faster address selection. Process RSS includes dataset and trace storage and stayed approximately flat in the five-epoch replay. Wall measurements include host scheduling. Fresh, mature, raw, and deep profiles (archive path `experiments/results/step123-profile.json`)

Direct FP32 and a fixed layerwise scale both matched scaled training during independent 32-update trajectories in each of the four profiled configurations. The physical retained moments, current signs, support scores, exact decisions, and bits all agreed across these 4,096-example windows. Fixed sequential fan-out gives a constant unit conversion per layer. It multiplies \(M\) by that factor and \(Q\) by its square, preserving support without changing the relative weights of observations. With separate addressed observations at \(2^{-145}\) and \(2^{90}\), the unscaled FP32 squares became zero and infinity. One common scale also lost the smaller address. The per-address path preserved support one at both. A fallback test on the per-receiver scale protects those rare cases, while the normal alignment route uses exact powers and leaves the checkpoint representation unchanged. The scaled implementation is the one verified over five epochs and retained for every supervision and graph. Numerical stress and fixed-scale controls (archive path `experiments/results/step123-profile.json`)

## B. Supervision changes the class program

| Seed 42, epoch 5 | Count-trained | Raw-softmax-trained |
| --- | ---: | ---: |
| Training accuracy at epoch 1 → 5 | 80.00% → 85.68% | 75.54% → 84.11% |
| Validation accuracy at epoch 1 → 5 | 79.66% → 84.62% | 73.92% → 81.22% |
| Count CE | 1.14168 | 2.23208 |
| Raw CE | 0.54202 | 0.62750 |
| Mean true-class count | 11.81 | 111.52 |
| Mean rival count | 1.74 | 102.98 |
| Mean total class-count mass | 27.50 | 1,038.35 |
| Mean true-to-best-rival margin | 4.57 | 3.32 |
| Zero class scores out of 50,000 | 23,739 | 0 |
| Expected calibration error, count mapping | 0.4945 | 0.7044 |
| Expected calibration error, raw mapping | 0.0541 | 0.0594 |
| Head unary LUTs \(0,\neg x,x,1\) | 1,042 / 133 / 105 / 0 | 49 / 327 / 366 / 538 |

The count-trained head shuts off most potential votes. The raw-trained head uses nearly three times as many input-dependent votes and retains a large constant offset. In both programs each active unary table awards one vote for a particular hidden bit value. Raw softmax is insensitive to an equal offset across classes, which helps explain why a high score mass can coexist with useful relative ranking. The count mapping rewards suppressing rival score mass. The objective therefore changes executable structure under the same statistical learner. At seed 42 the raw-trained model was behind even when both models were evaluated with raw CE. The maximum held-out score gaps were 21 and 28, with zero exact-zero FP32 shifted exponentials at both endpoints. Saturation and underflow therefore do not explain the observed seed-42 performance gap. Matched supervision (archive path `experiments/results/step123-supervision.json.gz`)

On the first 512 training examples, raw terminal wishes on the learned raw model were nonzero on 99.97% of feature examples and averaged 0.051 on correct and 0.449 on incorrect predictions. On the learned count model, count wishes covered 89.59% and averaged 0.046 and 0.073 in the same groups. Large graded wishes under softmax coexist with fewer than half as many commits across training, 5,946 versus 15,558. The raw arm recorded 557 consecutive reversals and the count arm recorded zero. Restoring only the first-bank mixer reduced validation accuracy to 41.96% under the raw-trained head and 33.04% under the count-trained head. Restoring only the receiving LUT gave 79.90% and 81.88%. Both classifiers rely materially on learned hidden relationships, with a larger effect from reverting the mixer in this assay. Paired input-bank restorations (archive path `experiments/results/step123-objective-restoration.json.gz`)

Raw supervision exercised the numerical fallback during training. Current nonempty head exponents ranged from −129 to +1 and hidden exponents from −67 to +2. The raw run logged 41 broad grouping rows across head updates and 266 across mixer updates. The count reference stayed between −6 and 0 and recorded no broad rows. The very small observations matter to moment representation even though full validation had no exact-zero shifted exponentials. Per-update scales and evidence (archive path `experiments/results/step123-supervision.json.gz`)

## C. Support and minibatch timing

| Seed 42 | Epoch 1 validation | Epoch 5 train | Epoch 5 validation | Count CE | Raw CE | Updates | Five-epoch commits | Training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| \(H=2, B=128\) | 83.36% | 88.57% | 87.12% | 1.03522 | 0.47815 | 2,150 | 48,565 | 28.52 |
| \(H=4, B=128\) | 79.66% | 85.68% | 84.62% | 1.14168 | 0.54202 | 2,150 | 15,558 | 27.72 |
| \(H=8, B=128\) | 69.98% | 79.17% | 78.56% | 1.36503 | 0.77795 | 2,150 | 8,499 | 28.63 |
| \(H=4, B=64\) | 79.48% | 85.91% | 84.88% | 1.13846 | 0.54699 | 4,300 | 14,785 | 44.89 |
| \(H=4, B=512\) | 79.92% | 85.75% | 84.90% | 1.14119 | 0.55336 | 540 | 15,902 | 15.55 |

With equal positive wishes, thresholds 2, 4, and 8 require 4, 16, and 64 observations. Under actual graded and conflicting evidence, the threshold controls when edits become available and how much the executable can change. At \(H=2\), 39,563 edits occurred in epoch one and 9,002 followed over the next four. That arm recorded 186 consecutive reversals, while \(H=4\) and \(H=8\) recorded zero. On the separate training probes the actual update increased count CE on 3 of 25 samples at \(H=2\) and 5 of 25 at each other threshold. Subadditivity was more common at low support. No sampled set with positive summed isolated gain became collectively harmful in this support panel. The same-batch exact replays and the held-out trajectory show that the early extra plasticity was useful on this seed. Support sweep (archive path `experiments/results/step123-support.json.gz`)

At fixed \(H=4\), the batch-512 arm processed the same 275,000 ordered images with one quarter as many commits *opportunities* as the batch-128 arm. It reached essentially the same count CE in 56% of the training CPU. The batch-64 arm made twice as many optimizer calls and committed fewer edits overall than batch 128. All three endpoints were within 0.28 percentage points. Frozen evidence accumulates per example. These runs still differ in the current evidence gate and in which fitted executable receives each later minibatch. The observed speedup at 512 comes from a different training schedule and is separate from the matched engineering speedup. Deterministic minibatch comparison (archive path `experiments/results/step123-batch.json.gz`)

The activity figures show accuracy and both CEs against installed edits and actual hidden bits changed on the sampled separate probes. Total changed feature-example pairs across the 25 sampled updates were 25, 47, and 217 for batches 64, 128, and 512. The support-two arm moved 592 pairs with batch 128. Thus similar aggregate edit counts can produce different amounts of movement. These measurements cover sampled updates only. [Support activity](figures/step123-support-motion.png) · [Minibatch activity](figures/step123-batch-motion.png)

## D. Sign-only history changes the candidates and costs more here

Sign adaptation kept graded FP32 backward propagation and the same positive-current gate. Its historical state is two unsigned 64-bit counters per entry, with integer-safe eligibility and exact serialization. The extra grouping required to retain the magnitude current-evidence gate was included in timing. Sign history used 16 bytes per entry versus 10 for scaled magnitude history, or 4,859,904 versus 3,037,440 bytes in the one-bank model. The selected vectorized count reducer and packed-popcount control gave identical counts, including partial bytes. On the two frozen states, the packed mixer count took about 0.218 CPU seconds for 16 batches, compared with 0.147–0.155 seconds vectorized.

The frozen experiment kept the executable, evidence stream, and current gate fixed. From the epoch-one midpoint checkpoint, the magnitude and sign mixers supplied 3,919 and 16,729 eligible entry-batches, with 3,076 in common. At the epoch-five random-runs checkpoint, the counts were 82 and 4,857, with 82 in common. Mixer Jaccard overlap was 0.175 and 0.017 respectively. Across the two fixtures, mixer support correlations were 0.600 and 0.531. Thus a positive correlation in scores coexists with sharply different threshold populations. In the controlled conflict at \(H=3\), 24 observations of \(+0.1\) against one of \(-1\) qualify by sign history alone. Changing the negative evidence to \(-8\) blocks the same sign candidate through the preserved current gate. This experiment tests the representation of history while keeping backward propagation graded. Frozen sign probe (archive path `experiments/results/step123-sign-probe.json.gz`)

The sign-trained model improved from 40.95% training and 40.64% validation at epoch one to 50.65% training and 50.30% validation at epoch five, with validation count CE 1.77302 and raw CE 1.43642. It committed 3,659 edits across its own changing executables, versus 15,558 for magnitude history, despite the much larger eligible populations under sign on the common frozen traces. This difference shows why one-step eligibility abundance cannot predict sustained plasticity after the two executables diverge. Sign training needed 51.04 CPU seconds versus 27.72. Under the tested fixed support threshold it was costly, learned much more slowly, and recovered little of the magnitude learner's predictive performance. Sign-only trajectory (archive path `experiments/results/step123-sign-learning.json.gz`)

In the exact sampled replays, sign updates improved count CE by 0.00527 on their own batch on average and worsened it by 0.01205 on the separate batch. Magnitude-history updates improved the corresponding averages by 0.00347 and 0.00093. The sign model moved about 0.92% of the head's separate-probe votes per sampled update, compared with about 0.05% under magnitude history. By epoch five sign committed 203 mixer, four receiving, and zero head edits. The magnitude model committed 906, 18, and eight. The loss of graded magnitude affected transfer and sustained support. Exact functional replay summary (archive path `experiments/results/step123-interference.json`)

## E. Initialization and latent computation

The random-run comparison used the initial median count standard deviation on 512 images and fixed the Bernoulli transition probability at \(1/\max(1,2\,\mathrm{median}\,\sigma)\). It was 0.0872, 0.0861, and 0.0896 for seeds 42, 43, and 44. Each pair visited the same initial receiver addresses because the first-bank mixers match. The three seeds gave 4,864, 4,944, and 4,843 visited addresses on the 2,048-image probe. The random-run background used 8.7–9.0% structural transitions and 16.1–17.3% observed adjacent sensitivity, compared with 0.13% structural transitions and 5.6–6.3% observed sensitivity for midpoint. Runs gave approximately 0.66–0.68 bits of mean initial feature entropy and midpoint gave about 0.4 bits. The Step 12.2 parity control had almost one bit of feature entropy and 100% observed sensitivity with only 81.60% final validation accuracy. Independent random bits gave 84.70% on that same seed. Archived seed-42 initialization controls (archive path `experiments/results/step122-initialization.json.gz`)

| Circuit seed | Midpoint epoch 1 validation | Runs epoch 1 validation | Midpoint epoch 5 train / validation | Runs epoch 5 train / validation | Midpoint / runs count CE at epoch 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 79.66% | 72.62% | 85.68% / 84.62% | 85.91% / 85.54% | 1.14168 / 1.11038 |
| 43 | 78.98% | 76.66% | 85.76% / 85.10% | 85.89% / 84.94% | 1.12301 / 1.10908 |
| 44 | 77.96% | 77.74% | 85.96% / 85.22% | 85.84% / 85.56% | 1.10112 / 1.15834 |

Midpoint started faster on all three seeds. Over the first 16 updates of seeds 43 and 44 the runs designs produced 125 and 102 eligible mixer entry-batches, compared with 243 and 183 under midpoint. The positive share of nonempty current mixer evidence stayed near half in both. The greater initial sensitivity under runs therefore came with a smaller population of statistically supported mixer edits at onset. Random runs ended ahead on accuracy for two seeds, with a mean paired gain of 0.37 percentage points, and lowered count CE on two seeds. Learned runs retain many structural transitions. Agreement with the closest upward or downward step on visited addresses increased from 92–93% initially to 98–99% after learning. Useful representations can develop within different initial transition densities. The mixed paired outcomes leave the random-run ranking seed- and metric-dependent. Random-run confirmations (archive path `experiments/results/step123-runs.json.gz`)

In the latent identity experiment all three second banks use the same mixer and enforce \(T[k]=0,T[k+1]=1\) at the two reachable identity addresses for each receiver. Their remaining bits form a midpoint threshold, independent random background, or phased parity background. The first-bank outputs, every second-bank output, all head votes, and the class scores matched exactly at initialization. The full-width assay forced every second-bank input low and high on eight examples, for 2,048 exact source interventions per condition. A separate fixture exhaustively checks source interventions on a small Boolean domain.

The latent tables differed from midpoint at 8,028 entries for random and 8,192 for parity. On the first training minibatch, random changed both physical moments on 11,225 of the 32,768 second-bank mixer entries. Parity changed the signed moment on 23,723 entries and the squared moment on 23,727. The initial eligible mixer populations were 62, 32, and 55 for midpoint, random, and parity. Both moments matched on both first-bank families, the second receiving family, and the head. An actual source intervention stays on the reachable identity addresses. A trial edit to an individual mixer value can move the count off those addresses and see a different Boolean response. This establishes a difference in the immediate learning neighborhood without any difference in initial computation. Initial trace and moment comparisons (archive path `experiments/results/step123-initial-traces.json.gz`)

| Second-bank background | Epoch 1 validation | Epoch 5 train / validation | Count CE | Raw CE | Second-bank occupied addresses | New unary dependencies | Validation after bank 2 restoration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Midpoint | 75.12% | 84.63% / 83.34% | 1.08736 | 0.68885 | 1,516 | 1,743 | 32.30% |
| Random bits | 75.06% | 84.70% / 84.30% | 1.04275 | 0.70580 | 716 | 769 | 32.00% |
| Phased parity | 69.32% | 85.82% / 85.56% | 1.07355 | 0.65715 | 466 | 488 | 43.04% |

All three start with 240 visited second-bank addresses on the fixed probe. The parity arm started slower and finished with the highest accuracy. Random finished with the lowest count CE and changed 168 visited receiving entries, compared with 30 for midpoint and 123 for parity. Restoring the exact initial second bank dropped validation accuracy by 42.52–52.30 percentage points. Each discovered a useful computation the original identity did not perform. The differences arise under matched execution at initialization, though the later rankings are still specific to seed 42. Latent trajectories (archive path `experiments/results/step123-latent.json.gz`) · Paired latent restorations (archive path `experiments/results/step123-latent-restoration.json.gz`)

## F. Sequential depth

The depth experiment matched the first bank and class projection. Extra banks had an exact identity program or independent random mixers and receiving bits. Internal credit used the signed finite difference of each downstream receiver and the same fixed fan-out denominator at every example. The model still learns all valid receiving addresses and both bits of every unary contribution. Restoring a bank tests dependence of the surrounding fitted program on that bank. Independent one-bank performance instead measures how well a shallower program can learn on its own.

| Seed 42 sequential case | Epoch 1 validation | Epoch 2 validation | Epoch 3 validation | Epoch 4 validation | Epoch 5 train / validation | Final count CE | Final raw CE | Training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One bank | 79.66% | 82.42% | 83.94% | 83.78% | 85.68% / 84.62% | 1.14168 | 0.54202 | 27.72 |
| Two, identity | 75.12% | 80.02% | 82.26% | 83.60% | 84.63% / 83.34% | 1.08736 | 0.68885 | 40.18 |
| Two, random | 56.30% | 68.94% | 76.22% | 80.66% | 82.51% / 81.42% | 1.12510 | 0.75536 | 39.46 |
| Four, identity | 67.14% | 75.06% | 73.60% | 62.88% | 41.41% / 41.42% | 1.63488 | 2.20550 | 57.01 |
| Four, random | 10.44% | 10.30% | 10.80% | 11.12% | 11.72% / 10.96% | 2.30265 | 8.75763 | 55.49 |

Two random banks can train. Resetting the learned second bank to its random initializer reduced validation accuracy to 16.40%, and resetting just its receiving tables gave 21.64%. Replacing those tables with the nearest threshold preserved validation accuracy, though it changed 1.89% of receiving example outputs on the fixed fitting probe. The useful shift here included moving from the random count interpretation to a largely threshold-like one. The four-random chain preserved distinct representations for 2,047 of 2,048 probe examples and moved very little, with only 353 hidden-family commits. Its initially nonzero earlier-bank additive wishes agreed in sign with exact end-to-end forcing on 73.3% and 71.1% of sampled cases in banks one and two. Agreement was about 99.2% at bank three. Wide coverage and diverse codes did not yield coherent early-bank updates.

Four identity banks learned initially and then collapsed. The first bank made 65,296 commits and dropped from 0.457 to 0.130 bits of mean feature entropy. The number of distinct final-bank probe codes fell from 2,047 to 776. Restoring an individual later bank reduced endpoint accuracy by 14.30–26.32 points even at that collapsed checkpoint. Reverting the mixers explains most of these drops. Replacing any one of the learned receiving banks by its nearest threshold changed endpoint accuracy by less than 0.1 point. The random and identity failures were qualitatively different. The random chain rarely gathered enough useful evidence to change. The identity chain learned, moved heavily in the first bank, and then lost representational and held-out accuracy. Sequential depth runs (archive path `experiments/results/step123-depth.json.gz`) · Depth restorations (archive path `experiments/results/step123-depth-restoration.json.gz`)

## G. Connectivity and local intervention semantics

The four-bank comparison matches initial execution through each hidden bank and the class projection. Accumulating connectivity reads the concatenation of earlier hidden banks at each step. The head reads only the last bank, and there are no direct image bypasses. XOR uses a fixed skip XOR with an initially zero, programmable correction branch. Count-additive puts one fixed coordinate bit into the usual receiving count. Its other contributions and its receiving LUT are programmable. Sequential and XOR models have 451,584 editable bits, count-additive has 451,968, and accumulating has 599,040. Accumulating exposes input spans of 128, 256, and 384 bits to its later banks, compared with 128 programmable inputs per later bank for the other three. All four have four sequential hidden levels along the longest path.

A source can influence both the fixed shortcut and a unary mixer contribution within a residual block. For count-additive its local count jump is the programmable difference plus one and can be 0, 1, or 2. The implementation evaluates both joint count addresses before computing the difference. For XOR, forced-zero output is the zero-forced branch bit and forced-one output is the complement of the one-forced branch bit. A branch-parameter intervention holds the skip fixed and gets the local polarity factor from that skip. These joint source differences are exact within a block. Summing local credits through reconvergent paths remains a first-order additive approximation. Equal units are preserved by using raw addition through every graph path and including a raw-additive sequential control. The independent small Boolean fixtures force whole sources and individual entries, check unequal-length path merges against scalar local interventions, and compare packed execution and resumed state.

| Four-bank case | Epoch 1 validation | Epoch 5 train / validation | Count CE | Raw CE | Unique final codes / 2,048 | Training CPU s | Hidden backward CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential, raw-additive | 67.14% | 41.41% / 41.42% | 1.63488 | 2.20550 | 776 | 57.78 | 3.48 |
| Accumulating | 73.34% | 75.71% / 76.26% | 1.19621 | 0.99663 | 1,695 | 72.28 | 6.55 |
| XOR residual | 69.02% | 81.62% / 81.30% | 1.16242 | 0.79222 | 1,977 | 59.44 | 3.66 |
| Count-additive residual | 72.76% | 43.63% / 42.44% | 1.62923 | 3.04215 | 887 | 50.53 | 3.10 |

Raw-additive and fixed-fan-out sequential training produced the same five-epoch trajectory, the same packed executable, and identical optimizer mantissas after restoring the expected per-bank exponent shifts of 21, 14, 7, and 0. Hidden backward magnitudes were therefore a unit conversion in that controlled chain. The collapse persisted under both choices. Accumulating connectivity retained much more diversity than sequential and added 4,120 final-bank unary dependencies, with greater capacity and hidden-backward cost. Count-additive remained close to the collapsed chain and incurred 76,084 first-bank mixer commits. Adding a fixed bit can seed an identity, while the downstream receiving LUT can learn to ignore it. XOR retained 0.714 bits of final feature entropy and required only 5,341 first-bank mixer commits. Its fifth-epoch accuracy improved on the four-bank controls while staying below the shallow count reference. Connectivity trajectories (archive path `experiments/results/step123-connectivity.json.gz`) · Sequential scale equivalence (archive path `experiments/results/step123-chain-equivalence.json`)

The XOR model relied on both paths. Setting one fixed skip to zero dropped accuracy by 67.36–76.50 points across the three residual banks. Returning only a bank's trainable branch to its original zero-correction execution, preserving the skip, still cost 32.88–46.76 points. Reverting just the branch mixer cost 27.86–47.02 points. For count-additive, eliminating the fixed input removed only 0.78 points at the final residual, though it cost 16.42 points at bank two. The fixed-ablation contrast measures which parts of the fitted programs still act on their skip. In accumulating connectivity, restoring bank four cost 33.90 points, with 33.10 from the mixer-only restoration. Replacing the same receiving family by the nearest upward or downward thresholds on the 2,048-image fitting probe cost 0.90 points. On the XOR program, closest thresholds for individual banks changed full validation by at most 0.02 points, despite the large cost of reverting their mixers or their shortcuts. The measured useful computation was predominantly learned unary relationships working with a mostly threshold-like count interpretation. Graph ablations and separate-probe effects (archive path `experiments/results/step123-connectivity-restoration.json.gz`)

## H. Conditional stochastic prioritization

The four-identity chain provided a concrete trigger. At update 1,721 in epoch five, the 12 sampled isolated edits predicted +0.12622 nats of fitting gain summed over the set. Replaying the same set jointly gave −0.000177. The full 86-edit update lost 0.18594 nats on that minibatch and 0.23348 on the separate examples. Update 2,043 also reversed from positive isolated sum to a negative sampled joint, even though its full commit helped. These cases establish real interference with the exact executable. They do not isolate it as the sole cause of the five-epoch collapse. A two-identity case also showed a full three-edit reversal from +0.01139 isolated sum to −0.00835 actual fitting gain, with positive independent transfer. The stronger four-bank case was selected for a single paired test.

The stochastic priority uses \(1-\exp[-(A-H)_+]\) with the same graded positive-current gate and reset on commitment. The fixed-probability control is calibrated on the deterministic epoch-one executable and retained moments, freezing the code over the first 32 batches of order seed 4202. The 255 eligible opportunities gave 19.18 expected commitments, yielding fixed probability 0.075220458. Both stochastic arms trained from the same original initialization with the same order and random stream seed. Actual edit counts are reported separately because the eligible populations change with the trajectory. Matched frozen calibration and intervention replays (archive path `experiments/results/step123-priority.json.gz`)

| Four-identity commitment | Epoch 1 validation | Epoch 5 train / validation | Final count CE | Final raw CE | Realized commits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 67.14% | 41.41% / 41.42% | 1.63488 | 2.20550 | 71,682 |
| Evidence-dependent | 70.42% | 40.11% / 38.38% | 1.75293 | 2.58151 | 65,330 |
| Uniform matched at calibration | 72.88% | 31.62% / 32.12% | 1.86409 | 2.97708 | 68,514 |

Evidence priority finished ahead of the uniform stochastic control with slightly fewer realized edits and a different trajectory. Both stochastic programs collapsed and finished behind the deterministic program. On a frozen probe the expected number of draws can be paired. Over a changing program the number of eligible entries and realized edits are endogenous. This comparison gives no sustained case for adding priority to the minimal learner. Conditional trajectories (archive path `experiments/results/step123-priority.json.gz`)

The worst sampled full fitting-batch loss increased by 0.18594 under deterministic commitment, 0.08563 under priority, and 0.08197 under uniform thinning. Fitting loss increased on 3, 5, and 7 of 25 sampled actual updates, respectively. Positive isolated sums becoming negative joint gains occurred on two deterministic samples and three priority samples. Smaller worst cases were accompanied by more frequent harmful updates, and the sampled changes did not track cumulative validation performance. Exact sampled replays (archive path `experiments/results/step123-interference.json`)

### Historical opposition

In a frozen assay with retained versus fresh state, the shallow \(H=2\) checkpoint blocked 3,516 otherwise eligible entry-batches through initially negative history. Of 34 distinct sampled flips, 11 helped on separate training examples, 19 hurt, and four had no effect. The shallow \(H=4\) checkpoint blocked six entry-batches belonging to two distinct entries. This establishes disagreement with contemporary evidence without showing a sustained predictive cost in the shallow reference.

The four-identity checkpoint after epoch one showed a materially different failure. Initially negative history blocked 3,318 of 3,610 fresh-eligible entry-batches. All 34 distinct sampled blocked flips helped on 512 separate training examples, with mean exact count-CE gain 0.00742. Twenty-three sampled history-enabled edits also averaged a positive independent gain. At epoch five, 30 of 31 sampled blocked edits helped independently, while 24 of 26 history-enabled edits helped. This simultaneous useful persistence and stale opposition motivated one example-exposure timescale on the four-identity chain. An edit that transfers in this frozen assay is still a counterfactual on its own. Its benefit can change when other edits are applied. Paired replay on fixed executables (archive path `experiments/results/step123-interference.json`)

The forgetting arm halves the weight of an observation every 55,000 subsequent examples. Within each batch, the newest observation has unit weight and the oldest has the decay appropriate to its position. The first moment uses that weight and the second moment uses its square. Prior moments decay by the exposure for the whole batch. The positive-current gate still uses the original unweighted evidence. In a read-only replay of the epoch-one executable over 8,192 later images, the rule added 1,507 eligible entry-batch events and removed 33, while preserving 33,983. Of the added events, 714 belonged to entries with initially negative history. Nine of 11 sampled newly eligible flips helped on a disjoint 512-image training probe. The sampled lost flip helped as well. Exposure-weighted study (archive path `experiments/results/step123-forgetting.json.gz`)

With an adapting executable, forgetting declined from 63.53% training and 63.12% validation at epoch one to 30.81% training and 30.96% validation at epoch five. Validation count CE rose to 1.90735 and raw CE to 2.47101. The deterministic reference finished at 41.41% training and 41.42% validation and kept 776 distinct final codes on the fixed probe, compared with 394 under forgetting. The weighted arm committed 89,159 edits versus 71,682 in the reference. For 88,557 of its edits the unweighted current minibatch alone still fell below \(H=4\), so almost all the commits depended on retained evidence. The implementation spent 92.92 training CPU seconds in this comparison, including the additional weighted reduction. Releasing useful isolated candidates in the frozen probe came with greater turnover and worse performance in the full run. The tested forgetting timescale is absent from the minimal method. Forgetting trajectory and retained state (archive path `experiments/results/step123-forgetting.json.gz`)

## I. Seed confirmation and sustained learning

| Five-epoch one-bank accuracy | Seed 42 train / validation | Seed 43 train / validation | Seed 44 train / validation | Mean validation |
| --- | ---: | ---: | ---: | ---: |
| Count CE, \(H=4,B=128\) | 85.68% / 84.62% | 85.76% / 85.10% | 85.96% / 85.22% | 84.98% |
| Raw-softmax CE, \(H=4,B=128\) | 84.11% / 81.22% | 84.91% / 83.84% | 84.89% / 83.62% | 82.89% |
| Count CE, \(H=2,B=128\) | 88.57% / 87.12% | 89.10% / 88.26% | 88.29% / 87.46% | 87.61% |
| Count CE, \(H=4,B=512\) | 85.75% / 84.90% | 86.34% / 86.14% | 86.34% / 85.68% | 85.57% |

Count-trained programs beat raw-trained programs on accuracy and both CE mappings at all three tested seeds. Lower support improved accuracy by 2.24–3.16 points and reduced both losses on each seed. Batch 512 improved accuracy by 0.28–1.04 points while using 15.55–16.96 training CPU seconds across the seeds. Count CE under batch 512 was higher on seed 44, by 0.0386, even with higher accuracy. The two changes were tested separately. Shallow confirmation trajectories (archive path `experiments/results/step123-confirmation.json.gz`)

| Four-bank seed | Sequential train / validation | XOR train / validation | Sequential / XOR count CE | Distinct final probe codes, sequential / XOR |
| --- | ---: | ---: | ---: | ---: |
| 42 | 41.41% / 41.42% | 81.62% / 81.30% | 1.63488 / 1.16242 | 776 / 1,977 |
| 43 | 54.11% / 52.84% | 79.32% / 79.24% | 1.50724 / 1.16028 | 718 / 1,903 |
| 44 | 36.99% / 36.94% | 70.50% / 70.12% | 1.72051 / 1.26154 | 500 / 1,952 |

XOR retained more representation diversity and better accuracy on all three circuits than the matched deep sequential reference. Seed 44 still fell from 79.00% at epoch four to 70.12% at epoch five, despite retaining many distinct codes. Diversity supports a diagnosis of collapse in the sequential models. It does not guarantee stable discrimination in XOR. Depth confirmation trajectories (archive path `experiments/results/step123-composition-confirmation.json.gz`)

| Seed 42 continuation | Epoch 5 train / validation | Epoch 10 train / validation | Epoch 15 train / validation | Final count CE | Final raw CE | Total training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Count reference | 85.68% / 84.62% | 86.51% / 85.66% | 87.18% / 86.24% | 1.05138 | 0.49265 | 92.58 |
| Count support two | 88.57% / 87.12% | 89.42% / 88.00% | 89.56% / 88.20% | 1.00758 | 0.45317 | 92.10 |
| Count batch 512 | 85.75% / 84.90% | 87.25% / 86.66% | 87.38% / 86.76% | 1.06275 | 0.49415 | 48.92 |
| Raw softmax | 84.11% / 81.22% | 86.16% / 83.14% | 87.23% / 83.80% | 2.22941 | 0.54137 | 91.82 |
| Count XOR, four banks | 81.62% / 81.30% | 84.88% / 84.58% | 86.09% / 84.94% | 1.05759 | 0.68029 | 181.64 |

These runs resumed their saved epoch-five checkpoints on the established order prefix. The restored count reference matched the archived fifteen-epoch program, RNG, moment array bytes, per-family decision counts, and sampled update replays. Its common telemetry agreed except for seven serialized count-CE values that differed by one FP32 ulp, including the duplicate epoch-four endpoint in the curve data. The five-epoch contemporaneous engineering receipt separately compares the exact masks for all 2,150 updates. Continued trajectories (archive path `experiments/results/step123-continuation.json.gz`) · Reference continuation verification (archive path `experiments/results/step123-continuation-equivalence.json`)

The XOR chain kept refining, with an accuracy dip at epoch eleven and higher accuracy again by epoch fifteen. Its final bank retained 1,960 distinct codes of 2,048 and 740 newly active inputs, up from 675 after epoch five. Restoring each later bank to its original exact identity cost 26.08–50.48 points, while switching each correction receiving bank to its nearest threshold changed accuracy by at most 0.10 points. Both shortcut and mixer effects therefore persisted with longer training. The shallow support-two learner kept its lead with little additional turnover after epoch five. Batch 512 retained its throughput advantage over fifteen epochs. The raw-trained program continued improving raw CE as well, while preserving the large distinction in normalized count CE. The four-bank XOR result supports compositional learning. Its accuracy remained below the simpler shallow count alternatives on this dataset. [Fifteen-epoch trajectories](figures/step123-continuation.png) · Continued XOR restoration (archive path `experiments/results/step123-continued-restoration.json.gz`)

## Training fit and generalization

Training accuracy here evaluates the **same epoch-end executable** on all 55,000 training examples. Validation uses the same executable on the fixed 5,000 examples. Neither accuracy is an average of scores from changing minibatch programs. The quarter-epoch training probe has 2,048 examples and remains a separate measurement. Paired accuracy and loss for every measured epoch (archive path `experiments/results/step123-generalization.json.gz`)

| Diagnostic case, seed 42 unless indicated | Earlier epoch, train / validation | Later epoch, train / validation | What the pair shows |
| --- | ---: | ---: | --- |
| Four sequential, identity, epochs 2 → 5 | 75.65% / 75.06% | 41.41% / 41.42% | Training and validation fall by about 34 points each |
| Four random, epochs 2 → 5 | 11.18% / 10.30% | 11.72% / 10.96% | Persistent near-chance fit on both partitions |
| Sign-only history, epochs 1 → 5 | 40.95% / 40.64% | 50.65% / 50.30% | Some learning with a large remaining training-fit deficit |
| XOR, seed 44, epochs 4 → 5 | 79.19% / 79.00% | 70.50% / 70.12% | A late decline on both partitions despite a small gap |
| Raw softmax, epochs 5 → 15 | 84.11% / 81.22% | 87.23% / 83.80% | Both improve, with a wider generalization gap |
| Count support two, epochs 5 → 15 | 88.57% / 87.12% | 89.56% / 88.20% | Both improve, with a small stable gap |

The principal deep failure is loss of training fit. For the four-identity chain, training count CE increased from 1.20308 to 1.63210 as validation count CE increased from 1.21649 to 1.63488. Count-additive, both stochastic arms, and the forgetting arm also deteriorated on the training partition. This is evidence of unstable adaptation, alongside the exact replay and representation losses. The four-random and sign-only runs leave large training error even at their best measured endpoints. The same one-bank architecture with magnitude history fits far better than sign history, and the same-depth identity chain initially fits much better than the four-random chain. Those matched controls point to learning and initialization limits on this schedule. A small generalization gap by itself gives no evidence about the maximum representational capacity.

The raw objective has a distinct generalization shortfall. At epoch 15 it slightly exceeds the count reference on training accuracy, 87.23% versus 87.18%, while trailing it on validation, 83.80% versus 86.24%. It also has lower training raw CE, 0.40708 versus 0.46730, and higher validation raw CE, 0.54137 versus 0.49265. The raw model's accuracy gap grows from 1.62 points at epoch one to 3.43 at epoch fifteen. The final count reference gap is 0.94. That is consistent with more training-set specialization under raw supervision on seed 42. Its validation accuracy and raw CE still improve over the full continuation. Across seeds 43 and 44 the five-epoch raw gap is smaller than at seed 42, at 1.07 and 1.27 points. [Paired learning trajectories](figures/step123-training-validation.png) · [Five-epoch accuracy gaps](figures/step123-generalization-gap.png)

## Minimal supported methodology

Use the ordinary programmable unary mixer, receiving LUT, and dense unary class projection with exact finite terminal interventions. Retain deterministic, globally shared magnitude statistics and the numerical fallback. The exact implementation changes merit adoption because they preserved the reference path. The measured sign approximation, evidence-priority stochastic commitment, and fixed forgetting timescale did not improve on the comparable deterministic magnitude reference. The four-bank XOR case supports both a trainable correction and a fixed skip, with exact local repeated-source algebra and approximate addition across reconvergent paths.

On the shallow MNIST geometry, evidence threshold and batch size each change behavior without requiring another learning mechanism. Support two had the strongest tested predictive trajectory and batch 512 offered the tested CPU tradeoff. Their joint behavior remains unresolved. Latent table backgrounds and random-run initialization matter for evidence and representation. Their rank depends on the comparison. Additional depth can be useful within a fitted program even when a separately trained shallow program scores better. Results are from one dataset split and three circuit seeds for the selected comparisons. Raw-softmax numerical range and general graph reconvergence remain genuine constraints.

## Reproduction and artifacts

Run from the repository root with the four MNIST gzip inputs under `data/mnist`. Model initialization, training orders, and random draws have explicit seeds. Use one BLAS thread per process. The example commands write into the ignored artifact directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
step123_repo="$PWD"
step123_out="$PWD/artifacts/step123-repro"
step123_reference="$step123_out/tagged"
mkdir -p "$step123_reference"
git archive step122-research lcl experiments | tar -xf - -C "$step123_reference"

(
  cd "$step123_reference"
  python -m experiments.step122_learning --data-dir "$step123_repo/data/mnist" \
    --condition stat-deterministic --epochs 5 --workers 1 \
    --checkpoints-dir "$step123_out/tagged-checkpoints" \
    --models-dir "$step123_out/tagged-models" --output "$step123_out/tagged.json.gz"
)
python -m experiments.step122_learning --condition stat-deterministic --epochs 5 --workers 1 \
  --checkpoints-dir "$step123_out/checkpoints/epoch5" --early-dir "$step123_out/checkpoints/epoch1" \
  --models-dir "$step123_out/models/epoch5" --output "$step123_out/step123-optimized-reference.json.gz"
PYTHONPATH="$step123_reference" python experiments/step123_trace.py \
  --output "$step123_out/tagged-decisions.json.gz"
python -m experiments.step123_trace --output "$step123_out/optimized-decisions.json.gz"
python -m experiments.step123_equivalence --reference "$step123_out/tagged.json.gz" \
  --optimized "$step123_out/step123-optimized-reference.json.gz" \
  --reference-decisions "$step123_out/tagged-decisions.json.gz" \
  --optimized-decisions "$step123_out/optimized-decisions.json.gz" \
  --output "$step123_out/step123-equivalence.json"
python -m experiments.step123_profile --output "$step123_out/step123-profile.json"
```

```sh
panel123() {
  step123_panel="$1"
  shift
  python -m experiments.step123_learning --epochs 5 --workers 3 \
    --checkpoints-dir "$step123_out/checkpoints/epoch5" --models-dir "$step123_out/models/epoch5" \
    --output "$step123_out/step123-$step123_panel.json.gz" "$@"
}
panel123 supervision --condition raw-exact
panel123 support --condition support2 --condition support8
panel123 batch --condition batch64 --condition batch512
panel123 sign-learning --condition sign
panel123 runs --condition count-exact --condition runs --seed 43 --seed 44
panel123 latent --condition two-identity --condition latent-random --condition latent-parity
panel123 depth --condition two-random --condition four-identity --condition four-random
panel123 connectivity --condition four-additive --condition four-accumulating \
  --condition four-xor --condition four-count-additive
python -m experiments.step123_initialization --output "$step123_out/step123-initial-traces.json.gz"
python -m experiments.step123_sign \
  --checkpoint experiments/results/step122-checkpoints/epoch1/stat-deterministic-42.npz \
  --checkpoint experiments/results/step122-checkpoints/epoch5/stat-deterministic-runs-42.npz \
  --output "$step123_out/step123-sign-probe.json.gz"
python -m experiments.step123_chain_equivalence --fixed "$step123_out/step123-depth.json.gz" \
  --additive "$step123_out/step123-connectivity.json.gz" --output "$step123_out/step123-chain-equivalence.json"
panel123 confirmation --condition raw-exact --condition support2 --condition batch512 --seed 43 --seed 44
panel123 composition-confirmation --condition four-identity --condition four-xor --seed 43 --seed 44

mkdir -p "$step123_out/checkpoints/epoch15"
for step123_case in support2 batch512 raw-exact four-xor stat-deterministic; do
  cp "$step123_out/checkpoints/epoch5/$step123_case-42.npz" "$step123_out/checkpoints/epoch15/"
done
python -m experiments.step123_learning --epochs 15 --workers 3 --resume \
  --condition support2 --condition batch512 --condition raw-exact --condition four-xor \
  --checkpoints-dir "$step123_out/checkpoints/epoch15" --models-dir "$step123_out/models/epoch15" \
  --output "$step123_out/step123-continuation.json.gz"
python -m experiments.step122_learning --epochs 15 --workers 1 --resume --condition stat-deterministic \
  --checkpoints-dir "$step123_out/checkpoints/epoch15" --models-dir "$step123_out/models/epoch15" \
  --output "$step123_out/step123-extended-reference.json.gz"
python -m experiments.step123_equivalence --epochs 15 \
  --reference experiments/results/step122-extended-statistical.json.gz \
  --optimized "$step123_out/step123-extended-reference.json.gz" \
  --output "$step123_out/step123-continuation-equivalence.json"

python -m experiments.step123_learning --epochs 1 --workers 1 --condition four-identity \
  --checkpoints-dir "$step123_out/checkpoints/epoch1" --models-dir "$step123_out/models/epoch1" \
  --output "$step123_out/four-identity-calibration.json.gz"
python -m experiments.step123_priority --workers 2 \
  --calibration-checkpoint "$step123_out/checkpoints/epoch1/four-identity-42.npz" \
  --deterministic-reference "$step123_out/step123-depth.json.gz" \
  --checkpoints-dir "$step123_out/checkpoints/epoch5" --models-dir "$step123_out/models/epoch5" \
  --output "$step123_out/step123-priority.json.gz"
python -m experiments.step123_forgetting \
  --reference-checkpoint "$step123_out/checkpoints/epoch5/four-identity-42.npz" \
  --frozen-checkpoint "$step123_out/checkpoints/epoch1/four-identity-42.npz" \
  --checkpoints-dir "$step123_out/checkpoints/epoch5" --models-dir "$step123_out/models/epoch5" \
  --output "$step123_out/step123-forgetting.json.gz"
```

For a restoration, pass one or more `--checkpoint PATH` arguments to `python -m experiments.step123_diagnostics` and an `--output PATH`. The fitted model and optimizer are fingerprinted before and after the diagnostic. For frozen-history replay and aggregation, `python -m experiments.step123_interference` accepts each `--archive PATH` and `--checkpoint PATH` separately. The full archive preserves fixed-probe scores, model metadata, timing, and per-update commitment telemetry. NPZ checkpoints save optimizer moment mantissas and exponents or sign counters, Boolean programs, the data order prefix, and PCG64 state. Packed JSON programs can execute independently from the NumPy learner. [Reports and exact result files](../../experiments/results/README.md) · Model files (archive path `experiments/results/step123-models/README.md`) · Checkpoints (historical path `experiments/results/step123-checkpoints/README.md`)

The figures are generated from the archived results and show all plotted quarter-epoch points against training examples, updates, and training CPU. The two activity plots use the alternative axes described in Section C. [Figure inventory](figures/README.md) · Complete plotted data (archive path `experiments/results/step123-curves.json.gz`)

```sh
python -m experiments.step123_curves --figures "$step123_out/figures" \
  --panel 'supervision:optimized-reference,supervision,runs/count-exact,confirmation/raw-exact' \
  --panel 'support:optimized-reference,support,runs/count-exact,confirmation/support2' \
  --panel 'batch:optimized-reference,batch,runs/count-exact,confirmation/batch512' \
  --panel 'sign-history:optimized-reference,sign-learning' \
  --panel 'initialization:optimized-reference,runs,step122-initialization/stat-deterministic-runs,step122-initialization/stat-deterministic-random,step122-initialization/stat-deterministic-parity' \
  --panel 'latent-identity:latent' --panel 'sequential-depth:optimized-reference,latent/two-identity,depth' \
  --panel 'connectivity:connectivity' --panel 'composition-confirmation:depth/four-identity,connectivity/four-xor,composition-confirmation' \
  --panel 'conditional-adaptation:depth/four-identity,priority,forgetting' \
  --panel 'continuation:extended-reference,continuation' \
  --activity-panel 'batch-motion:optimized-reference,batch' \
  --activity-panel 'support-motion:optimized-reference,support' \
  --output "$step123_out/step123-curves.json.gz"
python -m experiments.step123_generalization --figures "$step123_out/figures" \
  --output "$step123_out/step123-generalization.json.gz"
python -m unittest discover -q
python -S -m unittest discover -q
```

Normal discovery passed 80 tests. Discovery without site packages ran 31 entries with the 12 expected NumPy-dependent skips. The independent fixtures cover rounded eligibility boundaries and numerical limits, cancellation with positive squared evidence, exact terminal interventions, frozen partitioning, sign-counter overflow, latent identity and joint residual forcing, additive graph merges, atomic commits, read-only diagnostics, and complete continuation. [Test inventory](../../tests/README.md)
