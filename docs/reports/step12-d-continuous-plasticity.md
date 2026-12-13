# Step 12.d — Continuous constructive LCL

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

The tanh experiments below record historical configurations. The current training code uses additive accumulators.

The current learner builds a shallow Lookup–Count–Lookup program from an empty executable. A prospective pool develops new modules against the current class scores. Each module earns admission or retirement through accumulated evidence, and a soft bit budget can make the two decisions respond in opposite directions as the program grows.

On MNIST, the best matched 100-epoch cold start reached **86.52% validation accuracy with 379 active modules and 899,367 logical LUT bits**. It used fixed receivers and bounded tanh readiness. Additive readiness finished at **86.22% with 385 modules and 913,605 bits**. The small endpoint gap comes from one seed. The clearer differences were between receiver types on count-based synthetic tasks and between budget settings that produced very different amounts of turnover.

## Why the original runs stalled

The original stochastic acquisition and turnover runs admitted zero modules in 60 MNIST epochs. The committed programs stayed empty, with uniform class probabilities, 9.88% validation accuracy, and cross-entropy of 2.30259. The prospective pool still developed candidates. At epoch five, adding one frozen candidate would have reduced cross-entropy by 0.03254 on the full training split, yet its stored admission readiness was −0.119. The original rule gave negative readiness zero chance of admission. This check showed that candidate development could find a useful module even while the admission rule kept the program empty. Archived runs and checkpoint analysis (historical path `experiments/results/step12d/README.md`)

## Executable and prospective pool

A module applies one unary Boolean lookup to each input and sums the resulting bits. Its receiving lookup maps that integer count to one activation bit. A unary head then maps the activation bit to a vote for each class. The executable sums votes from all committed modules. Training uses count cross-entropy, with one pseudocount per class. A class with vote count $S_c$ has probability $\frac{S_c+1}{\sum_j S_j+C}$ for $C$ classes.

The **fixed receiver** outputs one at a count of 392 or greater on MNIST, half the 784 input bits. The cutoff stays fixed as the mixer learns. The **programmable receiver** starts at the same cutoff and can edit individual count addresses, including ones that produce multiple transitions. Mixer and head bits are trainable in both modes.

The prospective pool has 64 slots. In the original mode, each candidate develops against the same frozen committed scores with its own votes included in its working classifier. Admission evidence measures the loss reduction from adding those votes. Retirement evidence measures the loss reduction from removing a sampled module's votes. At most 64 active modules are sampled uniformly per batch, without replacement. Several changes can qualify against the same frozen scores. The realized joint gain can differ from the sum of their isolated gains.

## Unified additive readiness

Signed evidence $x$ is normalized before accumulation. For an edit with per-example gains $g_i$, this is $\frac{\sum_i g_i}{\sqrt{N\sum_i g_i^2}}$, with zero evidence when the denominator vanishes. For module presence, $N$ is the batch size. For a LUT bit, $N$ is the number of visits to its address in the batch. Bit evidence is oriented towards flipping the current bit.

| Accumulator | Update in stored evidence units | Current comparison settings |
| --- | --- | --- |
| Additive | $s\leftarrow\gamma s+x$ | Retain 0.99 for admission and retirement readiness, and 1.0 for bit inertia |
| Bounded tanh | $r\leftarrow\tanh(r+ax)$ | Evidence scale $a=0.1$, with no explicit decay |

The additive factor is the fraction of the previous state retained per update. An active module's retirement history updates when sampled. Additive thresholds default to $K_{\mathrm{bit}}=0.5$ and $K_{\mathrm{module}}=1$. Tanh stores readiness directly in $[-1,1]$. Its thresholds default to $0.5a$ and $a$, or $0.05$ and $0.1$ at scale $0.1$. Explicit thresholds use the accumulator's stored units. A bit flip resets that bit's history to zero. Loading an older tanh checkpoint converts stored readiness and thresholds by multiplying them by $a$.

### Budget, retirement, and replacement

Let $b$ be committed logical LUT bits divided by the budget in bits, measured before the current batch's changes, and let $K$ be the module threshold. The additive gates use $s_{\mathrm{on}}-b\ge K$ for admission and $s_{\mathrm{off}}+b>K$ for retirement. The deterministic tanh gates use $r_{\mathrm{on}}-b(1-K)\ge K$ and $r_{\mathrm{off}}+b(1+K)>K$. At full budget the tanh cutoffs reach $+1$ and $-1$. At or above that point, acquisition and re-admission close even for a saturated $+1$, and sampled retirements qualify even at $-1$. A qualifying refinement can still take priority over retirement of its reference. The ratio is unclamped, and the offsets affect only the decisions. The admission offset requires `--budget-admission-offset`.

A retired module takes a low-readiness prospective slot when available and starts fresh readiness and bit histories. It can adapt there before returning to the active program. Random restarts and reflected replacement also renew prospective slots. The reflected replacement probability is $\operatorname{clip}((-s_{\mathrm{on}}-0.5)/9.5,0,1)$ for additive and $\operatorname{clip}((-r_{\mathrm{on}}-0.5a)/(9.5a),0,1)$ for tanh. The retirement tracker records re-admission, discard, or still pending. Its counts are episodes, and a module can retire and return repeatedly.

The current encoding charges $3n+1+2C$ bits per module, including the receiving table. On MNIST this is **2,373 logical bits per active module**, even for a fixed receiver. An encoding with one shared fixed cutoff would need 1,588 programmable mixer and head bits per module, plus that shared rule and metadata. Budget decisions and the results below use the current logical encoding. Prospective modules and optimizer state are outside the committed program size.

### Checks of the native tanh budget

The endpoint rule passed tests below, at, and above full budget, including saturated readiness and a refinement that qualified alongside retirement. All seven additive synthetic controls reproduced their previous trajectories and checkpoints exactly apart from timing.

A fixed-receiver MNIST checkpoint from the earlier tanh learner resumed for one epoch with the new retirement-only rule and a 500,000-bit budget. It went from 141 to 60 active units, with 683 admissions and 764 retirements during that epoch. Validation accuracy fell from 83.48% to 80.24%. This checks the migration and illustrates the turnover after a mid-run policy change. Source checkpoint (historical path `experiments/results/step12d/unified/fixed-threshold-offset-500000-tanh-epoch-005.json.gz`)

In cold reference–candidate synthetic runs with a 3,000-bit antisymmetric budget, seed 42, and 100 updates, native tanh finished at 64/64 on majority, parity, and nonmonotonic count. Shifted sinusoid briefly improved and then returned to an empty program after 1,943 retirements. Triangle's endpoint probability RMSE was 0.361. Under this setting, the stronger pressure could produce repeated retirement and re-admission even with a small final executable.

## Reference–candidate readiness

In the current learner, a prospective slot can develop a replacement $C$ for a published module $R$. For each example the structural evidence is $L(S_A)-L(S_A-R+C)$, where $S_A$ is the frozen published score and an empty module contributes zero. Acquisition and recycled re-admission use $0\to C$, retirement uses $R\to 0$, and refinement uses $R\to C$. The learner calculates the difference before RMS normalization. An identical fork gives exactly zero structural evidence. Candidate bit credit uses the working scores $S_A-R+C$. By default the mixer, receiving LUT, and outgoing LUTs learn. With `--fixed-threshold`, only the mixer and outgoing LUTs learn. The published copy stays fixed during development.

On commitment, the slot keeps its module and bit history, resets structural readiness, and points to the newly published version. Refinement retains the published module's stable ID and leaves width unchanged. The budget offset applies to acquisition and retirement, with zero offset on equal-size refinements. If a refinement and its reference's retirement qualify on the same batch, refinement takes priority. If a reference retires, its developing candidate keeps its computational parameters and bit history, clears its structural readiness, and becomes eligible for acquisition.

When a restart or reflected replacement needs a new candidate, it attempts a fresh initialization or a fork with equal probability. A fork is an exact copy of a uniformly chosen published module with no developing candidate. If no reference is eligible, the slot starts fresh. Both initializations reset learning histories. Retirees can still recycle directly into available prospective slots. Slots that just committed or lost their reference are protected for that update, so excess retirees are discarded when the remaining pool has no space.

### Five-epoch MNIST comparison

A matched MNIST comparison used seed 42, from empty, with programmable receivers, additive readiness, batch size 512, and a 500,000-bit antisymmetric budget. Both runs resumed from their epoch-one checkpoints and finished at 540 updates. Their cached scores matched their executable scores.

| Epoch | Learner | Train / validation accuracy | Train / validation cross-entropy | Active units | Logical bits | Cumulative acquisitions / refinements / retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Original turnover | 77.69% / 77.12% | 1.37159 / 1.37979 | 74 | 175,602 | 101 / 0 / 27 |
| 1 | Reference–candidate | 81.38% / 81.76% | 1.35236 / 1.35466 | 52 | 123,396 | 65 / 97 / 13 |
| 5 | Original turnover | 81.58% / 81.80% | 1.12199 / 1.13157 | 111 | 263,403 | 161 / 0 / 50 |
| 5 | Reference–candidate | 85.53% / 84.76% | 1.16954 / 1.17698 | 58 | 137,634 | 71 / 215 / 13 |

At epoch five, reference–candidate gained 2.96 percentage points in validation accuracy with 48% fewer active modules. The original had lower validation cross-entropy by 0.04540 and a larger mean true-class vote margin (4.99 versus 3.25). The compact learner predicted more labels correctly, while the original assigned higher geometric-mean probability to the true label. These comparisons are from one seed.

Over epochs two through five, reference–candidate published 118 refinements and acquired six modules. All 13 retirements occurred in epoch one, with four later re-admissions and nine discards. Original turnover recorded 50 retirements by epoch five, with 29 re-admissions, 19 discards, and two pending. At the reference–candidate endpoint, 57 of 64 prospective slots were linked to published modules.

### Five-epoch fixed-threshold reference–candidate comparison

The fixed-threshold run started empty with the same additive readiness, 500,000-bit antisymmetric budget, batch size 512, and seed 42 as its programmable counterpart. Every receiver used the cutoff at count 392. The mixer and head still learned. The current budget accounting charges 2,373 logical bits per module for both receiver types.

| Learner | Receiver | Train / validation accuracy | Train / validation cross-entropy | Active units / logical bits | Acquisitions / refinements / retirements |
| --- | --- | ---: | ---: | ---: | ---: |
| Original turnover | Programmable | 81.58% / 81.80% | 1.12199 / 1.13157 | 111 / 263,403 | 161 / 0 / 50 |
| Original turnover | Fixed | 83.39% / 83.22% | 0.99045 / 0.99606 | 133 / 315,609 | 189 / 0 / 56 |
| Reference–candidate | Programmable | 85.53% / 84.76% | 1.16954 / 1.17698 | 58 / 137,634 | 71 / 215 / 13 |
| Reference–candidate | Fixed | 86.82% / 86.42% | 1.05220 / 1.06267 | 76 / 180,348 | 96 / 240 / 20 |

Fixed-threshold reference–candidate passed the programmable run in epoch two. At epoch five it led by 1.66 percentage points in validation accuracy and lowered validation cross-entropy by 0.11431 while using 18 more modules. Against saved fixed-threshold turnover, it gained 3.20 percentage points of validation accuracy with 57 fewer modules and higher cross-entropy. The executable audit verified the fixed activation table in every active and prospective module and reproduced the saved scores. Saved fixed-turnover checkpoint (historical path `experiments/results/step12d/unified/batch512-500k-fixed-epoch-005.json.gz`)

### Twenty-epoch fixed-threshold follow-up

The fixed-threshold run resumed from its epoch-five checkpoint and reached 2,160 updates under the same settings as the saved 20-epoch programmable run, with receiver type as the sole configuration difference.

| Receiver | Train / validation accuracy | Train / validation cross-entropy | Active units / logical bits | Acquisitions / refinements / retirements |
| --- | ---: | ---: | ---: | ---: |
| Programmable | 87.70% / 87.24% | 1.00621 / 1.01729 | 84 / 199,332 | 97 / 367 / 13 |
| Fixed | 88.41% / 87.82% | 0.91085 / 0.92612 | 99 / 234,927 | 119 / 393 / 20 |

The fixed receiver led by 0.58 percentage points at epoch 20 and peaked at 88.06% in epoch 15. It first passed the programmable run's epoch-20 accuracy in epoch eight, reaching 87.32% with 81 modules. From epochs six through 20, the fixed run published 153 refinements and the programmable run published 152, with zero retirements in either run. Both endpoints reproduced the archived scores, and all fixed active and prospective receivers still switched at count 392.

### Five-epoch native tanh budget comparison

Six cold-start MNIST runs used seed 42, batch size 512, programmable receivers, and the native tanh endpoint rule with antisymmetric budget offsets. The evidence scale was 0.1, with bit and module thresholds of 0.05 and 0.1. Both learners ran for 540 updates at each budget. The executable score and retirement ledger audits passed for all six runs.

| Budget (bits) | Learner | Train / validation accuracy | Train / validation cross-entropy | Active units / logical bits | Acquisitions / refinements / retirements | Re-admitted / discarded / pending |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 50,000 | Original turnover | 55.48% / 55.50% | 1.75980 / 1.76811 | 14 / 33,222 | 3,573 / 0 / 3,559 | 3,326 / 209 / 24 |
| 50,000 | Reference–candidate | 9.87% / 9.88% | 2.30259 / 2.30259 | 0 / 0 | 10,754 / 0 / 10,754 | 325 / 10,429 / 0 |
| 500,000 | Original turnover | 69.34% / 68.76% | 1.54763 / 1.54679 | 25 / 59,325 | 1,103 / 0 / 1,078 | 886 / 164 / 28 |
| 500,000 | Reference–candidate | 68.16% / 67.78% | 1.56268 / 1.56906 | 22 / 52,206 | 2,472 / 36 / 2,450 | 955 / 1,473 / 22 |
| 1,000,000 | Original turnover | 78.27% / 77.94% | 1.36090 / 1.36303 | 52 / 123,396 | 593 / 0 / 541 | 424 / 104 / 13 |
| 1,000,000 | Reference–candidate | 78.22% / 77.62% | 1.28191 / 1.28942 | 49 / 116,277 | 1,814 / 108 / 1,765 | 834 / 898 / 33 |

At 50,000 bits, reference–candidate ended every epoch empty despite thousands of admissions. In each of epochs two through five, 72 of 108 batches had 59–64 admissions or retirements and the other 36 had no structural moves. It published zero refinements. Original turnover re-admitted 93.5% of retirees and ended each epoch with 9–17 active units.

At 500,000 bits, reference–candidate led in epoch one (67.18% versus 62.22% validation accuracy) and published all 36 of its refinements in that epoch. Original turnover peaked at 73.22% in epoch four and led by 0.98 percentage points at epoch five. Reference–candidate ended three units smaller and retired 2.27 times as many modules over the five epochs. Both endpoints used under 12% of the nominal 500,000-bit budget.

At 1,000,000 bits, original turnover finished 0.32 percentage points ahead in validation accuracy. Reference–candidate finished with lower validation cross-entropy by 0.07361 and three fewer modules. At epoch three their sizes were especially close, with 51 original and 52 reference–candidate modules. Validation accuracy was 76.62% and 77.56%, and validation cross-entropy was 1.37541 and 1.27531, respectively. Reference–candidate published all 108 of its refinements in the first two epochs and retired 3.26 times as many modules overall.

At any given width, the 1,000,000-bit setting halves the budget shifts relative to 500,000 bits. The realized endpoint occupancies were 12.34% for original turnover and 11.63% for reference–candidate. They imply acquisition cutoffs of 0.211 and 0.205 and retirement cutoffs of −0.036 and −0.028, respectively, if applied to the next batch. Equal-size refinements use a cutoff of 0.1 throughout. These runs compare the two learning policies at similar published sizes for one seed.

The run directories are under `artifacts/step12d-native-tanh-mnist-5e-grid`. Each epoch-five checkpoint includes the full five-epoch trajectory.

### Twenty-epoch 500k MNIST comparison

All four runs continued from their five-epoch checkpoints with seed 42, batch size 512, programmable receivers, and the 500,000-bit antisymmetric budget. The previously saved 20-epoch additive turnover run used fixed receivers. The direct additive comparison uses the saved programmable turnover checkpoint extended from epoch five to epoch 20. All runs started empty and reached 2,160 updates.

| Accumulator | Learner | Train / validation accuracy | Train / validation cross-entropy | Active units / logical bits | Acquisitions / refinements / retirements | Re-admitted / discarded / pending |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Additive | Original turnover | 82.07% / 82.44% | 0.94856 / 0.95568 | 173 / 410,529 | 242 / 0 / 69 | 42 / 27 / 0 |
| Additive | Reference–candidate | 87.70% / 87.24% | 1.00621 / 1.01729 | 84 / 199,332 | 97 / 367 / 13 | 4 / 9 / 0 |
| Native tanh | Original turnover | 72.48% / 72.26% | 1.48822 / 1.48836 | 30 / 71,190 | 4,413 / 0 / 4,383 | 3,766 / 604 / 13 |
| Native tanh | Reference–candidate | 67.02% / 66.30% | 1.56015 / 1.56631 | 24 / 56,952 | 10,178 / 37 / 10,154 | 3,888 / 6,234 / 32 |

Additive reference–candidate finished 4.80 percentage points ahead in validation accuracy with 51.4% fewer bits. Original turnover assigned higher geometric-mean probability to the true label, reflected in its lower cross-entropy. From epochs six through 20, reference–candidate added 26 modules and published 152 refinements, with zero retirements. Validation accuracy peaked at 87.34% in epoch 14.

Native-tanh turnover peaked at 76.14% validation accuracy in epoch 18 and finished 5.96 percentage points ahead of native-tanh reference–candidate. The latter stayed at 66.30% validation accuracy from epochs nine through 20 and published just one refinement after epoch five. The same 24 published module IDs had identical LUT contents at epochs 15 and 20, despite 2,517 intervening retirements. The additive and native-tanh results compare the full learning policies, including their different budget gates.

All four final checkpoints passed full train and validation score checks, a packed execution probe, and a turnover ledger audit.

### Synthetic verification

The seven-task synthetic check used the same seed, 100 updates, and a 3,000-bit antisymmetric budget. Every task exercised refinement and reproduced the final scores through packed execution. All five Boolean tasks reached 64/64 at least once, and the overlapping teacher was at 63/64 at update 100. Triangle and shifted sinusoid ended with probability RMSE of 0.0381 and 0.0345.

To reproduce the reference–candidate MNIST run and the synthetic check, run the commands below.

```sh
python -m experiments.step12d_learning --epochs 5 \
  --retirement-budget-bits 500000 --budget-admission-offset --destination artifacts/step12d-reference-mnist-smoke
python -m experiments.step12d_synthetic --updates 100 \
  --retirement-budget-bits 3000 --budget-admission-offset --destination artifacts/step12d-reference-candidate-smoke
```

## MNIST results

All comparisons below use a cold start on the same 55,000 training and 5,000 validation examples with seed 42. Batch size 512 gives 108 updates per epoch. The 100-epoch comparison uses a 1,000,000-bit antisymmetric budget, fixed receivers, and reflected replacement. The archived tanh runs used the earlier linear budget shift of $ab$ in native units.

| Epoch | Accumulator | Train / validation accuracy | Train / validation cross-entropy | Active units | Logical bits |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20 | Additive | 84.88% / 84.78% | 0.84010 / 0.85032 | 219 | 519,687 |
| 20 | Tanh | 84.79% / 84.30% | 0.84181 / 0.85277 | 225 | 533,925 |
| 60 | Additive | 85.83% / 85.54% | 0.73460 / 0.74657 | 322 | 764,106 |
| 60 | Tanh | 85.83% / 85.32% | 0.73737 / 0.74678 | 318 | 754,614 |
| 100 | Additive | 86.57% / 86.22% | 0.67974 / 0.69483 | 385 | 913,605 |
| 100 | Tanh | 86.73% / 86.52% | 0.68367 / 0.69205 | 379 | 899,367 |

Additive peaked at **86.30%** validation accuracy at epoch 98. Tanh peaked at **86.52%** at epoch 100. Additive admitted 483 modules and retired 98, of which 52 returned. Tanh admitted 463 and retired 84, of which 40 returned. Both finished under budget. Saved executables reproduced their full training and validation metrics, and their scores matched an independent packed execution probe. Additive checkpoint (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-1m-additive-epoch-100.json.gz`) · Tanh checkpoint (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-1m-tanh-epoch-100.json.gz`)

### What the controls show

- **Budget and size trade off with fit.** At 500,000 bits, after 20 epochs with antisymmetric offsets, additive reached 85.20% validation accuracy at 500,703 bits, while tanh reached 84.54% at 469,854 bits. The matched additive run at 1M reached 84.78% at the same epoch. Its later gains came with more training and a larger program. 500k additive (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-500k-additive-epoch-020.json.gz`) · 500k tanh (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-500k-tanh-epoch-020.json.gz`)
- **A tight retirement-only budget can create churn.** At 50k, about 90% of admissions were re-admissions and both learners recorded over 2,300 retirements in five epochs. Applying the offset to admission too brought retirements down to 1,019 for additive and 1,051 for tanh. Validation accuracy fell from 70.56% to 67.60% for additive and from 66.74% to 64.80% for tanh, while cross-entropy improved slightly in both comparisons. Retirement-only controls (historical path `experiments/results/step12d/unified/README.md`) · Antisymmetric additive (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-50000-additive-epoch-005.json.gz`) · Antisymmetric tanh (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-50000-tanh-epoch-005.json.gz`)
- **Batch size changed the receiver comparison.** At 500k and five epochs, moving from batches of 64 to 512 raised validation accuracy from 78.46% to 83.22% for fixed receivers and from 68.02% to 81.80% for programmable receivers. At 512, fixed used 133 units versus 111 and had lower validation cross-entropy, 0.99606 versus 1.13157. The smaller batches gave more updates at the same training exposure, so this compares complete batch schedules. Fixed receiver at 512 (historical path `experiments/results/step12d/unified/batch512-500k-fixed-epoch-005.json.gz`) · Programmable receiver at 512 (historical path `experiments/results/step12d/unified/batch512-500k-programmable-epoch-005.json.gz`)
- **A trained receiver can be easy to approximate even when the constrained learner is hard to train.** After five epochs, 68 of 115 programmable MNIST receivers were exact rising thresholds across reachable counts. Fitting rising thresholds by training-set count frequencies with the mixers and heads frozen gave 81.66% validation accuracy, versus 81.64% for the original model. A historical midpoint-plus-bias learner trained from empty reached 66.00%. The frozen fit measures how much of the learned activation behavior a threshold can preserve. Programmable source checkpoint (historical path `experiments/results/step12d/unified/turnover/epoch-005.json.gz`) · Historical adaptive midpoint checkpoint (historical path `experiments/results/step12d/unified/adaptive-threshold-epoch-005.json.gz`)
- **A higher bit threshold saved size at a cost.** With fixed receivers, batch size 512 and a 500k budget, raising $K_{\mathrm{bit}}$ from 0.5 to 1.0 cut five-epoch width from 133 to 74. Mixer flips fell from 127,894 to 62,777 and admissions from 189 to 110. Validation accuracy dropped from 83.22% to 77.44%. Bit threshold 1.0 checkpoint (historical path `experiments/results/step12d/unified/batch512-500k-fixed-bit-k1-epoch-005.json.gz`)

### Stochastic tanh decisions on MNIST

The historical five-epoch stochastic run started empty with the same fixed receivers, scale 0.1, batch size 512, seed 42, and 1M-bit antisymmetric budget as the 100-epoch deterministic tanh reference. Let $r$ denote native tanh readiness and $b$ the committed size-to-budget ratio. Admission uses probability `clip(r_on - 0.1b, 0, 1)`, retirement uses `clip(r_off + 0.1b, 0, 1)`, and bit flips use the positive part of native bit readiness. These draws replace the deterministic gates. Reflected replacement retains its existing probability and its own random stream.

| Tanh decisions | Train / validation accuracy | Train / validation CE | Active units | Logical LUT bits | Bit flips | Admissions / retirements | Re-admitted / discarded / pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 83.90% / 83.64% | 0.98211 / 0.99040 | 147 | 348,831 | 159,028 | 200 / 53 | 20 / 32 / 1 |
| Stochastic | 72.04% / 71.80% | 1.68219 / 1.68526 | 31 | 73,563 | 267,559 | 59 / 28 | 11 / 15 / 2 |

Stochastic decisions reduced validation accuracy by 11.84 percentage points and final program size by 79%. Bit flips increased by 68%, while admissions fell from 200 to 59. Fewer candidates entered the active program despite the higher rate of prospective bit edits. This single-seed comparison changes all three gates together, so it cannot attribute the result to any one gate. Stochastic checkpoint (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-1m-tanh-stochastic-epoch-005.json.gz`) · Deterministic reference (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-1m-tanh-epoch-100.json.gz`)

The joint stochastic experiment used probabilistic bit flips and module decisions. Its checkpoint remains available for historical analysis.

## Synthetic results

The same learner ran on seven complete 64-example domains for 300 updates across seeds 42–44. At a 3,000-bit antisymmetric budget, programmable receivers produced **12 of 15 exact Boolean fits with either accumulator**, versus **6 of 15 for fixed additive** and **5 of 15 for fixed tanh**. The programmable receivers solved interval and nonmonotonic count on every seed, and both reached 63/64 on every overlapping-teacher seed. Programmable additive matched tanh's exact-fit count with mean widths of 59.6 versus 63.9 and fewer retirements. The regression RMSE ranges largely overlapped, with a modest programmable advantage on the shifted sinusoid. These results measure fit to the observed domains. [Synthetic report and per-seed checkpoints](step12-d-synthetic-recycling.md#fixed-and-programmable-receivers-with-a-3000-bit-antisymmetric-budget)

The earlier programmable runs also show why final width alone can overstate the size needed to solve a task. Across 11 matched Boolean runs that reached 64/64 under both learners, additive used **149 units at first exact fit versus 187 for historical H=2**, then finished at 741 versus 331 units in total. Additive continued to reduce count cross-entropy after first exact fit, and vote margins usually grew. [First-fit widths and post-fit growth](step12-d-synthetic-recycling.md#width-at-first-exact-boolean-fit)

## How the current learner took shape

- **Readiness and recycling.** After the original acquisition stall, we tried zero floors, running moments, and several stochastic admission and retirement rules. The floor trials helped restart learning. Later signed runs supported learning while retaining negative evidence, and recycling gave retired modules another chance to develop. These became the basis for the current signed readiness and retirement tracker. Early readiness and recycling checkpoints (historical path `experiments/results/step12d/README.md`)
- **Candidate renewal.** We tried fixed-rate fresh draws, copies of active modules, and emitter swaps that could displace the original module when a copy was admitted. Swaps reduced width in some runs, with mixed effects on accuracy and loss. Reflected replacement refreshed poorly rated candidates using their own readiness and removed the need to track emitter identities and swap partners. Replacement and swap archives (historical path `experiments/results/step12d/presence-rules/README.md`)
- **Evidence accumulation.** Deterministic H=2 bit inertia was a strong reference. Early scalar rules improved once bit evidence was normalized by actual address visits. Visit-normalized recursive tanh reached 83.44% validation accuracy after 20 epochs from empty, versus 80.46% for the matched bit EMA. Applying the H=2 statistic directly to module presence also drove reflected replacement on nearly every slot because its score was on a different scale. These trials led to the shared additive accumulator and its bounded tanh option. Accumulator checkpoints (historical path `experiments/results/step12d/presence-rules/random-replacement/README.md`)
- **Receiver and readiness constraints.** The moving midpoint-plus-bias receiver reached 66.00% validation accuracy after five epochs, while a fixed cutoff at count 392 reached 83.08% in the matched test. We kept fixed and programmable receivers. Hard-clipping additive state at the decision threshold also stalled under the tested 50k antisymmetric budget. Once stored admission readiness hit the clip, one batch had to supply the entire budget offset. The clipped run made no further admissions after epoch one. Adaptive receiver (historical path `experiments/results/step12d/unified/adaptive-threshold-epoch-005.json.gz`) · Hard-clipping checkpoint (historical path `experiments/results/step12d/unified/fixed-threshold-antisymmetric-50000-clip-epoch-005.json.gz`)

## Reproduction

Run from the repository root with the MNIST data in `data/mnist`. Both commands train the current reference–candidate learner. The runner resumes reference–candidate checkpoints from the selected directory and verifies the full score cache at saved landmarks. Original turnover checkpoints can be inspected or executed from the archive. Their optimizer state belongs to the historical learner.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.step12d_learning --fixed-threshold \
  --bit-decay-factor 1 --module-decay-factor .99 \
  --retirement-budget-bits 500000 --budget-admission-offset \
  --epochs 20 --destination artifacts/step12d-reference-fixed-500k-5e
python -m experiments.step12d_learning \
  --tanh-scale .1 --retirement-budget-bits 500000 --budget-admission-offset \
  --epochs 20 --destination artifacts/step12d-native-tanh-mnist-5e-grid/500000-reference-candidate
~~~

## Checkpoint archive

Current learner checkpoints (historical path `experiments/results/step12d/unified/README.md`) contain full per-epoch and per-update histories. Historical checkpoints (historical path `experiments/results/step12d/README.md`) preserve the earlier comparisons and diagnostics. They include retired learning variants whose executables remain inspectable and whose training configurations may require the historical learner.
