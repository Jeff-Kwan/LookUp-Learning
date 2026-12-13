# Step 12.4 — Boolean learning geometry, shallow scaling, and compositional learning

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

Step 12.3 established a fast point-basis learner and separated weak fitting, instability, and poor validation transfer by comparing full training with validation. Step 12.4 asks whether more shallow features, different elementary receiving-table edits, or a state-preserving composition make useful Boolean programs easier to discover. The prior code, results, and checkpoints are retained at `step123-research`.

Every primary arm uses count CE with one pseudocount per class, exact finite-intervention wishes, scaled FP32 first and second example moments, and a shared support threshold. The count LUT and unary contributions still execute as ordinary bit tables. All changes are proposed from a frozen executable and installed simultaneously. Validation uses the stratified 5,000-example MNIST fold, with 55,000 binarized training images, threshold 128, split seed 42, and order seeds 4201 onward. The official test partition was held out. Training accuracy scores the **whole training partition on the same epoch-end executable** as validation. The smaller within-epoch training probes are recorded separately.

## A. Lower support and a larger minibatch compose at width 128

| Width 128, seed 42 | Epoch 1 validation | Epoch 5 training | Epoch 5 validation | Validation count / raw CE | Commits | Updates | Training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support 2, batch 128, archived | 83.36% | 88.57% | 87.12% | 1.03522 / 0.47815 | 48,565 | 2,150 | 28.52 |
| Support 4, batch 512, archived | 79.92% | 85.75% | 84.90% | 1.14119 / 0.55336 | 15,902 | 540 | 15.55 |
| Support 2, batch 512 | 84.04% | 88.64% | 87.50% | 1.00673 / 0.48648 | 57,548 | 540 | 13.03 |

The combined arm had higher validation accuracy and lower count CE than both controls at epoch five. Its 1,025 consecutive entry reversals exceeded 186 and one in the separate controls. Of the 25 sampled full updates, one harmed its fitting batch and five harmed the disjoint probe. No sampled positive isolated sum reversed to a negative gain when those same edits were applied jointly. The largest sampled early update installed 4,772 entries. Its faster onset and continuing validation gains justified carrying support two and batch 512 unchanged into width, receiving-basis, and architecture comparisons. CPU comparisons with archival controls include the original run environments and worker scheduling. Combined reference (archive path `experiments/results/step124-reference.json.gz`) · Archived support control (archive path `experiments/results/step123-support.json.gz`) · Archived batch control (archive path `experiments/results/step123-batch.json.gz`)

## B. Width increases useful shallow capacity

| Shallow width | Editable bits | Epoch 1 validation | Epoch 5 training | Epoch 5 validation | Validation count / raw CE | Training CPU s | Moment arrays, MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 303,744 | 84.04% | 88.64% | 87.50% | 1.00673 / 0.48648 | 13.03 | 3.04 |
| 256 | 607,488 | 84.96% | 89.65% | 89.06% | 0.82470 / 0.52805 | 28.02 | 6.07 |
| 512 | 1,214,976 | 87.06% | 91.03% | 90.06% | 0.65465 / 0.65221 | 49.43 | 12.15 |

Wider point-basis models improved both training and validation at fixed support and data order. Between 128 and 512, the number of features read by at least one input-dependent class LUT increased from 115 to 420. Newly active mixer dependencies grew from 14,320 to 54,370 and distinct probe codes from 1,987 to 2,048 of 2,048. The linear participation dimension of feature covariance grew from 14.57 to 23.15, well below a fourfold increase. Average feature entropy declined from 0.521 to 0.350 bits. Additional width was useful while many features remained correlated or sparingly active.

The learned receiving programs remain close to thresholds on occupied counts. Replacing a whole receiving bank by the independently fitted nearest upward or downward thresholds changed validation accuracy by +0.02, +0.02, and −0.04 percentage points at widths 128, 256, and 512. Count CE increased by about 0.00476 for the widest replacement. The 512 model changed 5,856 visited receiving bits and 537 unvisited neighbors of visited addresses. The point-basis probes found that its median absolute grouped mixer wish on observed entries was about 0.0392 versus 0.0748 at width 128. Higher width can train with smaller absolute mixer sums because support depends on both moments.

The mean validation class-count mass increased from 20.53 to 24.81 as width increased. Count-mapping calibration error fell from 0.471 to 0.310, while raw-softmax CE worsened despite better classification. With wider heads, an extra useful vote changes the relative effect of the fixed pseudocount. The objective therefore differs across widths even though the formula and threshold are shared. The strongest healthy shallow setting in this panel is width 512, selected for the separate tests of statistical history and commitment. Width trajectories (archive path `experiments/results/step124-scaling.json.gz`) · Utilization, numerical evidence, and threshold replacements (archive path `experiments/results/step124-shallow-assays.json.gz`)

Minibatch wall times were 13.14, 30.08, and 51.60 seconds at widths 128, 256, and 512. Worker peak RSS was about 145, 203, and 340 MiB, including packed dataset views, program state, checkpoints, and diagnostics. The 10-byte moment arrays per editable bit scale directly with width. The worker wall times, which also include evaluation and saves, were 19.69, 42.73, and 73.57 seconds. Run-level timings (archive path `experiments/results/step124-scaling.json.gz`)

## C. The Boolean bases share expressivity and change the elementary edits

Each receiving table has one coefficient per count address in every tested basis. The point basis is the identity matrix. Threshold encoding uses successive XOR differences. The hierarchical tree partitions the valid domain into balanced contiguous regions, includes the whole-domain bit, and assigns a predicate to the right child of each split. Comparing the first address of that child to the first address of the parent recovers the coefficient at the split. The algebraic evaluation matrix is triangular with ones on its diagonal, since a submask of a valid count is a smaller or equal valid count. Its subset transform works on the truncated 785-address domain. All four therefore compile to exactly the same space of ordinary receiving LUTs. The inference files store the decoded executable. The checkpoint configuration identifies the coefficient basis, whose inverse recovers the coefficient bits, and the optimizer retains independent coefficient moments.

For each frozen trace the learner first gathers address-wise signed opposition and squared evidence. Suffix scans, tree-region sums, and the subset-sum transform combine these values without forming example-by-predicate arrays. The scaled reducer preserves a coefficient's smaller groups where their independent evidence requires it. Source sensitivities, mixer wishes, and class counts remain functions of the decoded LUT. The initial full-width check matched outputs, counts, class scores, sensitivities, downstream wishes, and mixer evidence on 512 training examples across the four encodings. Only receiving intervention opportunities differed. Matched initialization and theorem fixtures (archive path `experiments/results/step124-basis-assays.json.gz`)

Resetting only committed coordinates preserves the stipulated coefficient histories. Overlapping edits can nonetheless change the future opposing evidence for an uncommitted coefficient. The statistical comparison therefore tests learning under that context dependence, even though the underlying Boolean coordinate change is invertible.

| Width 128 basis | Initially active coefficients | Receiving eligible at first update | Epoch 5 training | Epoch 5 validation | Validation count CE | Receiving coefficients committed | Decoded address flips summed across updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Point | 50,304 | 157 | 88.64% | 87.50% | 1.00673 | 3,120 | 3,120 |
| Threshold | 128 | 4,572 | 83.89% | 83.34% | 1.21251 | 14,995 | 84,046 |
| Hierarchical | 128 | 370 | 85.79% | 85.14% | 1.10086 | 3,048 | 21,232 |
| Algebraic | 2,048 | 2,402 | 79.91% | 78.78% | 1.19389 | 16,392 | 75,488 |

The algebraic arm's first 2,402 accepted receiving coefficients touched 16,099 receiver-example sites and toggled none of them after XOR. The edits still changed 9,200 currently unvisited LUT entries. Across 25 sampled fitting updates, the algebraic sum of isolated receiving gains was +583.01 in the frozen local behavioral objective, and the joint gain was +0.165. On the separate probe +19.49 became −0.231. Threshold had positive but heavily reduced fitting gain, +3,720.33 isolated versus +9.38 jointly. Hierarchical pooling had less redundancy, +88.26 versus +20.40, and was the strongest alternative. These gains apply to the receiving-only local objective with all other parameters held fixed. The archives also contain full-classifier loss replays, whose scales and interventions differ. The measured overlap in algebraic receiving edits motivated the targeted stochastic test. Coefficient and decoded movement traces (archive path `experiments/results/step124-bases.json.gz`)

Grouping algebraic predicates by the exact mask they present on occupied counts within each receiver explains the first-update cancellation. The 2,402 eligible coefficients form 539 observed mask classes, all with even multiplicity. The same comparison groups 4,572 threshold coefficients into 441 classes, with 15 even classes, and 370 hierarchical coefficients into 325 classes, with 13 even classes. Point edits give 157 observed singleton classes. The algebraic basis is invertible on the full address domain, while many of its elementary edits look identical on the occupied counts. Occupied mask signatures (archive path `experiments/results/step124-basis-assays.json.gz`)

Sparse encoding of the initial midpoint table did not guarantee an advantage. At epoch five the threshold, hierarchical, and algebraic encodings used 10,025, 1,798, and 8,068 active coefficients. The nearest monotone replacement disagreed on 7.78%, 3.34%, and 5.17% of fitting receiver-example sites, versus 1.87% for point. On validation, replacing these tables increased accuracy by 0.38, 0.50, and 0.00 points. Greater decoded complexity did not produce a measured accuracy advantage in these programs. Under matched initialization and fixed learning settings, the differences were present in training fit as well as validation.

The controlled overlap fixtures produce both useful and harmful interactions under identical support rules. In the destructive fixture, two individually supported masks sum to a local gain of +32 and jointly give −32. In a fixed-executable control with common history, reconstructing coefficient moments from address history agrees within FP32 reduction error, with maximum absolute differences of approximately \(1.60\times10^{-7}\) in the first moment and \(2.21\times10^{-8}\) in the second. A single independent coefficient reset or a later change in the table can violate that correspondence. Shared address history remains a read-only diagnostic. Exact interaction fixtures and learned-table assays (archive path `experiments/results/step124-basis-assays.json.gz`)

## D. Persistent state preserves intermediate features, but early credit can dominate

Each bank appends new features to the accumulated hidden state. The classifier reads all accumulated features. This differs from Step 12.3's accumulating computation whose classifier read only the last bank. Every bank can see the earlier hidden features, with no image bypass to the head. All appended mixers and receiving tables are independently initialized. An earlier bank receives its exact finite direct head wish plus raw additive indirect wishes from every later consumer. Exact independently forced source interventions recompute the whole downstream executable and test agreement with that approximation.

The four width-32 banks started with 96,384 editable bits, compared with 303,744 for shallow width 128 with the same head width. Training and validation peaked at 26.24% and 26.14% at epoch two, then fell to 21.53% and 20.70% at epoch five. On the 512-image endpoint probe, all appended states had the same 451 distinct codes as the first bank. For a fixed first-bank executable, deterministic append cannot split examples whose earlier state is identical. The retained coordinates preserve codes while leaving the first bank free to change during training.

The final first-bank indirect wish was about 14 times its direct wish in mean absolute magnitude, 0.46927 versus 0.03355. First-bank sign agreement with exact whole-model forcing fell from 63.9% initially to about 58.0%. First-bank mixer commitments went from 2,709 in epoch two to 17,129 in epoch five. Restoring bank two alone cost 2.66 validation points. Removing only its direct votes changed accuracy by 0.02 point, while simultaneously removing its direct votes and restoring its computation cost 1.28 additional points. The indirect path contributed within the co-adapted model. A persistent readout alone did not prevent destructive adaptation. Persistent trajectory (archive path `experiments/results/step124-persistent.json.gz`) · Direct-vote ablations, restorations, and exact forcing (archive path `experiments/results/step124-persistent-assays.json.gz`)

The narrow case left open whether the 32-bit initial state was the main bottleneck. Four width-128 banks with a 512-bit readout had 606,720 adjustable entries versus 1,214,976 for the matched-readout shallow model. The wider persistent arm improved gradually but ended at 26.94% training and 26.34% validation, compared with 91.03% and 90.06% for shallow. It took 44.80 training CPU seconds versus 49.43. The fixed probe had 512 distinct first-bank codes throughout, while the final state's between-class minus within-class Hamming-distance fraction fell from 0.00734 to 0.00282. Its final first-bank additive sign agreement was 55.5%. Mean absolute indirect credit was 12.42365 versus 0.00971 direct. These are compatible units, so the disparity reflects the magnitude of the local additive path sum. Restoring the first bank moved about 46–48% of downstream physical features on the separate probe. At that weak endpoint, replacing the first receiving bank by nearest thresholds improved validation accuracy by 3.80 points. The appended computations affected predictions substantially, while neither greater initial width nor retained cardinality produced a well-fitted classifier. Wide persistent trajectory (archive path `experiments/results/step124-persistent-wide.json.gz`) · Wide and narrow path ablations (archive path `experiments/results/step124-persistent-assays.json.gz`)

## E. Reversible coupling retains state by construction

Each coupling block leaves one half unchanged and XORs the other half with an ordinary Lookup–Count–Lookup correction that reads only the unchanged half. Applying that correction a second time recovers the original state exactly. The updated half alternates at each block. The construction uses a width-128 first bank and three trainable width-64 corrections. Fixed shortcut bits are part of the packed executable, and the head reads the final logical 128-bit state. The sequential, ordinary XOR, and coupling conditions start from the matched first bank, head, and identity logical behavior. The coupling corrections initially output zero, while local table and mixer interventions still have supported opportunities. All three deep controls use raw additive backward credit with the point basis. This retains the common evidence units needed for the fixed and trainable paths.

Independent fixtures check packed output, exact inversion, local forced-source sensitivities, simultaneous mutations, and saved optimizer continuation. The cardinality guarantee is for one fixed executable. Across training, the first-bank code can still change. Hamming distances and class discrimination can also change under an invertible map. The probes report these properties separately.

| Point-basis width-128 readout | Editable bits | Epoch 1 validation | Epoch 4 training / validation | Epoch 5 training / validation | Epoch 5 count CE | Training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow 128 | 303,744 | 84.04% | 88.31% / 87.26% | 88.64% / 87.50% | 1.00673 | 13.03 |
| Sequential identity | 451,584 | 18.00% | 12.63% / 12.26% | 12.28% / 12.50% | 2.29085 | 33.13 |
| Ordinary XOR residual | 451,584 | 36.22% | 44.25% / 43.44% | 51.64% / 51.10% | 1.68987 | 34.52 |
| Alternating reversible coupling | 340,800 | 72.20% | 80.91% / 80.86% | 67.15% / 66.82% | 1.41105 | 25.95 |

Initially all logical states had the same 512 distinct codes, mean bit entropy 0.45531, Hamming class gap 0.02425, and 100% sampled exact-source sign agreement on jointly nonzero wishes. The actual first 512 training examples produced byte-identical head LUTs, features, and class scores across the shallow and deep identity initializations. On the frozen initial probe, coupling's three correction branches had 490, 497, and 466 supported mixer entries and 5, 6, and 5 supported receiving entries. Exact zero-correction execution left substantial opportunity to adapt. Matched decoded initialization receipt (archive path `experiments/results/step124-reversible-initialization.json`)

Coupling improved useful learning relative to the two deep controls while using about 25% fewer editable bits. It did not stabilize the full trajectory. The epoch-four-to-five drop occurred on both training and validation. Each logical state contained 511 distinct codes at epoch four and 512 at epoch five, and inversion remained exact. The final state's Hamming class gap fell from 0.10321 to 0.08348, and first-bank mixer commitments rose from 16,611 to 24,461. First-bank credit still agreed in sign with exact full-model forcing on 98.35% of jointly nonzero sampled wishes at epoch five, versus 73.99% for ordinary XOR. Preserving codes and agreeing on isolated wish signs can coexist with destructive collective changes. The matched comparison uses the shallow-selected support two and batch 512 throughout. The Step 12.3 XOR result used support four and batch 128, so that prior result cannot identify either setting as the sole cause of the change. Matched composition trajectories (archive path `experiments/results/step124-reversible.json.gz`) · Exact forcing and path ablations (archive path `experiments/results/step124-reversible-assays.json.gz`)

The fitted coupling model relied on learned corrections as well as the fixed skips. Its second physical bank has no direct head outputs, since those coordinates are subsequently updated again. Restoring the second bank reduced validation accuracy from 66.82% to 4.22% and moved 24.04% and 59.50% of bank-three and bank-four bits on separate examples. The later fixed-skip ablations reduced validation by 48.24, 40.36, and 27.28 points. Closest monotone threshold replacements for each correction branch separately changed accuracy by at most 0.02 point. The measured dependence is on the learned composition of mixers, mostly threshold-like corrections, and skips in this fitted program. All five sampled full commits in epoch five raised count CE on separate training examples, and three also raised count CE on the fitting examples. The local first-bank force correlation increased during that same epoch, from 0.910 to 0.960. The replay shows poor transfer and unstable actual updates even with strong isolated credit agreement. Epoch-one and epoch-five ablations (archive path `experiments/results/step124-reversible-assays.json.gz`)

## F. Evaluate statistical mechanisms on healthy learning

The healthy stochastic comparison uses width 512 with the selected point-basis settings. Both stochastic arms start from the same executable and empty history as deterministic training. Calibration keeps the deterministic epoch-one executable and history fixed over 32 minibatches of the next training order. Evidence priority uses rate one in the same exponential support-excess mapping as Step 12.3. The matched fixed probability is 0.083869807, giving 607.64 expected commitments for each arm across 7,245 eligible entry-events. The same protocol on algebraic width 128 matches 127.62 expected commitments over 1,370 events with fixed probability 0.093153118. The frozen trace matches expected counts. The training trajectories can realize different numbers of edits. Healthy calibration and comparison (archive path `experiments/results/step124-priority.json.gz`) · Targeted algebraic comparison (archive path `experiments/results/step124-algebraic-priority.json.gz`)

| Healthy width-512 commitment | Epoch 1 validation | Epoch 5 train / validation | Final validation count CE | Eligible entry-events | Expected commits on realized traces | Realized commits | Training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 87.06% | 91.03% / 90.06% | 0.65465 | 212,194 | 212,194 | 212,194 | 49.43 |
| Evidence priority | 86.86% | 90.84% / 89.94% | 0.68726 | 619,374 | 133,504 | 133,532 | 69.74 |
| Matched fixed probability | 83.04% | 89.74% / 88.94% | 0.75294 | 1,523,610 | 127,785 | 127,882 | 63.54 |

Priority learned faster and finished one accuracy point above matched fixed probability with fairly similar realized turnover. On the separate examples, stochastic priority and fixed probability each yielded positive actual count-CE gains on 17 of 25 sampled updates, compared with 11 of 25 for deterministic. Average separate gain was +0.00277, +0.00237, and +0.00132 respectively. Both stochastic arms had zero harmful fitting-batch replays, versus two for deterministic. Evidence priority can produce more useful stochastic commitment than uniform thinning in healthy learning. The deterministic model still reached better count fit and validation accuracy with lower CPU. It also installed more edits. Realized turnover and eligible populations differ once the executable trajectories separate, so the comparison pairs only the frozen expectation. Actual and expected turnover and exact loss replays (archive path `experiments/results/step124-priority.json.gz`)

In the targeted algebraic comparison both stochastic policies broke the first-update cancellation. Evidence priority accepted 1,007 receiving coefficients and changed 7,053 of 12,669 touched sites. The matched fixed policy accepted 225 and changed 6,576 of 9,267 touched sites. Their local joint gains were +11.90 and +11.41, versus exactly zero under deterministic algebraic commitment. Across five epochs the priority and fixed arms installed 34,070 and 31,264 edits against their on-trajectory expectations of 33,843 and 31,258. Their final training and validation accuracies were 85.32% / 84.30% and 84.46% / 84.20%, compared with 79.91% / 78.78% under deterministic algebraic commitment. The wide first-update gain and later improvement support the overlap diagnosis. Validation count CE was 1.20337 and 1.22397 versus 1.19389 deterministic and 1.00673 for deterministic point. Priority gained 0.10 accuracy point over uniform thinning and harmed separate training loss in 15 out of 25 sampled updates, compared with four for uniform. Both remained behind point. Algebraic overlap intervention (archive path `experiments/results/step124-algebraic-priority.json.gz`)

The healthy forgetting comparison forks the same width-512 checkpoint after five deterministic epochs. The two branches inherit the exact program, RNG state, and all signed and squared moments. From epoch six, only one branch discounts prior exposure with a 55,000-example half-life, including the proper position weights within each minibatch and squaring those weights for the second moment. The positive-current gate still uses the unweighted batch. On a frozen epoch-six probe spanning 8,192 examples, 742 of 743 retained-history eligible entry-events depended on history beyond the current batch. Decay added 21 events and removed none on that window. None of the additions started with negative history. Three distinct sampled gained edits had independent count-CE gains of 0, 0, and −0.000031. There were many entries where negative history met positive current evidence, while the actual change in actionable support on this probe was small. Warm-fork and frozen replay (archive path `experiments/results/step124-forgetting.json.gz`)

| Healthy width 512 after the shared epoch-five checkpoint | Epoch 10 training / validation | Epoch 15 training / validation | Final validation count CE | Final validation raw CE | Epoch 6–15 edits | Epoch 6–15 CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained history | 91.55% / 90.24% | 91.74% / 90.04% | 0.61629 | 0.66152 | 11,407 | 116.16 |
| Exposure-weighted, 55,000 examples | 91.85% / 90.54% | 92.11% / 90.56% | 0.59872 | 0.67463 | 19,803 | 192.52 |

Forgetting lowered validation count CE in all ten post-fork epochs and improved final validation accuracy by 0.52 point on this seed. It also increased raw CE, installed 8,396 additional edits, and produced 119 consecutive reversals versus five. In the 50 separate-probe replays, the mean gain rose from about +0.0000073 to +0.0001007 nats, with positive gains increasing from 11 to 21 and harmful gains from seven to ten. Of the forgetting arm's post-fork edits, 19,284 still needed history beyond what the unweighted current minibatch alone supplied. These results establish a measured healthy continuation benefit for one timescale and seed at roughly 66% extra post-fork CPU. The initial frozen probe gave little evidence of beneficial stale-opposition release, so it does not explain the later gain by itself. Forgetting continuation (archive path `experiments/results/step124-forgetting.json.gz`) · Matched retained continuation (archive path `experiments/results/step124-retained.json.gz`)

The final paired executables agreed on 4,471 correct and 441 incorrect validation examples. Forgetting gained 57 correct predictions and lost 31, for a net 26 of 5,000. This comparison uses the same fixed validation partition and one trained circuit seed. Paired validation predictions (archive path `experiments/results/step124-forgetting-paired.json`)

## G. Confirmed effects and continued training

| Five-epoch shallow test | Seed 42 train / validation | Seed 43 train / validation | Seed 44 train / validation |
| --- | ---: | ---: | ---: |
| Width 128, point | 88.64% / 87.50% | 88.81% / 88.12% | 88.59% / 88.00% |
| Width 512, point | 91.03% / 90.06% | 91.18% / 89.86% | 90.90% / 90.06% |
| Width 128, hierarchical | 85.79% / 85.14% | 86.43% / 85.64% | 85.06% / 84.32% |

Width 512 beat width 128 by 1.74–2.56 validation points across seeds. Hierarchical was the strongest alternative basis in the primary panel and trailed matched point by 2.36–3.68 points across seeds. Train and validation showed the same ordering. Cross-seed shallow comparison (archive path `experiments/results/step124-confirmation-shallow.json.gz`)

| Four-bank seed | Coupling / XOR epoch 1 validation | Coupling epoch 5 train / validation | XOR epoch 5 train / validation | Coupling / XOR epoch 5 count CE |
| --- | ---: | ---: | ---: | ---: |
| 42 | 72.20% / 36.22% | 67.15% / 66.82% | 51.64% / 51.10% | 1.41105 / 1.68987 |
| 43 | 72.30% / 30.66% | 35.17% / 34.96% | 51.14% / 50.38% | 1.85676 / 1.68827 |
| 44 | 61.22% / 14.84% | 40.40% / 40.36% | 19.53% / 19.56% | 1.76997 / 2.18375 |

Reversibility helped onset on all three seeds. The longer ranking was seed-dependent. Coupling beat ordinary XOR at epoch five on seeds 42 and 44, while ordinary XOR overtook coupling on seed 43. Both coupling confirmations lost substantial fit on their training partitions. Small train–validation gaps accompany these weak endpoints because performance is low on both sets. Cross-seed composition (archive path `experiments/results/step124-confirmation-composition.json.gz`) · [Paired full-training and validation curves](figures/step124-training-validation.png)

| Seed-42 continued control | Epoch 5 train / validation | Epoch 10 train / validation | Epoch 15 train / validation | Final count CE | Total training CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width 128, point | 88.64% / 87.50% | 89.26% / 88.16% | 89.35% / 88.02% | 0.98142 | 46.72 |
| Width 512, point, retained history | 91.03% / 90.06% | 91.55% / 90.24% | 91.74% / 90.04% | 0.61629 | 165.59 |
| Four-bank reversible coupling | 67.15% / 66.82% | 54.27% / 53.74% | 50.97% / 51.66% | 1.62547 | 79.82 |

The wider shallow model's accuracy plateaued even as validation count CE kept improving. Its train–validation accuracy gap grew from 0.97 to 1.70 points. At both widths validation accuracy remained near its earlier peak. Coupling lost training fit, reached 36.04% validation at epoch thirteen, and recovered partially at epoch fifteen. Each block preserved the current first bank's 477 distinct codes on the fixed 512-image probe. Across updates the first bank itself had changed and had fewer distinct codes than at epoch five. Even then, restoring the second physical bank, which had no direct readout votes, reduced validation from 51.66% to 5.04% and moved 58.27% of bank-four output bits on the separate probe. Dependence on learned indirect computation and sustained predictive accuracy are separate measurements. Continued models (archive path `experiments/results/step124-continuation.json.gz`) · Retained-width reference (archive path `experiments/results/step124-retained.json.gz`) · Continued coupling ablations (archive path `experiments/results/step124-reversible-continuation-assay.json.gz`)

## Minimal supported methodology

The simplest supported setting remains a point-basis shallow LCL program with exact additive local wishes, scaled magnitude history, count supervision, and deterministic commitment. Support two and batch 512 worked together, and width was a useful capacity knob over the tested range. The benefits of wider models appeared on both partitions, with a modest growing accuracy gap and continued count-loss improvement in the longest width-512 run. The results support capacity gains over this width range while leaving the limits of scaling and the effect of the width-dependent pseudocount open.

Invertibility of a basis and invertibility of a graph block establish different properties. The tested bases retain the whole truth-table space and change which isolated edits receive support. The tested reversible block retains fixed-state information and changes how features compose. The basis results show overlapping observed masks can defeat simultaneous Boolean commitment even when each edit has positive support. The composition results show that information preservation can improve onset and useful indirect computation while leaving late fit and stability unresolved. Across these configurations the failures show up on training data as well as validation.

Evidence priority is useful relative to calibrated uniform thinning in the healthy comparison. Deterministic learning supplied the better simple baseline. Exposure weighting is a candidate for continued shallow refinement, with a single-seed improvement in count CE and accuracy at a sizable CPU cost. The algebraic probe is the one secondary basis–optimizer combination. A further nonthreshold initializer and an identity-copy persistent initializer were omitted to keep the initial basis and architecture effects isolated. Shared address memory stayed diagnostic because its equivalence conditions fail after independent resets or changed receiving functions. No additional basis, width, threshold, or half-life grid was run.

## Reproduction and artifacts

From the repository root, use the standard MNIST files under `data/mnist`. The commands below use one BLAS thread per worker and write into a separate artifact directory. The condition name encodes width or connectivity and the metadata records basis, support, batch, seed, data hashes, and timing. The NPZ checkpoints store the executable, coefficient-basis configuration, scaled optimizer arrays, RNG, and completed order prefix. Model JSONs contain the decoded packed programs. All 29 run archives were checked against their exported programs and restored optimizer checkpoints. [Outputs](../../experiments/results/README.md) · Checkpoints (historical path `experiments/results/step124-checkpoints/README.md`) · Executables (archive path `experiments/results/step124-models/README.md`)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
step124_out="$PWD/artifacts/step124-repro"
mkdir -p "$step124_out"
panel124() {
  step124_panel="$1"
  shift
  python -m experiments.step124_learning --epochs 5 --workers 3 \
    --checkpoints-dir "$step124_out/checkpoints/epoch5" --early-dir "$step124_out/checkpoints/epoch1" \
    --models-dir "$step124_out/models/epoch5" --output "$step124_out/step124-$step124_panel.json.gz" "$@"
}
panel124 reference --condition shallow128
panel124 scaling --workers 2 --condition shallow256 --condition shallow512
panel124 bases --condition threshold128 --condition hierarchical128 --condition algebraic128
panel124 persistent --condition persistent32
panel124 persistent-wide --condition persistent128
panel124 reversible --condition sequential4 --condition xor4 --condition coupling4

python -m experiments.step124_shallow \
  --checkpoint "$step124_out/checkpoints/epoch1/shallow128-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch1/shallow256-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch1/shallow512-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/shallow128-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/shallow256-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/shallow512-42.npz" \
  --output "$step124_out/step124-shallow-assays.json.gz"
python -m experiments.step124_basis_diagnostics \
  --checkpoint "$step124_out/checkpoints/epoch5/shallow128-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/threshold128-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/hierarchical128-42.npz" \
  --checkpoint "$step124_out/checkpoints/epoch5/algebraic128-42.npz" \
  --output "$step124_out/step124-basis-assays.json.gz"
```

Run `python -m experiments.step124_composition --checkpoint PATH --output PATH` with repeatable checkpoint flags. The persistent and reversible assay archives record the selected epoch-one and epoch-five checkpoints, and the later coupling assay uses its epoch-fifteen checkpoint. Each assay uses the same fixed training and validation probes and checks its input program and optimizer for mutation.

```sh
python -m experiments.step124_mechanisms priority \
  --reference-checkpoint "$step124_out/checkpoints/epoch1/shallow512-42.npz" \
  --deterministic-archive "$step124_out/step124-scaling.json.gz" \
  --checkpoints-dir "$step124_out/checkpoints/epoch5" --models-dir "$step124_out/models/epoch5" \
  --output "$step124_out/step124-priority.json.gz"
python -m experiments.step124_mechanisms priority --targeted-basis \
  --reference-checkpoint "$step124_out/checkpoints/epoch1/algebraic128-42.npz" \
  --deterministic-archive "$step124_out/step124-bases.json.gz" \
  --checkpoints-dir "$step124_out/checkpoints/epoch5" --models-dir "$step124_out/models/epoch5" \
  --output "$step124_out/step124-algebraic-priority.json.gz"
python -m experiments.step124_mechanisms forgetting \
  --reference-checkpoint "$step124_out/checkpoints/epoch5/shallow512-42.npz" \
  --checkpoints-dir "$step124_out/checkpoints/epoch15" --models-dir "$step124_out/models/epoch15" \
  --output "$step124_out/step124-forgetting.json.gz"

panel124 confirmation-shallow --workers 2 --seed 43 --seed 44 \
  --condition shallow128 --condition shallow512 --condition hierarchical128
panel124 confirmation-composition --workers 2 --seed 43 --seed 44 --condition coupling4 --condition xor4
mkdir -p "$step124_out/checkpoints/epoch15"
for step124_case in shallow128-42 shallow512-42 coupling4-42; do
  cp "$step124_out/checkpoints/epoch5/$step124_case.npz" "$step124_out/checkpoints/epoch15/"
done
python -m experiments.step124_learning --epochs 15 --workers 1 --resume --condition shallow512 \
  --checkpoints-dir "$step124_out/checkpoints/epoch15" --models-dir "$step124_out/models/epoch15" \
  --output "$step124_out/step124-retained.json.gz"
python -m experiments.step124_learning --epochs 15 --workers 1 --resume --condition shallow128 --condition coupling4 \
  --checkpoints-dir "$step124_out/checkpoints/epoch15" --models-dir "$step124_out/models/epoch15" \
  --output "$step124_out/step124-continuation.json.gz"
```

```sh
python -m experiments.step123_trace --output "$step124_out/reference-decisions.json.gz"
python -m experiments.step123_equivalence \
  --reference experiments/results/step123-tagged-replay.json.gz \
  --optimized experiments/results/step123-optimized-reference.json.gz \
  --reference-decisions experiments/results/step123-reference-decisions.json.gz \
  --optimized-decisions "$step124_out/reference-decisions.json.gz" \
  --output "$step124_out/reference-replay.json"
python -m experiments.step124_composition --matched-initialization \
  --output "$step124_out/step124-reversible-initialization.json"
python -m unittest discover -q
python -S -m unittest discover -q
```

Replaying the current source against the archived exact learner matched the full sequence of 2,150 eligibility and commitment fingerprints. All 94 tests passed. Discovery without site packages ran 34 entries with 15 expected NumPy-dependent skips. The suite checks scalar basis moments and finite interventions, arbitrary count-domain sizes, overlap and shared-history fixtures, exact packed graph execution and inversion, counterfactual diagnostic immutability, and priority and exposure-weighted resume. Exact reference verification (archive path `experiments/results/step124-reference-reproducibility.json`) · [Test inventory](../../tests/README.md)

The plotting commands read the committed result files. The validation plots preserve within-epoch scores against examples, global updates, and training CPU. The paired plot reports full-training and validation accuracy from the same epoch-end program. [Figure inventory](figures/README.md) · Complete paired epoch metrics (archive path `experiments/results/step124-generalization.json.gz`)

```sh
python -m experiments.step124_curves --figures "$step124_out/figures" \
  --panel 'reference:reference,step123-support/support2,step123-batch/batch512' \
  --panel 'scaling:reference,scaling,confirmation-shallow/shallow128,confirmation-shallow/shallow512' \
  --panel 'bases:reference,bases,confirmation-shallow/shallow128,confirmation-shallow/hierarchical128' \
  --panel 'persistent:reference,scaling/shallow512,persistent,persistent-wide' \
  --panel 'reversible:reference,reversible,confirmation-composition' \
  --panel 'healthy-priority:scaling/shallow512,priority' \
  --panel 'algebraic-priority:bases/algebraic128,algebraic-priority' \
  --panel 'continuation:continuation,retained,forgetting' \
  --activity-panel 'shallow-activity:reference,scaling' \
  --output "$step124_out/step124-curves.json.gz"
set --
for step124_panel in reference scaling bases persistent persistent-wide reversible priority algebraic-priority forgetting retained confirmation-shallow confirmation-composition continuation; do
  set -- "$@" --archive "experiments/results/step124-$step124_panel.json.gz"
done
python -m experiments.step124_generalization "$@" \
  --figure "$step124_out/figures/step124-training-validation.png" \
  --output "$step124_out/step124-generalization.json.gz"
python -m experiments.step123_interference "$@" --output "$step124_out/step124-interference.json"
```
