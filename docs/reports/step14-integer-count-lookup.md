# Step 14 — Refinement learning of Integer Count LookUp networks

ICL tests whether discrete learning can improve a fixed-width integer
network by developing versions of its existing computation and publishing
them into permanent slots. It reuses UD-LCL's CountQuant, ZoomNorm, additive
inertia, and count cross-entropy kernels. ICL has a separate learner and an
independent executable format. The experiments that vary direct bit
learning versus refinement, including the standalone learner, are
collected in [Step 14.1](step14-1-direct-bit-learning.md).
The refinement and UD-LCL reproduction commands in this report use
revision `e72355a`. See the [historical checkout guide](README.md#historical-checkout).

## Five-epoch comparison at a glance

Each cell gives validation accuracy and count CE at epoch 5. Runs
share seed 42 and the MNIST split. The detailed sections specify
the settings, training metrics, and transition counts. UD-LCL depth
counts the output bank, so depths 1, 2, and 4 correspond to the
zero-, one-, and three-block columns below.

| Configuration | 0 residual blocks | 1 residual block | 3 residual blocks | 4 residual blocks |
| --- | ---: | ---: | ---: | ---: |
| Initial refinement | 85.52% / 0.84499 | 90.36% / 0.65591 | 88.10% / 0.68220 | — |
| Bit threshold 1.0, refinement only | 88.02% / 0.76833 | 82.44% / 0.69612 | 90.10% / 0.65380 | — |
| Functional retirement | 87.02% / 0.80596 | 88.38% / 0.67945 | 88.94% / 0.69603 | — |
| Inactive initialization | 85.72% / 0.79973 | 87.90% / 0.71894 | 85.24% / 0.71889 | — |
| Sparse initialization across projections | 84.12% / 0.85914 | 87.18% / 0.74693 | 88.96% / 0.65484 | — |
| Bit threshold 1.0 with retirement | 88.10% / 0.78483 | 88.60% / 0.71302 | 85.08% / 0.68258 | — |
| Readiness 2.0 with retirement | 85.22% / 0.82996 | 88.62% / 0.73775 | 84.76% / 0.76576 | — |
| Row refinement | 88.80% / 0.81524 | 91.78% / 0.68398 | 91.94% / 0.69755 | — |
| Row refinement, readiness 2.0 | 87.92% / 0.87553 | 91.48% / 0.72284 | 90.02% / 0.74898 | — |
| Paired CQLUTs, direct sparse embedding (default) | 88.70% / 0.83227 | 93.76% / 0.69877 | 93.30% / 0.66898 | 93.42% / 0.63562 |
| Paired CQLUTs, direct ordinary embedding | 89.98% / 0.76360 | 85.18% / 0.70223 | 93.16% / 0.65276 | — |
| [Grouped residuals, paired output](#grouped-residual-hidden-paths) | — | 94.24% / 0.69546 | 92.50% / 0.56657 | — |
| UD-LCL, sparse embedding | 93.96% / 0.66608 | 94.02% / 0.67059 | 94.64% / 0.63297 | — |
| UD-LCL, ordinary embedding | 94.42% / 0.66291 | 93.48% / 0.67414 | 94.22% / 0.63516 | — |

## Findings and current default

- Grouping each residual hidden path improved one-block validation
  accuracy by 0.48 points. At three blocks it lowered count CE from
  0.66898 to 0.56657 while validation accuracy fell from 93.30% to 92.50%.
- Extending the default ICL from three to four blocks raised validation
  accuracy from 93.30% to 93.42% and lowered count CE from 0.66898 to
  0.63562, with 137,216 additional published bits.
- Row refinement reduced classifier candidates from 256 input columns
  to ten output rows and increased transition counts in the three-block
  network. Raising row readiness to 2.0 reduced refinements and
  worsened validation accuracy and count CE at every depth.
- Ordinary embedding initialization improved shallow ICL and lowered
  three-block ICL count CE, but reduced one-block ICL accuracy by
  8.58 points. In UD-LCL, the same initialization change moved
  validation accuracy by at most 0.54 points across depths.

ICL now defaults to a sparse embedding trained in place, ordinary
initialization for the other projections, paired CQLUT–unary column
refinement, and functional retirement. Bit inertia and module readiness
both use a threshold of 1.0. The runner defaults to zero residual
blocks and five MNIST epochs. UD-LCL retains its sparse embedding
default. Each comparison uses one seed.

## Architecture and credit

Each projection reads one 16-entry Boolean CQLUT per input coordinate and
sums the corresponding outgoing two-entry unary LUT votes for each output
coordinate. The embedding reads the binarized MNIST pixels by identity.
A projection with (n) inputs and (m) outputs stores (n(16+2m)) logical
bits, or (2nm) for the embedding. The affine training pass computes integer
counts exactly with FP32 contractions when the integer bound permits.
Packed inference computes the same counts with integer bit operations.

The embedding produces a stream of width 256. Each residual block applies
ZoomNorm, projects the stream to width 128, projects back to width 256,
and adds the result to the raw stream. The output reads the final stream
through ZoomNorm and projects directly to ten class counts. The second
projection in a branch reads counts with attainable mass 256 and
contributes 128 units of attainable mass to the residual stream. Shallow
ICL has just the embedding, ZoomNorm, and the output projection.

Each slot owns its receiver and outgoing column, and starts with a
developing candidate identical to the published copy. Between publications,
candidate bits develop through addressed evidence divided by their RMS
over visited examples. Publication uses the mean isolated replacement gain
divided by its minibatch RMS. Bit and publication readiness retain 0.99 per
minibatch and trigger at 0.5 and 1.0 respectively. Acceptance resets
publication readiness and carries the bit inertia for that slot through
the step. Renewal resets both accumulators. The random restart rate is
(10^{-3}) per eligible slot per minibatch. The reflected rule starts below
readiness (-0.5) and reaches certainty at (-10). Both renewal paths
use the existing equal-probability choice between a fresh draw and a
copy, restricted to the slot's own published parameters.

The forward and backward passes use a single published snapshot. Residual
credit is linear in the local vote displacement under the cached
downstream utility. Backward propagation through CQLUTs uses a
central-difference radius of (1/64) of attainable mass with fractional
probes. The output uses exact count CE for isolated replacements and receiver
wishes. It computes hard-target replacement gains from candidate and
reference total votes and target-class votes. The existing class-blocked
kernel supplies outgoing bit moments. Soft-target credit uses bounded slot
tiles. Joint gains are diagnostics, so publications proceed independently.

## Protocol

All runs use seed 42, the repository's 55,000/5,000 binarized MNIST split,
minibatches of 512 and five epochs. The UD-LCL comparison uses the Step
13.1 defaults with surrogate radius 1/64, prospective bank width 128,
and per-module complexity price 0.00003. Its depths
1, 2, and 4 match the ICL residual-block counts of 0, 1, and 3. These
are matched data and depth comparisons. Fixed-width dense ICL and
constructive UD-LCL differ in projection count, logical size, and cost.

## Five-epoch MNIST results

| Model | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Published bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| ICL · 0 blocks | 85.47% | 85.52% | 0.83919 | 0.84499 | 410,624 |
| ICL · 1 block | 90.35% | 90.36% | 0.64509 | 0.65591 | 547,840 |
| ICL · 3 blocks | 88.78% | 88.10% | 0.66268 | 0.68220 | 822,272 |
| UD-LCL · depth 1 | 95.72% | 93.96% | 0.63112 | 0.66608 | 478,936 |
| UD-LCL · depth 2 | 95.46% | 94.02% | 0.64042 | 0.67059 | 564,096 |
| UD-LCL · depth 4 | 95.23% | 94.64% | 0.61564 | 0.63297 | 625,272 |

One residual block gave ICL its highest accuracy and lowest count CE.
Its validation accuracy was 4.84 percentage points higher than shallow
refinement ICL and 2.26 points higher than the three-block model. Compared
with UD-LCL depth 2, it had 3.66 points lower validation accuracy and
0.01468 lower validation CE, with about 3% fewer published bits. Count CE
assesses the full smoothed score distribution, while accuracy depends on
the top class.

UD-LCL had higher validation accuracy at all matched depths. ICL's train
and validation accuracies tracked closely. Its accuracy deficit was
already present on the training set at five epochs. The comparison with a
shallow direct-update control is in [Step 14.1](step14-1-direct-bit-learning.md#shallow-five-epoch-direct-bit-control).

Each cell below gives validation accuracy and count CE.

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ICL · 0 blocks | 52.18% / 1.88812 | 70.08% / 1.25459 | 84.56% / 0.90870 | 86.30% / 0.83643 | 85.52% / 0.84499 |
| ICL · 1 block | 76.86% / 1.32374 | 81.16% / 0.85264 | 85.84% / 0.74024 | 88.88% / 0.68870 | 90.36% / 0.65591 |
| ICL · 3 blocks | 68.38% / 1.31998 | 76.92% / 0.94376 | 80.92% / 0.82601 | 86.26% / 0.69056 | 88.10% / 0.68220 |
| UD-LCL · depth 1 | 88.98% / 0.96129 | 92.34% / 0.76590 | 93.26% / 0.69977 | 94.16% / 0.67191 | 93.96% / 0.66608 |
| UD-LCL · depth 2 | 88.18% / 0.92755 | 90.80% / 0.74579 | 93.00% / 0.71067 | 93.64% / 0.68361 | 94.02% / 0.67059 |
| UD-LCL · depth 4 | 88.18% / 1.00645 | 92.20% / 0.78201 | 92.22% / 0.69719 | 92.46% / 0.68786 | 94.64% / 0.63297 |

ICL uses 401,408 embedding bits, 9,216 head bits, and 137,216 per
residual block. The constructive comparator's widths and lifecycle counts
are cumulative through epoch five, with the head last.

| Model | Final bank widths | Commits | Retirements |
| --- | --- | --- | --- |
| UD-LCL · depth 1 | 134 | 170 | 36 |
| UD-LCL · depth 2 | 79 / 132 | 83 / 162 | 4 / 30 |
| UD-LCL · depth 4 | 29 / 39 / 63 / 130 | 35 / 46 / 65 / 180 | 6 / 7 / 2 / 50 |

## Cold start and refinement

Every ICL projection developed candidate bits on the first minibatch,
and initial replacement gains were exactly zero. The shallow head
published on update 4 and the embedding on update 5. With one block, the
head first published on update 5, the embedding on update 6, and both
branch projections on update 7. In the three-block model, the head first
published on update 5 and the six branch projections first published
between updates 10 and 16. No special cold-start mechanism was used.

Publication volume declined strongly as training progressed. The
shallow run went from 4,042 publications in epoch 1 to 235 in epoch 5,
the one-block model from 2,402 to 203, and the three-block model from
2,084 to 311. Candidate bits continued to flip in the embedding and
residual projections even with fewer publications. In the three-block
run the second projection of the first block ended with 41.4% of its
candidate bits different from the published copy, and published 106 times
in five epochs. The corresponding projection in the last block ended
with 24.5% divergence and published 1,161 times. The output head published
early at all depths and had less than 1.6% final bit divergence.

The table covers all five epochs. Random restart rates divide by
slot-updates eligible for renewal. Reflected rates further exclude
random restarts. Activation is the fraction of published reader outputs equal to
one. Slope coverage is the fraction with nonzero central-difference slope.
Divergence is the fraction of candidate bits that differ from their
published counterpart after an update. Mean gain is per minibatch with
at least one publication in that projection. `R2.1` denotes the first
projection of residual block 2.

| Residual blocks | Projection | Published | Random restart | Reflected | UC / CQLUT flips | Divergence mean / final | Activation / slope | Isolated / joint gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Embedding | 7,364 | 455 (0.11%) | 9,057 (2.18%) | 3,750,165 / 0 | 28.9% / 32.5% | 13.2% / — | 0.04110 / 0.04110 |
| 0 | Head | 1,509 | 134 (0.10%) | 202 (0.15%) | 6,614 / 3,106 | 2.3% / 1.5% | 56.4% / 8.9% | 0.00577 / 0.00581 |
| 1 | Embedding | 1,538 | 461 (0.11%) | 4,064 (0.96%) | 2,487,396 / 0 | 34.7% / 37.2% | 13.2% / — | 0.00706 / 0.00706 |
| 1 | R1.1 | 575 | 132 (0.10%) | 348 (0.25%) | 301,181 / 11,870 | 31.2% / 36.2% | 43.4% / 15.0% | 0.00270 / 0.00270 |
| 1 | R1.2 | 1,166 | 58 (0.09%) | 230 (0.34%) | 299,491 / 2,406 | 21.8% / 26.5% | 50.0% / 30.2% | 0.00346 / 0.00346 |
| 1 | Head | 1,225 | 134 (0.10%) | 128 (0.09%) | 5,705 / 2,561 | 2.0% / 1.0% | 51.2% / 5.0% | 0.00402 / 0.00406 |
| 3 | Embedding | 698 | 460 (0.11%) | 2,227 (0.53%) | 2,028,548 / 0 | 35.4% / 39.2% | 13.2% / — | 0.00540 / 0.00540 |
| 3 | R1.1 | 187 | 133 (0.10%) | 102 (0.07%) | 183,024 / 13,681 | 32.9% / 35.7% | 46.4% / 12.0% | 0.00265 / 0.00265 |
| 3 | R1.2 | 106 | 59 (0.09%) | 181 (0.26%) | 313,441 / 2,459 | 37.5% / 41.4% | 47.1% / 26.8% | 0.00276 / 0.00276 |
| 3 | R2.1 | 265 | 142 (0.10%) | 156 (0.11%) | 205,640 / 13,682 | 31.8% / 33.9% | 43.0% / 11.3% | 0.00240 / 0.00240 |
| 3 | R2.2 | 295 | 61 (0.09%) | 176 (0.26%) | 310,722 / 2,286 | 34.6% / 38.6% | 55.7% / 27.9% | 0.00194 / 0.00194 |
| 3 | R3.1 | 501 | 142 (0.10%) | 273 (0.20%) | 282,839 / 12,979 | 32.4% / 35.4% | 43.0% / 12.5% | 0.00180 / 0.00180 |
| 3 | R3.2 | 1,161 | 80 (0.12%) | 132 (0.19%) | 260,556 / 1,943 | 23.9% / 24.5% | 50.8% / 27.1% | 0.00234 / 0.00234 |
| 3 | Head | 1,296 | 134 (0.10%) | 123 (0.09%) | 5,544 / 2,924 | 2.0% / 0.8% | 54.6% / 4.7% | 0.00341 / 0.00345 |

No projection had a negative local joint gain on a publication
minibatch. Terminal joint gains were close to the sum of the isolated
gains. For intermediate projections this agreement follows from the
linear frozen-utility model. These diagnostics measure each projection
in its own frozen context.

Head surrogate coverage fell from 12.1% to 6.3% for shallow ICL, from
11.0% to 2.7% for one block, and from 7.3% to 3.2% for three blocks
between epochs 1 and 5.
These measurements count activation changes between the two probes,
before multiplying by the downstream utility.

## Runtime and verification

Wall time and throughput cover fitting, including minibatch and
telemetry handling. Timed CPU covers runner-reported learning phases.
Peak RSS includes the loaded dataset and epoch evaluation. The runs used
one BLAS thread each and overlapped on the host, so effective wall
throughput also reflects co-scheduling.

| Model | Fit wall | Training examples/s | Timed step CPU | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| ICL · 0 blocks | 79.8 s | 3,448 | 48.0 s | 166.9 MiB |
| ICL · 1 block | 114.4 s | 2,404 | 68.4 s | 167.2 MiB |
| ICL · 3 blocks | 159.2 s | 1,728 | 107.5 s | 167.7 MiB |
| UD-LCL · depth 1 | 54.3 s | 5,065 | 34.4 s | 166.6 MiB |
| UD-LCL · depth 2 | 56.6 s | 4,859 | 47.4 s | 166.4 MiB |
| UD-LCL · depth 4 | 76.4 s | 3,598 | 69.5 s | 166.5 MiB |

Refinement accounted for 84%, 80%, and 77% of timed step CPU for
ICL with zero, one, and three blocks. In a separate profile of updates
21–32, the inherited hard-target output moment kernel took about 36 ms
per step for shallow ICL. For three blocks, the combined nonterminal
development and proposal paths took about 111 ms per step, including
evidence reductions and vote-difference contractions. The validated
class-blocked terminal moment reduction was kept for this step.

Saved ICL checkpoints matched between affine and packed inference on all
5,000 validation examples. A separate serial benchmark used the same
1,024 validation examples for each checkpoint, batches of 512, and the
median of five forward passes.

| ICL model | Affine | Packed integer |
| --- | ---: | ---: |
| 0 blocks | 8.9 ms | 22.7 ms |
| 1 block | 19.8 ms | 45.7 ms |
| 3 blocks | 25.3 ms | 71.1 ms |

The initial 48-test suite passed, including explicit hard- and soft-target
interventions, packed execution, hidden-width expansion, residual and
mass credit, bit moments and visits, publication and renewal, and a
seeded ICL replay with reversed projection update order. A separate
before-and-after UD-LCL replay on 48 MNIST minibatches matched bit for
bit across traces, parameters, scores, accumulators, references,
structural events, and RNG state. That replay included 41 admissions,
six retirements, and three refinements.

## Reproduction

From the repository root, with the local MNIST archives available:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
destination=$(mktemp -d artifacts/step14-icl-mnist-XXXXXXXX)
for blocks in 0 1 3; do
  python -m experiments.train_icl --blocks "$blocks" --epochs 5 --bit-threshold 0.5 \
    --no-inplace-embedding --no-functional-retirement --destination "$destination"
  python -m experiments.train_unified_lcl --depth "$((blocks + 1))" --epochs 5 --destination "$destination/udlcl"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover
```

The [local run directory](../../artifacts/step14-icl-mnist-TQKT153Q/)
contains per-epoch metrics, the first 20 updates' telemetry, and final
packed executables. The historical ICL runner at revision `e72355a` records
projection-level publication, renewal, bit flips, divergence, activation
balance, surrogate coverage, and isolated and joint gain.

## Functional retirement

Each slot has a fixed, randomly shuffled null column of constant unary
LUTs. It casts one vote for half the outputs, rounded down for odd widths.
Retirement evaluates the isolated replacement against the same frozen
published context as refinement. It uses the existing readiness retention
and threshold, with an independent accumulator. Refinement wins ties in
eligibility. Accepted retirement keeps the receiver LUT, publishes the null
column, and starts a fresh candidate with cleared readiness, inertia, and
age. Retired slots become eligible for retirement again after a refinement
replaces the null column. Projection dimensions and published bit counts
stay fixed.

The matched comparison used seed 42, five MNIST epochs, the 0.5 bit
threshold and 1.0 publication threshold. Connection density is the final
fraction of published unary LUTs with different outputs at zero and one.
Re-refinement counts the first accepted refinement following a retirement.
Event counts sum over all projections and epochs. Wall throughput includes
minibatch fitting and telemetry, with runs overlapping on the host.
CPU seconds are per fitting epoch and exclude evaluation.

| Blocks | Mode | Train accuracy | Val accuracy | Train count CE | Val count CE | Refinements | Retirements | Re-refinements | Final retired slots | Density | Fit examples/s | Fit CPU s/epoch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | baseline | 85.47% | 85.52% | 0.83919 | 0.84499 | 8,873 | 0 | 0 | 0 | 41.87% | 2,452 | 9.9 |
| 0 | retirement | 87.12% | 87.02% | 0.79693 | 0.80596 | 3,606 | 841 | 472 | 369 | 21.86% | 1,949 | 11.6 |
| 1 | baseline | 90.35% | 90.36% | 0.64509 | 0.65591 | 4,504 | 0 | 0 | 0 | 40.68% | 2,300 | 13.8 |
| 1 | retirement | 89.29% | 88.38% | 0.66235 | 0.67945 | 4,275 | 556 | 273 | 283 | 30.40% | 1,377 | 16.5 |
| 3 | baseline | 88.78% | 88.10% | 0.66268 | 0.68220 | 4,509 | 0 | 0 | 0 | 41.73% | 2,636 | 18.8 |
| 3 | retirement | 89.10% | 88.94% | 0.68437 | 0.69603 | 4,336 | 440 | 177 | 263 | 34.56% | 952 | 25.8 |

Run the comparison with `python -m experiments.train_icl --blocks N --epochs 5`
with `--bit-threshold 0.5 --no-inplace-embedding` and either
`--functional-retirement` or `--no-functional-retirement`, using separate destinations.
The [local metrics and checkpoints](../../artifacts/step14-icl-retirement-Yjk4ETDY/) retain
per-projection and per-epoch retirement counts and density.

### Retirement scoring verification

The optimized nonterminal path contracts the constant-minus-published
vote coefficients for eligible slots. Subtracting the coefficients
before contraction avoids cancellation from separately rounded utilities.
Terminal retirement retains exact count-CE credit. A 24-minibatch replay
against dense scoring produced the same structural decisions and
published parameters. Different contraction shapes can still produce
small FP32 rounding differences.

## Functionally inactive initialization

The non-embedding projections start with complementary pairs of constant
unary columns and midpoint CQLUTs. Each pair casts one vote to every
output. An unpaired column, when present, casts zero votes uniformly.
The published affine weights are zero and initial counts are uniform
within each projection. Candidate columns start from independent ordinary
initialization. The embedding, attainable masses, and publication rules
are the same under both strategies.

These six runs used five MNIST epochs, seed 42, bit inertia threshold 0.5,
publication threshold 1.0, and functional retirement in both conditions. The inactive runs used the
optimized retirement scorer. The ordinary results come from the archived
retirement runs, which used the original dense scorer. A short
deterministic replay verified agreement in their transition decisions
and published parameters. An active module has an input-dependent outgoing LUT and a
nonconstant CQLUT, or the embedding's identity reader. Model-wide active
fraction weights projections by slot count. Connection density weights by
unary LUT count. Publications include first admissions and subsequent
refinements. Retirement events are tabulated separately.

| Blocks | Initialization | Train accuracy | Val accuracy | Train count CE | Val count CE | Active modules | Connection density | Publications | First admissions | Retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | ordinary | 87.12% | 87.02% | 0.79693 | 0.80596 | 63.75% | 21.86% | 3,606 | 0 | 841 |
| 0 | inactive | 85.95% | 85.72% | 0.78750 | 0.79973 | 65.29% | 22.94% | 3,595 | 256 | 775 |
| 1 | ordinary | 89.29% | 88.38% | 0.66235 | 0.67945 | 79.07% | 30.40% | 4,275 | 0 | 556 |
| 1 | inactive | 88.40% | 87.90% | 0.70183 | 0.71894 | 73.95% | 29.97% | 4,134 | 588 | 659 |
| 3 | ordinary | 89.10% | 88.94% | 0.68437 | 0.69603 | 87.14% | 34.56% | 4,336 | 0 | 440 |
| 3 | inactive | 85.59% | 85.24% | 0.70574 | 0.71889 | 71.62% | 27.49% | 4,714 | 1,125 | 537 |

Inactive initialization finished behind ordinary initialization in
validation accuracy at all three depths. The one-block gap was 0.48
percentage points and the three-block gap was 3.70 points. Shallow ICL
had slightly lower count CE. With three blocks, the model published
more replacements overall and retained fewer input-dependent slots
and connections.

The embedding, head, and second projection in each residual block first
received nonzero backward credit at minibatch 8. The first projections
in the residual blocks began receiving it between minibatches 14 and 31.
At ordinary initialization every projection already had nonzero credit
on the first minibatch.

Credit coverage counts nonzero downstream count utility for each
nonterminal projection and nonzero published receiver wish for the head.
The first-credit column gives the first minibatch with a nonzero entry.
Candidate credit can develop the classifier before its published receiver
wish becomes nonzero. The ordinary runs did not record epoch credit
coverage. Their first-minibatch credit was recomputed from the same seed
and data order with updates disabled.

| Blocks | Initialization | Projection | First credit minibatch | Minibatch 1 coverage | Epoch 1 coverage | Epoch 5 coverage | Final active slots | Publications |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | ordinary | embedding | 1 | 5.73% | — | — | 52.9% | 2,396 |
| 0 | ordinary | head | 1 | 89.61% | — | — | 96.9% | 1,210 |
| 0 | inactive | embedding | 8 | 0.00% | 10.36% | 5.00% | 55.2% | 2,225 |
| 0 | inactive | head | 8 | 0.00% | 76.96% | 95.88% | 96.1% | 1,370 |
| 1 | ordinary | embedding | 1 | 10.98% | — | — | 76.0% | 1,447 |
| 1 | ordinary | residual_1_1 | 1 | 39.31% | — | — | 73.4% | 508 |
| 1 | ordinary | residual_1_2 | 1 | 5.97% | — | — | 78.9% | 1,089 |
| 1 | ordinary | head | 1 | 89.61% | — | — | 94.1% | 1,231 |
| 1 | inactive | embedding | 8 | 0.00% | 13.49% | 16.15% | 70.9% | 1,716 |
| 1 | inactive | residual_1_1 | 31 | 0.00% | 3.85% | 18.18% | 68.8% | 585 |
| 1 | inactive | residual_1_2 | 8 | 0.00% | 10.28% | 3.62% | 64.1% | 462 |
| 1 | inactive | head | 8 | 0.00% | 76.59% | 93.08% | 93.4% | 1,371 |
| 3 | ordinary | embedding | 1 | 21.13% | — | — | 92.2% | 653 |
| 3 | ordinary | residual_1_1 | 1 | 39.33% | — | — | 85.2% | 147 |
| 3 | ordinary | residual_1_2 | 1 | 17.22% | — | — | 78.9% | 107 |
| 3 | ordinary | residual_2_1 | 1 | 41.80% | — | — | 81.6% | 236 |
| 3 | ordinary | residual_2_2 | 1 | 12.34% | — | — | 82.0% | 276 |
| 3 | ordinary | residual_3_1 | 1 | 32.33% | — | — | 78.5% | 465 |
| 3 | ordinary | residual_3_2 | 1 | 6.76% | — | — | 90.6% | 1,130 |
| 3 | ordinary | head | 1 | 89.61% | — | — | 92.6% | 1,322 |
| 3 | inactive | embedding | 8 | 0.00% | 17.04% | 30.51% | 79.3% | 1,124 |
| 3 | inactive | residual_1_1 | 29 | 0.00% | 1.69% | 9.59% | 60.5% | 322 |
| 3 | inactive | residual_1_2 | 8 | 0.00% | 15.15% | 23.93% | 43.0% | 132 |
| 3 | inactive | residual_2_1 | 14 | 0.00% | 4.17% | 17.51% | 65.2% | 400 |
| 3 | inactive | residual_2_2 | 8 | 0.00% | 12.33% | 13.72% | 57.0% | 250 |
| 3 | inactive | residual_3_1 | 14 | 0.00% | 4.93% | 19.95% | 66.8% | 476 |
| 3 | inactive | residual_3_2 | 8 | 0.00% | 9.22% | 2.85% | 68.0% | 649 |
| 3 | inactive | head | 8 | 0.00% | 75.60% | 93.79% | 93.8% | 1,361 |

Run `python -m experiments.train_icl --blocks N --epochs 5
--functional-retirement --bit-threshold 0.5 --no-inplace-embedding --initialization MODE` with `MODE` set to `inactive`. The
[archived ordinary runs](../../artifacts/step14-icl-retirement-Yjk4ETDY/retirement/) provide the
comparison. The [local runs](../../artifacts/step14-icl-inactive-93bfOmzd/)
contain full epoch traces and packed executables.

## Sparse initialization across projections

All projections used the embedding's unary initialization distribution
for their initial published columns, with 45% constant zero, 45%
constant one, 5% identity, and 5% negation per connection in expectation.
Candidates start as exact copies, and non-embedding receivers start at
the midpoint threshold. Fresh candidate renewal keeps the existing
embedding-specific sparse and ordinary dense initialization rules. All
runs used five epochs, seed 42, a 0.5 bit-flip threshold, a 1.0
publication threshold, and functional retirement. Ordinary and inactive
results come from the saved runs above.

| Blocks | Initialization | Train accuracy | Val accuracy | Train count CE | Val count CE | Final connection density | Publications | Retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | ordinary | 87.12% | 87.02% | 0.79693 | 0.80596 | 21.86% | 3,606 | 841 |
| 0 | inactive | 85.95% | 85.72% | 0.78750 | 0.79973 | 22.94% | 3,595 | 775 |
| 0 | sparse | 84.15% | 84.12% | 0.84562 | 0.85914 | 21.62% | 3,150 | 730 |
| 1 | ordinary | 89.29% | 88.38% | 0.66235 | 0.67945 | 30.40% | 4,275 | 556 |
| 1 | inactive | 88.40% | 87.90% | 0.70183 | 0.71894 | 29.97% | 4,134 | 659 |
| 1 | sparse | 87.63% | 87.18% | 0.73060 | 0.74693 | 30.69% | 3,994 | 462 |
| 3 | ordinary | 89.10% | 88.94% | 0.68437 | 0.69603 | 34.56% | 4,336 | 440 |
| 3 | inactive | 85.59% | 85.24% | 0.70574 | 0.71889 | 27.49% | 4,714 | 537 |
| 3 | sparse | 89.65% | 88.96% | 0.63638 | 0.65484 | 28.45% | 4,928 | 762 |

The following telemetry is for the all-sparse runs. Coverage uses the same
credit definition as the inactive-initialization comparison.

| Blocks | Projection | First credit minibatch | Epoch 1 coverage | Epoch 5 coverage | Final active modules | Final connection density |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | embedding | 1 | 10.18% | 4.87% | 57.40% | 21.72% |
| 0 | head | 1 | 86.19% | 94.27% | 94.14% | 13.95% |
| 1 | embedding | 1 | 17.22% | 15.59% | 82.27% | 29.68% |
| 1 | residual_1_1 | 1 | 16.23% | 21.04% | 76.95% | 32.42% |
| 1 | residual_1_2 | 1 | 9.42% | 3.50% | 71.88% | 36.55% |
| 1 | head | 1 | 87.14% | 94.38% | 94.53% | 12.38% |
| 3 | embedding | 1 | 27.79% | 35.60% | 82.78% | 27.98% |
| 3 | residual_1_1 | 1 | 18.26% | 17.77% | 80.47% | 25.31% |
| 3 | residual_1_2 | 1 | 21.55% | 26.52% | 67.19% | 19.53% |
| 3 | residual_2_1 | 1 | 22.10% | 20.18% | 80.86% | 29.44% |
| 3 | residual_2_2 | 1 | 15.54% | 16.59% | 74.22% | 33.40% |
| 3 | residual_3_1 | 1 | 13.80% | 20.19% | 74.61% | 30.39% |
| 3 | residual_3_2 | 1 | 9.05% | 3.41% | 75.00% | 36.97% |
| 3 | head | 1 | 85.60% | 93.89% | 93.75% | 10.78% |

To reproduce the new runs, pass `--initialization sparse --functional-retirement --bit-threshold 0.5 --no-inplace-embedding`
to the ICL runner with `--blocks 0`, `--blocks 1`, or `--blocks 3`.
The [sparse run directory](../../artifacts/step14-icl-sparse-qL1ccJll/) contains per-epoch
metrics and packed executables.

## Higher bit inertia with functional retirement

The new runs used ordinary initialization and optimized functional
retirement. The bit-flip threshold was 1.0 and the publication threshold
remained 1.0. All rows use five MNIST epochs and seed 42. The 0.5 retirement
rows reuse the original dense-scoring retirement runs. The 1.0 rows
without retirement reuse the earlier inertia sweep.

| Blocks | Bit threshold | Retirement | Train accuracy | Val accuracy | Train count CE | Val count CE | Candidate flips | Refinements | Retirements | Re-refinements | Final connection density |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5 | On | 87.12% | 87.02% | 0.79693 | 0.80596 | 2,801,823 | 3,606 | 841 | 472 | 21.86% |
| 0 | 1.0 | Off | 88.70% | 88.02% | 0.75611 | 0.76833 | 1,315,002 | 4,680 | 0 | 0 | — |
| 0 | 1.0 | On | 88.15% | 88.10% | 0.77527 | 0.78483 | 1,344,442 | 4,072 | 887 | 512 | 19.74% |
| 1 | 0.5 | On | 89.29% | 88.38% | 0.66235 | 0.67945 | 2,999,255 | 4,275 | 556 | 273 | 30.40% |
| 1 | 1.0 | Off | 82.84% | 82.44% | 0.68264 | 0.69612 | 1,213,527 | 4,900 | 0 | 0 | — |
| 1 | 1.0 | On | 88.83% | 88.60% | 0.70037 | 0.71302 | 1,316,751 | 4,828 | 661 | 340 | 27.22% |
| 3 | 0.5 | On | 89.10% | 88.94% | 0.68437 | 0.69603 | 3,498,030 | 4,336 | 440 | 177 | 34.56% |
| 3 | 1.0 | Off | 90.95% | 90.10% | 0.63408 | 0.65380 | 1,525,703 | 5,574 | 0 | 0 | — |
| 3 | 1.0 | On | 86.07% | 85.08% | 0.66738 | 0.68258 | 1,505,967 | 5,321 | 510 | 198 | 33.93% |

Run `python -m experiments.train_icl --blocks N --epochs 5
--initialization ordinary --functional-retirement --bit-threshold 1.0 --no-inplace-embedding`
from the repository root. The [new runs](../../artifacts/step14-icl-retirement-inertia-NrbqNnms/) contain
the checkpoint and per-epoch telemetry for each depth.

## Higher publication and retirement readiness threshold

Both conditions use ordinary initialization, optimized functional
retirement, bit threshold 1.0, five MNIST epochs, and seed 42. The same
readiness threshold applies to both refinement and retirement.

| Blocks | Readiness threshold | Train accuracy | Val accuracy | Train count CE | Val count CE | Candidate flips | Refinements | Retirements |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0 | 88.15% | 88.10% | 0.77527 | 0.78483 | 1,344,442 | 4,072 | 887 |
| 0 | 2.0 | 85.12% | 85.22% | 0.82038 | 0.82996 | 1,380,099 | 2,597 | 148 |
| 1 | 1.0 | 88.83% | 88.60% | 0.70037 | 0.71302 | 1,316,751 | 4,828 | 661 |
| 1 | 2.0 | 88.71% | 88.62% | 0.72832 | 0.73775 | 1,412,804 | 2,990 | 61 |
| 3 | 1.0 | 86.07% | 85.08% | 0.66738 | 0.68258 | 1,505,967 | 5,321 | 510 |
| 3 | 2.0 | 84.76% | 84.76% | 0.76127 | 0.76576 | 1,600,248 | 2,896 | 29 |

Run the ICL trainer with `--functional-retirement --bit-threshold 1.0
--module-threshold 2.0 --no-inplace-embedding` at each depth. See the [new runs](../../artifacts/step14-icl-readiness-LlLg6ogH/)
for the per-epoch metrics and checkpoints.

## Unary row refinement

With `--row-refinement`, each non-embedding candidate owns an output's
incoming unary LUTs. A residual replacement changes one count coordinate
and uses its frozen downstream utility. A classifier replacement changes
one class count and uses exact count CE. Retired rows cast constant votes
balanced over the incoming LUTs, keeping the count domain fixed. The
classifier has ten row candidates versus 256 column candidates.
The embedding and CQLUTs learn directly under both conditions. All runs
used ordinary initialization, functional retirement, thresholds of 1.0,
seed 42, and five MNIST epochs.

| Blocks | Refinement unit | Train accuracy | Val accuracy | Train count CE | Val count CE | Embedding flips | Receiver flips | All refinements | All retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Column | 90.39% | 89.20% | 0.80196 | 0.82279 | 293,708 | 1,498 | 909 | 2 |
| 0 | Row | 89.94% | 88.80% | 0.79197 | 0.81524 | 348,105 | 1,580 | 174 | 0 |
| 1 | Column | 94.13% | 93.00% | 0.68660 | 0.70849 | 474,268 | 9,146 | 2,175 | 228 |
| 1 | Row | 92.56% | 91.78% | 0.66421 | 0.68398 | 607,613 | 9,998 | 3,472 | 426 |
| 3 | Column | 92.97% | 91.38% | 0.59694 | 0.63467 | 662,869 | 54,673 | 2,403 | 163 |
| 3 | Row | 92.91% | 91.94% | 0.67243 | 0.69755 | 674,623 | 26,135 | 6,058 | 1,063 |

Embedding and receiver flips are direct published updates in both variants.
The [new runs](../../artifacts/step14-icl-rows-vq3bMGMj/) include per-projection
counts and packed checkpoints.

## Row refinement with higher readiness

Both conditions use row refinement, in-place embedding and CQLUTs, ordinary initialization, functional
retirement, bit threshold 1.0, five MNIST epochs, and seed 42. The same
readiness threshold applies to both refinement and retirement.

| Blocks | Readiness threshold | Train accuracy | Val accuracy | Train count CE | Val count CE | Candidate unary flips | Refinements | Retirements |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0 | 89.94% | 88.80% | 0.79197 | 0.81524 | 4,449 | 174 | 0 |
| 0 | 2.0 | 89.02% | 87.92% | 0.86101 | 0.87553 | 4,892 | 134 | 0 |
| 1 | 1.0 | 92.56% | 91.78% | 0.66421 | 0.68398 | 230,965 | 3,472 | 426 |
| 1 | 2.0 | 92.27% | 91.48% | 0.70155 | 0.72284 | 239,128 | 1,426 | 99 |
| 3 | 1.0 | 92.91% | 91.94% | 0.67243 | 0.69755 | 676,841 | 6,058 | 1,063 |
| 3 | 2.0 | 90.71% | 90.02% | 0.72944 | 0.74898 | 758,857 | 1,937 | 300 |

Run the ICL trainer with `--functional-retirement --bit-threshold 1.0
--module-threshold 2.0 --row-refinement --inplace-embedding --inplace-receivers` at each depth. See the [new runs](../../artifacts/step14-icl-rows-readiness-f96Jnb6D/)
for the per-epoch metrics and checkpoints.

## Ordinary initialization for the in-place embedding

Ordinary initialization draws both bits of each embedding unary LUT
independently. The sparse baseline starts with about 10% input-dependent
LUTs. Both use direct embedding updates, paired CQLUT and unary column
refinement, functional retirement, bit and readiness thresholds of 1.0,
seed 42, and five MNIST epochs.

| Blocks | Embedding initialization | Train accuracy | Val accuracy | Train count CE | Val count CE | Embedding flips | Receiver flips | All refinements | All retirements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Sparse | 89.46% | 88.70% | 0.81271 | 0.83227 | 277,701 | 1,647 | 1,071 | 1 |
| 0 | Ordinary | 90.45% | 89.98% | 0.74881 | 0.76360 | 317,656 | 2,064 | 1,120 | 1 |
| 1 | Sparse | 94.77% | 93.76% | 0.67590 | 0.69877 | 450,798 | 8,426 | 2,715 | 304 |
| 1 | Ordinary | 86.02% | 85.18% | 0.68037 | 0.70223 | 445,065 | 9,924 | 2,711 | 205 |
| 3 | Sparse | 94.41% | 93.30% | 0.64597 | 0.66898 | 560,390 | 25,617 | 4,035 | 443 |
| 3 | Ordinary | 94.41% | 93.16% | 0.62618 | 0.65276 | 575,581 | 28,747 | 4,215 | 516 |

Embedding flips are direct published updates in both conditions.
Receiver flips are prospective in both conditions. The [new runs](../../artifacts/step14-icl-ordinary-embedding-yu27vOBG/) include per-projection
counts and packed checkpoints.

## Ordinary embedding initialization in UD-LCL

The new UD-LCL runs used `--embedding-initialization ordinary` and all
other UD-LCL defaults. The sparse comparator and the new runs share the
same model seeds, minibatch order, MNIST split, and five-epoch schedule.
ICL results from the previous experiment are included at matched residual
depth. Each model family uses its own learning configuration. UD-LCL's
depth includes the classifier bank.

| Residual blocks | Model and embedding | Train accuracy | Val accuracy | Train count CE | Val count CE | Published bits | UD-LCL bank widths |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | UD-LCL sparse | 95.72% | 93.96% | 0.63112 | 0.66608 | 478,936 | 134 |
| 0 | UD-LCL ordinary | 95.71% | 94.42% | 0.63185 | 0.66291 | 475,648 | 128 |
| 0 | ICL ordinary | 90.45% | 89.98% | 0.74881 | 0.76360 | 410,624 | — |
| 1 | UD-LCL sparse | 95.46% | 94.02% | 0.64042 | 0.67059 | 564,096 | 79 / 132 |
| 1 | UD-LCL ordinary | 94.58% | 93.48% | 0.65058 | 0.67414 | 573,400 | 89 / 130 |
| 1 | ICL ordinary | 86.02% | 85.18% | 0.68037 | 0.70223 | 547,840 | — |
| 3 | UD-LCL sparse | 95.23% | 94.64% | 0.61564 | 0.63297 | 625,272 | 29 / 39 / 63 / 130 |
| 3 | UD-LCL ordinary | 95.03% | 94.22% | 0.61778 | 0.63516 | 636,164 | 27 / 56 / 59 / 129 |
| 3 | ICL ordinary | 94.41% | 93.16% | 0.62618 | 0.65276 | 822,272 | — |

The [ordinary-embedding runs](../../artifacts/step14-udlcl-ordinary-embedding-W0m7yvZ9/) contain per-epoch metrics and
final executables. Reproduce each run with
`python -m experiments.train_unified_lcl --depth D --epochs 5
--embedding-initialization ordinary`, using depth 1, 2, or 4.

## Four blocks with the default learner

The four-block run used the same configuration as the three-block
default run, with sparse in-place embedding, paired CQLUT–unary
column refinement, functional retirement, and thresholds of 1.0.
It finished with 959,488 published bits, 4,773
refinements, and 539 retirements in
106 seconds of fitting.

| Epoch | Train accuracy | Val accuracy | Train count CE | Val count CE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 87.15% | 86.40% | 1.20086 | 1.20509 |
| 2 | 90.22% | 89.92% | 0.88333 | 0.89185 |
| 3 | 92.76% | 92.02% | 0.70047 | 0.71449 |
| 4 | 93.99% | 92.88% | 0.62980 | 0.66048 |
| 5 | 94.67% | 93.42% | 0.60817 | 0.63562 |

Run `python -m experiments.train_icl --blocks 4 --epochs 5` with a fresh
destination. The [four-block run](../../artifacts/step14-icl-four-blocks-KT7o46bU/blocks-4/)
contains the metrics and packed checkpoint.

## Grouped residual hidden paths

The published forward pass still applies ZoomNorm and two CQLUT–unary
projections per block. With `--grouped-residuals`, the first CQLUT
learns in place. Each residual candidate pairs an incoming unary row,
the hidden CQLUT, and the outgoing unary column. Functional retirement
neutralizes the outgoing column. The embedding trains directly and the
classifier uses paired refinement in both runs.

| Residual learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Residual refinements | Residual retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate projections | 94.41% | 93.30% | 0.64597 | 0.66898 | 2,781 | 439 |
| Grouped hidden paths | 93.59% | 92.50% | 0.53956 | 0.56657 | 1,343 | 57 |

Both runs use three blocks, five MNIST epochs, and seed 42. Counts
refer to the respective refinement units. To reproduce the grouped
variant, pass `--grouped-residuals` to the ICL runner. The [grouped run](../../artifacts/step14-icl-grouped-residuals-3u9ymXuz/blocks-3/)
contains epoch metrics and a packed checkpoint.


### One-block follow-up

The same comparison at one residual block used five MNIST epochs and
seed 42. Grouping improved epoch-five validation accuracy. Its best
validation count CE was 0.68742 at epoch four.

| Residual learning | Train accuracy | Val accuracy | Train count CE | Val count CE | Residual refinements | Residual retirements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate projections | 94.77% | 93.76% | 0.67590 | 0.69877 | 1,662 | 303 |
| Grouped hidden paths | 95.15% | 94.24% | 0.67296 | 0.69546 | 1,069 | 39 |

The [one-block run](../../artifacts/step14-icl-grouped-residuals-3u9ymXuz/blocks-1/) includes per-epoch metrics and its checkpoint.

Comparisons that switch the grouped classifier between paired refinement
and direct CQLUT updates are in [Step 14.1](step14-1-direct-bit-learning.md#direct-output-cqluts-with-unary-refinement).

## Synthetic finite-domain comparison

Each of three seeds (42, 43, and 44) trained on all 64 domain examples
for 300 full-batch updates. The five Boolean targets and two thermometer
probability tasks follow the [historical definitions](step12-6-effective-smoothness.md).
This measures fit on the complete observed domain. Default ICL has zero
residual blocks, while default UD-LCL has one residual bank plus the
classifier. The shallow UD-LCL control removes that residual bank.
Models keep their own learning settings and published sizes.

The per-seed outcome is the final number correct out of 64 for Boolean
tasks and probability RMSE for triangle and shifted sinusoid. Count CE
and published logical bits are averaged across seeds. First exact fit
records the first post-update 64/64 for each seed.

| Task | Model | Final per-seed outcome | Mean count CE | First exact update | Mean bits |
| --- | --- | --- | ---: | --- | ---: |
| majority | icl | 64 / 64 / 64 | 0.2827 | 36 / 26 / 23 | 8,192 |
| majority | udlcl | 64 / 64 / 64 | 0.0062 | 25 / 9 / 13 | 117,545 |
| majority | udlcl-shallow | 64 / 64 / 64 | 0.0164 | 9 / 9 / 12 | 91,401 |
| interval | icl | 61 / 53 / 61 | 0.3342 | 103 / 107 / 142 | 8,192 |
| interval | udlcl | 64 / 63 / 64 | 0.0105 | 40 / 41 / 45 | 105,600 |
| interval | udlcl-shallow | 64 / 64 / 55 | 0.1383 | 24 / 31 / 33 | 96,544 |
| parity | icl | 40 / 34 / 36 | 0.6873 | — / — / — | 8,192 |
| parity | udlcl | 37 / 32 / 49 | 0.6052 | — / — / — | 59,047 |
| parity | udlcl-shallow | 46 / 32 / 35 | 0.6681 | — / — / — | 28,980 |
| nonmonotonic | icl | 42 / 43 / 49 | 0.5290 | — / — / 208 | 8,192 |
| nonmonotonic | udlcl | 64 / 53 / 53 | 0.3426 | 235 / 157 / 188 | 107,001 |
| nonmonotonic | udlcl-shallow | 64 / 56 / 63 | 0.1582 | 97 / 299 / 78 | 29,512 |
| teacher | icl | 48 / 54 / 55 | 0.3596 | — / — / — | 8,192 |
| teacher | udlcl | 61 / 62 / 63 | 0.1054 | 73 / 120 / 127 | 74,963 |
| teacher | udlcl-shallow | 63 / 64 / 63 | 0.0998 | 46 / 60 / 55 | 31,640 |
| triangle | icl | 0.0410 / 0.0393 / 0.0437 | 0.5004 | — | 12,800 |
| triangle | udlcl | 0.1030 / 0.1032 / 0.1087 | 0.5280 | — | 47,804 |
| triangle | udlcl-shallow | 0.0359 / 0.0361 / 0.0363 | 0.4983 | — | 27,381 |
| sinusoid | icl | 0.0484 / 0.0559 / 0.0453 | 0.4055 | — | 12,800 |
| sinusoid | udlcl | 0.0751 / 0.0602 / 0.0798 | 0.4100 | — | 48,964 |
| sinusoid | udlcl-shallow | 0.0408 / 0.0404 / 0.0406 | 0.3980 | — | 46,711 |

All final affine and packed scores matched. Run
`python -m experiments.step14_synthetic --seed 42 --destination PATH`
and repeat for seeds 43 and 44. The [local results](../../artifacts/step14-synthetic-W1JpCz4O/)
contain metrics for every update.
