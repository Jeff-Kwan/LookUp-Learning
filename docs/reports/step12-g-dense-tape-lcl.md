# Step 12.g — Dense Tape LCL

## Architecture

Dense Tape LCL (DT-LCL) gives the constructive classifier and every later block
direct access to earlier Boolean features. The trainable sparse Unary–Count
embedding and its 16-entry count-quantized LUTs (CQLUTs) write the first 256 tape
bits. Each subsequent tape block reads the full prefix and appends 64 bits. Its
first Unary–Count/CQLUT pair produces one hidden bit per published module. Its
second pair aggregates those hidden bits into 64 count channels and reads the
counts through 64 trainable CQLUTs. The first pair uses the input prefix length as
its count mass. The second uses the bank's current published width. An empty
bank has zero counts and its export readers use address 0.

For positive mass \(M\), a CQLUT with \(K\) entries reads address
\(\operatorname{clip}(\lfloor Ks/M\rfloor,0,K-1)\).
The 16-entry tables start at midpoint thresholds, with the tie emitting one.
The final bank consumes the whole tape and sums unary class votes directly into
integer scores. Depth counts the classifier, so depths 1, 2, and 4 expose 256,
320, and 448 bits to the classifier. The objective is the existing count
cross-entropy with class probabilities \((o_c+1)/(\sum_j o_j+C)\).

## Learning rule

Both embedding and tape blocks use exact directional credit at a reader.
For a Boolean wish \(q\), the oriented one-count gains are

\[
G^+=q[H(s+1)-H(s)],\qquad
G^-=q[H(s)-H(s-1)].
\]

CQLUT probes clip at the endpoints. An addressed unary entry receives \(G^+\)
when it is zero and \(-G^-\) when it is one. An addressed reader table entry
receives \(q(1-2T[m])\). The batched calculation uses raw-count addresses,
per-address first and second moments, visit-normalized RMS, and the additive
inertia threshold \(K_{\mathrm{bit}}=0.5\).

The local wish for forcing input bit \(x\) to one instead of zero is obtained
from two matrix products. With \(W=U(1)-U(0)\),
\(\bar G=(G^++G^-)/2\), and \(\widetilde G=(G^+-G^-)/2\), it is

\[
q_x=\bar G W+(1-2x)\odot(\widetilde G |W|).
\]

The tape splits backward credit into the prefix and appended features. It adds
the block's upstream wishes to the prefix's direct wishes per example before
any RMS normalization. The classifier's hidden wishes still come from exact
terminal count-loss interventions. Across downstream consumers, summing local
wishes approximates the joint change in loss.

Admission and retirement recompute exports at width \(w+1\) and \(w-1\).
Refinement replaces its reference's votes at width \(w\). Each prospective
module develops independently against its own working counts and mass.
Reference-conditioned reductions group examples by candidate and reference
hidden addresses, then apply the appropriate directional moments. Only published
modules carry upstream credit. All updates use the same minibatch snapshot.

The banks reuse signed additive module readiness with retention 0.99 and
threshold 1.0, reference–candidate refinement, retirement and recycling, and
the existing reflected renewal rule. The unclamped ratio of published bank bits
to the per-bank budget is subtracted at admission and added at retirement.
Same-width refinement has no occupancy offset.

## Verification

Scalar checks cover all four unary functions, direction-dependent input wishes,
parameter flips and addressed evidence moments, and admission, retirement and
refinement for published widths 0, 1, 3, and 17. A scalar tape backward check
forces input bits on each local stage and independently reconstructs the prefix
wishes. The forward tape and integer scores match the packed executable in
these checks and on a validation sample at every epoch.

Training caches affine coefficients and absolute coefficients, writes to one
preallocated tape, and reuses a single prefix wish buffer. Structural gains and
candidate head moments are calculated with matrix products over examples and
gate addresses. The receiver backward and moment calculations require no
example-by-input-by-receiver tensor. The terminal classifier retains its
existing exact loss calculation for each candidate's class-vote context.

## MNIST setup

The runs used the same corrected Step 12.f split and settings for comparison.
Each started with empty published banks and 64 prospective modules per bank,
used seed 42, batch size 512, and ran five epochs on the 55,000/5,000 binarized
MNIST split. The three runs shared the machine, with one BLAS thread per run.
The budget was 500,000 logical LUT bits per bank and applied to
published modules. Reported total logical bits also include the fixed-width
embedding and export tables and exclude prospective state and metadata.

```sh
for depth in 1 2 4; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_tape_lcl \
    --depth "$depth" --epochs 5 --budget 500000 --destination artifacts/dense-tape-example
done
```

The [output inventory](../../experiments/results/step12g/README.md) lists the local telemetry and packed model filenames.

## Five-epoch results

| Depth | Train accuracy | Validation accuracy | Train CE | Validation CE | Published widths | Published bank bits | Total logical bits | Training wall | Total CPU |
| ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | 90.38% | 89.76% | 0.98694 | 0.99895 | [75] | [41,100] | 446,604 | 77.8 s | 60.4 s |
| 2 | 89.93% | 89.10% | 0.95010 | 0.96431 | [0, 81] | [0, 54,756] | 461,284 | 90.1 s | 73.7 s |
| 4 | 90.37% | 89.04% | 0.97225 | 0.98822 | [0, 0, 0, 75] | [0, 0, 0, 69,900] | 478,476 | 115.3 s | 96.6 s |

Training wall time excludes evaluation and export. Total CPU includes
evaluation and the packed check. Widths and sizes are in tape order with the
classifier last. Packed tape bits and class scores from the final executables
matched affine execution on all 5,000 validation examples.

![Train and validation accuracy and count cross-entropy at all three depths](figures/step12g-mnist.png)

Training and validation improved through epoch five at each depth. Depth 1
finished with the highest validation accuracy, while depth 2 had the lowest
validation count CE. The train–validation accuracy gaps were 0.62, 0.83, and
1.33 percentage points.

| Depth | UD-LCL validation accuracy | DT-LCL difference | UD-LCL validation CE | DT-LCL difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 90.78% | −1.02 pp | 0.84207 | +0.15688 |
| 2 | 89.58% | −0.48 pp | 0.85339 | +0.11092 |
| 4 | 91.62% | −2.58 pp | 0.81319 | +0.17503 |

The [corrected UD-LCL runs](step12-f-unified-deep-lcl.md#corrected-mnist-results)
grew every residual bank. DT-LCL published fewer classifier modules at every
depth and no intermediate modules. Depth 1 is the closest comparison for the
credit rule because both depth-1 models use the same embedding and classifier
architecture. Its DT-LCL embedding made 63,024 mixer edits, compared with
454,400 in UD-LCL. DT-LCL's depth-1 training wall time was 77.8 s versus
52.2 s in UD-LCL. At depth 4 it was 115.3 s versus 126.2 s, with all three
intermediate tape banks empty. The runtimes characterize the executables that
grew in these runs.

## Where the credit went

| Depth | Bank | Commits | Retirements | Refinements | Mixer flips | Receiver LUT flips | Outgoing flips | Export LUT flips |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Classifier | 87 | 12 | 183 | 16,060 | 600 | 5,295 | — |
| 2 | Block 1 | 0 | 0 | 0 | 13,543 | 1,890 | 105,125 | 0 |
| 2 | Classifier | 87 | 6 | 195 | 14,802 | 474 | 4,844 | — |
| 4 | Block 1 | 0 | 0 | 0 | 13,786 | 1,875 | 103,143 | 0 |
| 4 | Block 2 | 0 | 0 | 0 | 12,668 | 1,538 | 97,752 | 0 |
| 4 | Block 3 | 0 | 0 | 0 | 11,081 | 1,366 | 91,919 | 0 |
| 4 | Classifier | 83 | 8 | 149 | 13,797 | 492 | 5,971 | — |

The bank families count prospective flips, including repeated flips to the same
entry, while the export LUT column counts changes to the always-present readers.
Embedding mixer and reader flips respectively were 63,024 and 358 at depth 1,
62,273 and 397 at depth 2, and 60,129 and 316 at depth 4. Every structurally
retired module entered the recycle pool. Classifier width rose from 45, 46,
and 34 at epoch one to 75, 81, and 75 at epoch five. The four intermediate bank
widths stayed at zero throughout training.

| Depth | Bank | Nonzero exported wishes | Nonzero published count gains at export | Nonzero prospective mixer evidence | Nonzero prospective receiver evidence | Nonzero prospective outgoing evidence |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Classifier | — | — | 48.34% | 12.62% | 92.49% |
| 2 | Block 1 | 41.18% | 0.00% | 18.51% | 10.12% | 63.00% |
| 2 | Classifier | — | — | 46.30% | 11.80% | 92.04% |
| 4 | Block 1 | 33.80% | 0.00% | 20.34% | 10.48% | 64.27% |
| 4 | Block 2 | 33.66% | 0.00% | 17.40% | 9.67% | 62.30% |
| 4 | Block 3 | 34.30% | 0.00% | 14.96% | 9.19% | 60.66% |
| 4 | Classifier | — | — | 42.62% | 11.40% | 89.76% |

Wish and count-gain coverage count per-example signals. Prospective evidence
coverage counts nonzero normalized updates over all entries in surviving
prospective modules, including entries unvisited on the minibatch. All
fractions pool their denominators across five epochs. The embedding's
directional coverage was 0.23%, 0.20%, and 0.22%. The classifier's published
receiver coverage was 2.16%, 2.42%, and 2.11%, measured across both directions.
The budget charged zero occupancy to the unpublished banks.

The direct classifier path supplied wishes to the appended slots even while
the tape blocks were empty. Working banks at width one supplied nonzero
evidence and drove substantial prospective development. The candidates
never accumulated enough admission readiness to publish. At width zero the
export has no published count transitions. A first admission changes the
reader's local mass from zero to one, and its outgoing votes choose between
entries 0 and 15 for each export. One module's hidden bit can select only two
possible export patterns. The measurements establish an admission bottleneck
in this setup, with the relative effects of initial width, credit sparsity,
and the readiness rule still unresolved.

No export table flipped and the appended features stayed constant. Shuffling
each appended slice across the validation examples preserved the scores and
metrics. Thus the extra tape capacity supplied no input-dependent features on
this seed. The depth comparison changes the classifier's input width as well as
the potential number of consumers, and there is one seed per condition.

### Archived telemetry fields

In the archived CountQuant JSON, read `receiving_flips` and
`prospective_receiving` as outgoing LUT telemetry, and `outgoing_flips` and
`prospective_outgoing` as receiver LUT telemetry. The tables above apply
that correction. The BinaryVote archive and the current runner use the
field names as written.

## Classifier restricted to intermediate outputs

The `--head-exports-only` variant gives the final classifier the concatenated
intermediate outputs and removes its direct connection to the 256-bit
embedding. Intermediate blocks still read the entire preceding tape. The
classifier therefore has 64 input bits at depth 2 and 192 at depth 4. The
variant requires at least one intermediate block. The five-epoch runs kept the
same split, seed, batch size, optimizer, budget and empty-bank initialization
as the full-tape runs.

| Depth | Train accuracy | Validation accuracy | Train CE | Validation CE | Full-tape validation accuracy | Published widths | Logical bits | Training wall |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 2 | 9.87% | 9.88% | 2.30259 | 2.30259 | 89.10% | [0, 0] | 406,528 | 60.3 s |
| 4 | 9.87% | 9.88% | 2.30259 | 2.30259 | 89.04% | [0, 0, 0, 0] | 408,576 | 76.4 s |

Both models emitted uniform class probabilities at every epoch. The classifier
received the same all-zero feature vector for every image. Its prospective
modules made 4,640 bit flips at depth 2 and 5,805 at depth 4, with zero
publications. An empty classifier supplied zero export wishes. All
intermediate banks and the embedding recorded zero bit flips, so the classifier
continued to receive a constant input. Across the full training split, the
best nonuniform constant vote pattern for a single prospective classifier
module would increase mean count cross-entropy by 0.01133 from uniform.
Individual minibatches could favor nonuniform patterns.

The direct embedding path enabled the full-tape classifier to learn from empty
under these settings. With the path removed, the same initialization and local
credit rule left the classifier and intermediate banks waiting for each other.
These runs measure that cold-start dependency over five epochs. Final packed
and affine scores matched across the validation split.

### Start each intermediate bank with one published module

With `--head-exports-only --seed-intermediate`, each intermediate bank starts
with one independently drawn ordinary module. The classifier starts empty.
The five-epoch runs match the preceding exports-only runs in data, budget and
optimizer. On validation, the classifier initially saw two distinct input
patterns at depth 2 and five at depth 4.

| Depth | Train accuracy | Validation accuracy | Train CE | Validation CE | Final widths | Logical bits | Training wall |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 2 | 34.77% | 32.92% | 1.73925 | 1.76760 | [9, 68] | 423,584 | 72.6 s |
| 4 | 46.36% | 46.14% | 1.56431 | 1.57968 | [5, 17, 10, 58] | 458,664 | 101.3 s |

The classifiers published modules in epoch one. Every intermediate block
received nonzero export wishes and published additional modules. The depth-2
block added nine and retired one. The depth-4 blocks added four, sixteen, and
nine with zero retirements. Depth 4 improved over depth 2 on this seed. Both
still had higher train and validation loss than the full-tape runs at epoch
five. Packed and affine scores matched across the full validation split.

## Full tape with one initial published module per intermediate bank

The same `--seed-intermediate` initialization was tested with the classifier
reading the entire tape for five epochs. The embedding, reader tables and
prospective modules were identical to the unseeded full-tape initialization.

| Depth | Start | Train accuracy | Validation accuracy | Train CE | Validation CE | Final widths |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 2 | Empty | 89.93% | 89.10% | 0.95010 | 0.96431 | [0, 81] |
| 2 | Seeded | 84.58% | 83.70% | 1.03235 | 1.04776 | [1, 75] |
| 4 | Empty | 90.37% | 89.04% | 0.97225 | 0.98822 | [0, 0, 0, 75] |
| 4 | Seeded | 81.95% | 81.32% | 0.96674 | 0.98081 | [2, 1, 1, 77] |

Validation accuracy fell by 5.40 and 7.72 percentage points at depths 2
and 4 on this seed. Depth 4 had slightly lower count CE on both splits
despite the lower accuracy. Intermediate widths stayed at their seeded
values except for the first depth-4 block, which grew from one to two.

## BinaryVote in the embedding and all tape banks

The archived `--binary-vote` variant used strict majority for the embedding, each
module receiver, and intermediate exports. Each active unary connection
casts one vote for zero or one. If the one count is \(A\) and the fan-in or
published width is \(M\), the zero count is \(B=M-A\). The forward output
is \(\mathbf 1[A>B]\), with zero for ties and zero mass.

Backward credit differentiates \(A/(A+B)\) without pseudocounts. Flipping an
addressed unary bit transfers one vote between the two sides, so the
sensitivity to a positive transfer is \(q/M\) for nonempty mass and zero
at empty mass. The same gain applies to prospective development at each
candidate's working width. Structural readiness still evaluates the exact
Boolean change from admission, retirement, or refinement. The terminal
classifier still uses count-normalized cross-entropy on its integer scores.

The five-epoch runs used the full tape, empty published banks, a 500,000-bit
budget per bank, and the baseline data and accumulator settings. The
initial unary LUT bits matched the baselines at every depth. BinaryVote
has no trainable activation tables, so the logical budget counts the
remaining unary tables in each published bank.

| Depth | Activation | Train accuracy | Validation accuracy | Train CE | Validation CE | Final widths |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | CQLUT | 90.38% | 89.76% | 0.98694 | 0.99895 | [75] |
| 1 | BinaryVote | 15.88% | 15.72% | 2.20515 | 2.20809 | [27] |
| 2 | CQLUT | 89.93% | 89.10% | 0.95010 | 0.96431 | [0, 81] |
| 2 | BinaryVote | 19.81% | 19.58% | 2.04569 | 2.04143 | [43, 16] |
| 4 | CQLUT | 90.37% | 89.04% | 0.97225 | 0.98822 | [0, 0, 0, 75] |
| 4 | BinaryVote | 11.24% | 11.24% | 2.30295 | 2.30297 | [43, 21, 54, 28] |

BinaryVote grew every intermediate bank from empty. At epoch five, only
4, 1, and 0 of the 256 embedding bits varied across validation images for
depths 1, 2, and 4, respectively. The final classifiers produced 7, 2, and 1
distinct class-score vectors. At depth 4 every appended bit was also
constant, and every validation image was classified as digit 1. These
single-seed runs changed both the forward activation and the backward rule.
Packed and affine tapes and scores matched on the full validation split.

## CQLUT with UD-LCL smoothed credit

The `--smooth-credit` variant keeps the CQLUT forward pass and terminal
count cross-entropy. It uses the UD-LCL centered difference at a radius
of 1% of local count mass for mixer credit. Nonempty exports also use
UD-LCL's first-order count and mass gains for structural credit. Empty
exports evaluate the first admission exactly because their count and mass
derivatives are undefined. Depths 1, 2, and 4 used the full tape and the same
five-epoch budget, data, seed, and empty initialization as the original
CQLUT runs.

| Depth | Credit | Train accuracy | Validation accuracy | Train CE | Validation CE | Final widths |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | Exact | 90.38% | 89.76% | 0.98694 | 0.99895 | [75] |
| 1 | Smoothed | 91.43% | 90.78% | 0.82749 | 0.84207 | [104] |
| 2 | Exact | 89.93% | 89.10% | 0.95010 | 0.96431 | [0, 81] |
| 2 | Smoothed | 93.15% | 91.90% | 0.80657 | 0.82558 | [1, 103] |
| 4 | Exact | 90.37% | 89.04% | 0.97225 | 0.98822 | [0, 0, 0, 75] |
| 4 | Smoothed | 84.01% | 83.14% | 0.85182 | 0.86527 | [30, 1, 1, 107] |

Smoothed credit reduced count CE on both splits at all depths. Validation
accuracy rose at depths 1 and 2 and fell at depth 4. Every intermediate
bank published modules. At depth 4, the first bank grew to 30 modules
and the later two ended at one each.

## ZoomNorm before tape readers

`--zoom-readers` adds ZoomNorm before the embedding and intermediate export
readers. Each example's count range determines the mass used by its reader.
The CQLUTs inside the constructive banks still use mixer fan-in. The tape
stores the resulting Boolean features in the same append-only layout.

This variant uses smoothed reader credit and propagates both count and mass
sensitivities through ZoomNorm. The original mass has zero task utility.
An empty export is a uniform vector, so ZoomNorm maps it to count 1 and
mass 2. Its initially midpoint LUT emits one, and the tied-extrema rule
provides a count sensitivity for evaluating first admissions.

The depth-2 and depth-4 runs use five MNIST epochs, seed 42, 64 prospective
modules per bank, and the full tape with initially empty published banks.
The plain CQLUT controls use the same settings and smoothed credit. Both
use the current zero-penalty learner. The earlier CQLUT runs above used a
500,000-bit per-bank budget.

| Depth | Reader configuration | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Final widths |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 2 | CQLUT, historical budgeted run | 93.15% | 91.90% | 0.80657 | 0.82558 | [1, 103] |
| 2 | CQLUT, current control | 88.32% | 87.40% | 0.85212 | 0.87039 | [1, 101] |
| 2 | ZoomNorm + CQLUT | 94.04% | 92.86% | 0.77646 | 0.79462 | [1, 104] |
| 4 | CQLUT, historical budgeted run | 84.01% | 83.14% | 0.85182 | 0.86527 | [30, 1, 1, 107] |
| 4 | CQLUT, current control | 88.77% | 87.86% | 0.87761 | 0.90056 | [32, 1, 1, 102] |
| 4 | ZoomNorm + CQLUT | 93.88% | 93.12% | 0.85581 | 0.87254 | [1, 1, 1, 93] |

Relative to the matched controls, ZoomNorm improved validation accuracy by
5.46 points at depth 2 and 5.26 points at depth 4. At depth 4, each
intermediate bank finished with one published module. These single-seed
runs measure whole-model performance and bank width.
