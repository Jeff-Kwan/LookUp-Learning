# Step 5.5 — Consolidation and MNIST migration

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

## A. Implementation consolidation

The active learner consists of packed Boolean execution, packed consensus,
popcount evidence, and one simultaneous integer-inertia update. Setting
`H = 1` gives immediate fitting through the same optimizer. It isolates the role
of accumulating evidence across minibatches. Robust one-vs-all carries the
Step 5 supervision rule into MNIST. Its comparison with direct multiclass
credit tests whether class-relative supervision helps when every example has
one positive class and nine negative classes.

The active package no longer carries tree intervention and inverse-target
learners, per-example signed DAG credit, joint enumeration and relational
inference, bounded parameter oracles, guarded updates, layer-wise learning,
replica architectures, hierarchical majority readouts, or the Step 2–5
experiment runners. The small Boolean examples, scalar execution and
independent reference tests remain available. The MNIST entry points call the
same library used by the validation suite.

| Active Python files | Steps 1–5 checkpoint | Consolidated |
| --- | ---: | ---: |
| Library | 15 files, 2,019 lines | 13 files, about 1,470 lines |
| Experiment drivers | 15 files, 4,329 lines | 3 files, about 300 lines |
| Tests | 23 files, 2,266 lines | 12 files, about 1,050 lines |

Across the three directories, the Python source count fell from about
8,600 to 2,800 lines. The counts include comments and blank lines.

The local Git tag `step05-research` points to
`1279131272901c59b01a8cd9995991cce856352e`, a checkpoint of the earlier source,
tests, reports, and result files. The [historical checkout instructions](README.md#historical-checkout)
recover the earlier runners. Saved outputs are indexed under
[experiment results](../../experiments/results/README.md).

## B. Learning algorithm

Each cell evaluates an eight-bit truth table using three fixed routed
signals. A signal is a Python integer whose bit `j` belongs to example `j`.
For each minibatch, the system freezes one executable program, computes one
packed trace, counts the vote bits in each class population, and generates
direct output wishes. A class score is the integer count of votes set to
one. Prediction chooses the smallest class index among those with the
maximum score, and evaluation counts the ties.

The primary objective charges the integer deficit
`max(0, M + max_rival_score − correct_score)`. The output credit of a vote is the
loss at zero minus the loss at one, with every other vote held fixed. It is
zero or has magnitude one. The class scores supply the counterfactuals with
unit count adjustments. The competitor maximum excludes the relevant class
when needed, so tied competitors are handled exactly. Robust one-vs-all
sums deficits `max(0, M − agreements)` in agreement counts with the class targets.

Consensus carries two masks per signal backward. A consumer requests a
source value only on examples where changing that source can satisfy the
consumer's request. It flips all of a repeated source's occupied slots
together and removes examples with conflicting requests from downstream
consumers. A table entry then receives `g = wants_one − wants_zero` among examples matching its three-bit input pattern.
For current bit `b` and pressure `a`, the update uses
`a′ = max(0, a + (1 − 2b)g)`. If `a′ ≥ H`, the bit flips and its pressure
resets. All entries process the same frozen trace, and flips are installed
together. Pressure persists across minibatches. The one-epoch loop makes
unconditional updates and processes the final short batch. Model files
store executable tables, routes, input encoding and class layout for
inference.

## C. Correctness verification

The active suite keeps the scalar and packed LUT checks, arbitrary DAG
routing, repeated source slots, masking, Hamming loss and local fitting.
The packed consensus and popcount evidence tests also compare against a row
reference with fan-out, reconvergence and multiple outputs. The integer
optimizer checks immediate-fit equivalence and simultaneous changes. The
replay fixture was recorded from an interconnected Step 5 run with nine
votes per class, a partial observation mask, robust margin 7, and `H = 32`.
At each of 12 updates and at initialization the consolidated path is checked
against the earlier objective value and a SHA-256 digest of every table and
pressure. The observed objective goes from 1,900 to 1,779 integer units.
The direct multiclass tests exhaustively force individual votes in small
two- and three-class populations at every applicable test margin, including
rival ties and masked rows. Existing Step 5 one-vs-all target bits outside
the observation mask can be cleared by the new code. The observed
preferences, executable bits, and pressure trajectory are identical in
the replay. The 61 active tests passed on CPython 3.12 and 3.14, and
all 122 tests passed when run from the historical Git archive. The
principal sweep and width probe were repeated after removing obsolete
operation counters. All non-timing fields and the selected executable
matched exactly.

## D. MNIST setup

The canonical 60,000 training images supply the train and validation splits.
The official 10,000-image split is reserved for a frozen selection. Each
28-by-28 image is encoded in row-major order as 784 Boolean signals using
`pixel >= 128`. There is no trainable input transform. For each training
configuration, 55,000 images are used once in a seeded shuffled order.
There are 107 batches of 512 and one batch of 216. Validation uses a fixed,
stratified set of 5,000 and the same held-out rows at each checkpoint.
The common checkpoints follow updates 0, 27, 54, 81 and 108. The final
training accuracy is evaluated in a separate pass. [Canonical MNIST files](https://github.com/cvdfoundation/mnist)

Each trainable LUT has three distinct fixed input slots drawn from the
previous layer in these runs. Tables are independently initialized
uniformly from 0 through 255. The main configuration has two 512-cell
hidden layers and ten 128-vote populations, for 2,304 LUTs and 18,432
executable parameter bits. Weak inertia uses `H = 32` on all 108 batches.
The paired immediate-fit arm uses `H = 1`. Direct multiclass uses margin 32.
The robust one-vs-all arm uses margin 96. Routing, table initialization,
and data-order seeds are shared across the principal conditions.

The stratification uses seed 42 and allocates validation quotas by largest
remainder. It gives per-class validation counts
`[494, 562, 496, 511, 487, 452, 493, 522, 487, 496]` in digit order.
The training order uses seed 4201 and the principal model uses seed 42
for both route construction and uniform table draws. Each gzip is
checked against a pinned SHA-256 digest before IDX headers and row counts
are checked. The cache retains the source grayscale data.
The archived dataset loader and digests are in `lrp/mnist.py`.

The complete train and validation partitions are disjoint. A fixed
class-1 classifier, chosen by training frequency, gives 11.236% training
accuracy and 11.24% validation accuracy. The initial shared random network
is the untrained baseline for the principal comparisons.

| Hidden widths | Active / available LUTs | Disconnected pixels | Routing indices | Fixed-width routing bits | Multiclass weak model JSON |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512, 512 | 2,304 / 2,304 | 0 | 6,912 | 82,944 | 51,814 bytes |
| 1,024, 1,024 | 3,328 / 3,328 | 0 | 9,984 | 129,792 | 71,159 bytes |

The routing estimate uses one absolute-index width per wire, sized for
the entire signal address range. Executable parameter counts cover the
eight table bits per LUT. Structural activity measures a path through the
wiring to an output. Constant and duplicate traces help characterize how
much of that wiring participates on actual examples.

## E. Preliminary learning results

Each sanity run used 1,025 training images and three batches of 512,
512 and 1. Both objectives accumulated pressure and flipped table bits,
including on the one-example tail. Each run saved its executable and the
reloaded models reproduced their validation scores. These were pipeline
checks.

| Configuration, seed 42 | LUTs | Parameter bits | Initial validation | Final train | Final validation | Training CPU | Training wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512×512, multiclass, H=32 | 2,304 | 18,432 | 9.00% | 19.01% | 18.98% | 17.64 s | 26.94 s |
| 512×512, multiclass, H=1 | 2,304 | 18,432 | 9.00% | 13.82% | 13.78% | 17.59 s | 25.77 s |
| 512×512, one-vs-all, H=32 | 2,304 | 18,432 | 9.00% | 11.72% | 11.60% | 17.33 s | 25.33 s |
| 1,024×1,024, multiclass, H=32 | 3,328 | 26,624 | 12.26% | 25.57% | 25.62% | 20.79 s | 21.24 s |

Training wall time sums the elapsed update windows, including diagnostics.
The three principal settings ran concurrently and the width probe ran
alone. Principal sweep (archive path `experiments/results/step05_5-mnist.json`) ·
Width probe (archive path `experiments/results/step05_5-mnist-width.json`)

| Validation accuracy | Init | Update 27 | Update 54 | Update 81 | Update 108 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512×512 multiclass H=32 | 9.00% | 14.86% | 11.78% | 12.82% | 18.98% |
| 512×512 multiclass H=1 | 9.00% | 12.58% | 10.18% | 9.26% | 13.78% |
| 512×512 one-vs-all H=32 | 9.00% | 8.76% | 17.96% | 9.04% | 11.60% |
| 1,024×1,024 multiclass H=32 | 12.26% | 14.06% | 25.76% | 27.96% | 25.62% |

Accuracy fluctuated throughout the epoch. The seed-42 one-vs-all run
peaked at halfway, and the wider multiclass run peaked at three quarters.
The endpoint is the trained model used for all comparisons. The wider
probe gains 6.64 percentage points in final validation accuracy over the
seed-42 512×512 weak model and begins 3.26 points higher.

| 512×512 final validation | Seed 42 | Seed 43 | Seed 44 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Multiclass H=32 | 18.98% | 16.22% | 16.52% | 17.24% |
| Multiclass H=1 | 13.78% | 14.26% | 10.02% | 12.69% |
| One-vs-all H=32 | 11.60% | 10.24% | 16.02% | 12.62% |

Multiclass with weak inertia finished first in each pair of starts. The
seed-44 gap over one-vs-all was only 0.50 percentage points. These are
three circuit seeds on one fixed split and training order.
Paired repeats (archive path `experiments/results/step05_5-mnist-repeats.json`)

The official test was opened after freezing the final 512×512 configuration
with the highest seed-42 validation accuracy. The saved multiclass H=32
model reproduced every recorded validation statistic on reload. Its official
test accuracy was **18.67%** (1,867 of 10,000), with a 12.30% tie rate. The
width probe and paired repetitions were outside the selection pool.
Frozen selection (archive path `experiments/results/step05_5-official-selection.json`) ·
Saved executable (archive path `experiments/results/step05_5-selected-model.json`) ·
Official test metrics (archive path `experiments/results/step05_5-mnist-official-test.json`)

## F. Learning diagnostics

| Seed-42 condition | Mean flips per batch | Flips reversing an earlier flip | Entries ever flipped | Mean absolute entry evidence | Pressure-only batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512×512 multiclass H=32 | 1,087 | 86.49% | 86.06% | 9.04 | 0 |
| 512×512 multiclass H=1 | 2,895 | 94.60% | 91.66% | 8.98 | 0 |
| 512×512 one-vs-all H=32 | 1,555 | 90.52% | 86.41% | 22.39 | 0 |
| 1,024×1,024 multiclass H=32 | 1,386 | 85.69% | 80.44% | 7.79 | 0 |

A reversal is any flip of a bit already flipped earlier in the epoch.
A pressure-only batch changes accumulator values with zero executable
flips. The 512×512 multiclass weak arm carried positive pressure on an
average of 7,925 entries after each update. Its batches had 62% fewer flips
than immediate fitting and retained substantial turnover.

Mean values over the 108 pre-update batch traces for 512×512 multiclass
H=32 show broad cell coverage alongside sparse evidence at individual
entries.

| Layer | Cells with credit | Entries with nonzero evidence | Visited input patterns | Constant signals | Duplicate signals beyond the first of each value | Fraction of ones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hidden 1 | 98.06% | 42.90% | 52.26% | 142 of 512 | 147 of 512 | 49.9% |
| Hidden 2 | 99.98% | 45.50% | 53.94% | 127 of 512 | 136 of 512 | 50.1% |
| Output | 100% | 41.84% | 57.38% | 307 of 1,280 | 369 of 1,280 | 66.7% |

A cell counts as informed if it has a nonempty preference on any row.
Pattern coverage measures occupied input assignments among the eight
available per cell. Constants contribute duplicate traces when several
cells agree. These statistics describe per-batch signals. An intervention
would be needed to measure downstream functional influence directly.
Immediate fitting averaged 207 and 210 constant signals in its two
hidden layers, compared with 142 and 127 with weak inertia.

| Seed-42 final validation | Mean correct score | Mean strongest rival score | Mean correct − rival | Top-score ties | Most frequent prediction |
| --- | ---: | ---: | ---: | ---: | --- |
| 512×512 multiclass H=32 | 88.49 | 100.90 | −12.41 | 12.14% | Digit 3 on 2,205 of 5,000 |
| 512×512 multiclass H=1 | 100.44 | 115.56 | −15.12 | 9.20% | Digit 1 on 4,290 of 5,000 |
| 512×512 one-vs-all H=32 | 31.55 | 40.75 | −9.20 | 10.18% | Digit 9 on 3,249 of 5,000 |
| 1,024×1,024 multiclass H=32 | 91.19 | 108.32 | −17.13 | 9.96% | Digit 8 on 2,703 of 5,000 |

The seed-42 512×512 multiclass weak run increased accuracy from 9.00% to
18.98% while its mean optimized loss increased from 39.70 to 44.41. Accuracy
depends on the sign and ties of the class margins. The deficit also
depends on the size of incorrect margins. Its prediction concentration
remained substantial, with digits 1, 2, 7 and 8 absent from final
validation predictions. One-vs-all lowered its own mean loss from 304.24
to 85.30, and its output votes averaged 25.0% ones during training versus
66.7% for direct multiclass H=32. At update 81 it predicted digit 5 for
every validation image with zero prediction ties. The aggregate output
suppression and concentration are consistent with the one-positive,
nine-negative imbalance. A causal test of the imbalance would require
another controlled comparison. The raw objective losses have different
scales. Per-class prediction counts, confusion matrices, score and margin
histograms, and each checkpoint's optimized loss are in the
principal sweep (archive path `experiments/results/step05_5-mnist.json`).

## G. Computational performance

The runs used CPython 3.14.7 and NumPy 2.5.3 on Linux x86-64 with an AMD
EPYC 7B13, four visible logical CPUs, and a 13.6 GiB memory limit. The
principal sweep packed the stratified data once and forked three workers.
The batches were immutable and available through copy-on-write memory.
Platforms with spawn pass one packed copy to each worker at initialization.
Each condition owns its tables and pressure. A failed condition raises
its name in the parent process. The tiny serial-vs-process test checks
equality of all result fields except timings.

The seed-42 principal sweep took 30.14 s elapsed after data preparation,
60.19 s summed worker CPU, and 52.56 s summed training CPU. Data loading,
split construction, shuffle and shared packing took 0.58 s CPU and 0.52 s
wall. Summed CPU includes concurrent work in several processes. The
multiprocess wall measurement is from the sweep, and there is no matched
serial full-sweep speed measurement. The width probe used a single process.

| Seed-42 condition | Examples/s during updates | Forward CPU | Scores and direct credit | Consensus | Entry evidence | Optimizer | Diagnostics | Evaluation CPU / wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512×512 multiclass H=32 | 2,042 | 1.15 s | 0.65 s | 9.15 s | 2.02 s | 2.27 s | 2.25 s | 2.37 / 3.14 s |
| 512×512 multiclass H=1 | 2,134 | 1.13 s | 0.63 s | 8.91 s | 1.96 s | 2.58 s | 2.22 s | 2.56 / 3.42 s |
| 512×512 one-vs-all H=32 | 2,171 | 1.12 s | 0.47 s | 8.81 s | 2.00 s | 2.48 s | 2.29 s | 2.62 / 3.33 s |
| 1,024×1,024 multiclass H=32 | 2,590 | 1.40 s | 0.54 s | 10.97 s | 2.42 s | 2.56 s | 2.73 s | 2.53 / 2.54 s |

Packed consensus is the largest measured training stage, accounting for
52% of CPU in the seed-42 baseline and 53% in the width probe. Output
scoring accumulates packed bit planes and decodes only the final integer
class scores. The scalar reference verifies the packed sums and direct
credit tests verify the subsequent wishes. The single-run cost allowed
the pilot matrix with process-level parallelism. Exact minibatch sharding
was omitted.

## H. Limitations

The experiments cover one epoch, one binary encoding, uniform table
initialization, and fixed layered routing. The single width pair changes
which initial graph and tables are drawn as dimensions change, and its
performance does not establish a scaling trend. It also has a different
wall-time setting. The 2,048×2,048 width, random-entry mutation, and a
linear-classifier comparison were omitted. The retained comparisons
identify the first baseline and failure patterns for this setting.

## I. Reproduction

Run these commands from the `step05-5-research` checkout. Python 3.11 or newer is
required. NumPy is optional and accelerates input packing. Forward
execution and learning use Python integers in either environment.

```sh
python -m pip install '.[mnist]'
python -c 'from lrp.mnist import load_mnist; load_mnist(download=True, include_test=False)'
python -m unittest discover -s tests -v
```

The cache defaults to `data/mnist`. If the host cannot resolve or reach the
mirrors, copy the canonical `train-images-idx3-ubyte.gz` and
`train-labels-idx1-ubyte.gz` archives into that directory. The recorded runs
used a local copy whose hashes matched the pinned digests. The official
test command can fetch its two separate archives after selection.

Run and save the principal one-epoch model, or load its executable and
re-evaluate validation.

```sh
python -m experiments.mnist train --threshold 32 \
  --save-model artifacts/mnist-weak-42.json --output artifacts/mnist-weak-42-metrics.json
python -m experiments.mnist evaluate --split validation \
  --model artifacts/mnist-weak-42.json --output artifacts/mnist-weak-42-reload.json
```

Reproduce the subset sanity run, the parallel principal sweep, and the width
probe. The default split, order and model seeds are 42, 4201, and 42.

```sh
for objective in multiclass one_vs_all; do
  python -m experiments.mnist train --train-limit 1025 --validation-limit 128 \
    --objective "$objective" --save-model "artifacts/mnist-pilot-$objective-model.json" \
    --output "artifacts/mnist-pilot-$objective.json"
done
python -m experiments.run_sweep --workers 3 --seed 42 \
  --models-dir artifacts/mnist-principal --output artifacts/mnist-principal.json
python -m experiments.run_sweep --workers 3 --seed 43 --seed 44 \
  --output artifacts/mnist-repeats.json
python -m experiments.mnist train --hidden-widths 1024 1024 --threshold 32 \
  --save-model artifacts/mnist-width-model.json --output artifacts/mnist-width.json
```

After confirming the frozen selection and its SHA-256 digest, evaluate the
saved executable on the official split.

```sh
sha256sum experiments/results/step05_5-selected-model.json
python -m experiments.mnist evaluate --split official-test --download \
  --model experiments/results/step05_5-selected-model.json \
  --output artifacts/mnist-official-test.json
```
