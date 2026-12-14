# Step 12.1 — Lookup–Count–Lookup consolidation

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Files labeled as archive paths are available through the [historical checkout guide](README.md#historical-checkout).

The active package is now `lcl`. Step 12's code, measurements, and original terminology are preserved at `step12-research` (`8166f87`). The pre-numerical refactor was verified and saved at `step121-architecture-reference` (`3f57bf9`). The complete consolidation is tagged `step121-research`.

## Executable and learner

The hidden computation is \(y_i=T_i[\sum_j U_{ij}(x_j)]\). Its programmable unary LUTs still represent zero, identity, negation, and one. Counts are exact integers. A dense unary projection produces \(S_c=\sum_j U^{\mathrm{out}}_{cj}(h_j)\). Hidden mixers and receiving tables are editable by default, with controls to freeze either family. Midpoint receiving tables and exact identity banks are initial states of the same sequential architecture.

The active package removed the inherited LUT-3 head, explicit routing, XOR residual architecture, dedicated threshold and count-encoding nodes, structured rewrite and oracle code, and superseded optimization runners. Both array paths now use the same exact unary count reduction. The array head computes counts without allocating the full example-by-class-by-feature contribution array during training. Packed Boolean execution can still materialize exact contribution bits when requested.

Ordinary FP32 pressure at \(H=32\), greedy mixer fitting, conditional receiving fits, local bounded averaging, and simultaneous commitment remain the provisional learner. The active model loader accepts Step 12 dense-unary executables for inference. The new optimizer format rejects historical checkpoints with scaled-loss pressure or old statistical state. [Source inventory](../../archive/lcl/README.md) · [Historical checkouts](README.md#historical-checkout)

## Loss and evidence

Training uses \(L(\mathbf S,y)=\log\sum_c\exp(S_c)-S_y\) directly on integer counts. Class-count differences are formed before conversion to FP32. Max-shifted exponentials and \(\log1p\) preserve small losses when the correct class leads.

An isolated output contribution or final-feature intervention supplies \(q=L(F=0)-L(F=1)\). Output contributions share two exact class cases. A final feature's intervention accounts for all affected class scores jointly. Its implementation groups rival softmax mass by the unary coefficient and calculates the normalization change relative to the true class. This preserves small evidence that can disappear when subtracting two rounded losses or undoing a near-unit class probability. A common score shift gives exactly zero credit. Output contribution evidence has absolute bound one. Final-feature evidence has bound two and goes directly into the existing bounded backward average. The old logit multiplier, scaled loss, and extra terminal division are removed. Numerical kernels (historical path `lcl/behavior.py`) · Terminal interventions (historical path `lcl/unary_head.py`)

The optional statistical receiving path groups each frozen row's opposing evidence at its addressed count:
\[
e_p(x)=(1-2T[p])q(x)\mathbf1[s(x)=p].
\]
It adds \(\sum_xe_p(x)\) to signed \(M_p\) and \(\sum_xe_p(x)^2\) to nonnegative \(Q_p\). When a mixer proposal changes counts, grouping uses those proposed counts once. The statistic \(M_p/\sqrt{Q_p}\) is zero at \(Q_p=0\). Nonpositive minibatch support does not clear the accumulators. An executable edit clears both moments for its address. The provisional support threshold of two and positive-current condition are applied after accumulation. They were exercised in verification only. For a fixed evidence stream, repartitioning preserves both moments within FP32 reduction error. A uniform positive rescaling changes the moments by the scale and its square and preserves their support ratio within the numerical range. Partition changes can alter commitment timing and subsequent evidence during training. [Grouped reductions](../../archive/lcl/kernels.py) · Statistical accumulator (historical path `lcl/statistical.py`)

## Verification and numerical limits

- **Pre-numerical equivalence.** Four archived width-128 configurations covered ordinary one-bank training, identity-initialized two-bank training, a frozen mixer, and a fixed receiving table. Across 12 resumed updates, including 216-example tails, packed execution, exact counts, credit and grouped evidence, accepted edits, final executable, and pressure matched bitwise. The observed median update CPU was 12.91 ms for Step 12 and 13.55 ms for the refactor. These 12 timings establish the measurement scale. They are too few to infer a throughput regression or speedup. The refactor eliminates a 640 KiB uint8 head contribution buffer at batch size 512 and width 128 whenever only counts are needed. Equivalence archive (archive path `experiments/results/step121-equivalence.json`)
- **Correctness.** All 37 active tests passed. Without NumPy, 19 packed and data tests passed with four expected module skips. An independent agent checked all 8,192 receiving programs with four unary contributions and all 16 inputs, four archived packed models, high-precision raw CE and finite interventions through FP32 subnormal values, grouped moments across three partitions and scales, simultaneous commit, and optimizer continuation. The audit found a spurious underflow exception for representable subnormal loss under strict NumPy settings. A focused test now covers the corrected behavior.
- **Smoke and resume.** An ordinary one-bank model and an identity-initialized statistical two-bank model each ran two epochs on 1,240 MNIST training examples, with 512 validation examples. All three executable families edited in both checks. Starting from the first epoch reproduced the final packed model, ordinary pressure, optional signed and squared moments, and per-epoch non-timing measurements exactly. Terminal credit stayed within its bound. The ordinary run reached a within-example logit gap of 127, with 1,001 shifted exponentials underflowing to zero among 5,120 validation logits after the first epoch. The CE and exact finite-intervention computations remained finite. Validation CE rose during these smoke runs. Their purpose was execution, saturation measurement, and continuation, with no inference about training quality. Smoke records (archive path `experiments/results/step121-smoke.json`)

FP32 subnormals have limited precision. Below representable range, exponentials and squared evidence can become zero. The accumulator preserves finite signed evidence when \(Q\) underflows and returns zero support until \(Q>0\). Nonfinite values and overflow in grouped moments or accumulated state are detected. The inherited ordinary mixer grouping can still lose a tiny address-specific sum through FP32 subtraction when another address has much larger evidence. The raw-logit convention changes evidence distributions and can saturate at higher widths. The pressure threshold was held at 32 for these checks.

Initialization and width/depth sweeps, batch-size comparisons, alternative commitment criteria, and additive backward propagation remain deferred. Scale-invariant evidence accumulation alone gives no bound on how additive evidence grows through a sequence of banks.

## Reproduction

From the repository root with MNIST at `data/mnist`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
python -m unittest discover
python -S -m unittest discover
python -m experiments.step121_equivalence --output artifacts/step121/equivalence.json

smoke() {
  mode="$1"
  shift
  root="artifacts/step121/$mode"
  python -m experiments.train_lcl "$@" --epochs 2 --checkpoint "$root/uninterrupted.json.gz" \
    --model "$root/uninterrupted-model.json" --report "$root/uninterrupted-summary.json"
  python -m experiments.train_lcl "$@" --epochs 1 --checkpoint "$root/resumed.json.gz"
  python -m experiments.train_lcl "$@" --epochs 2 --resume --checkpoint "$root/resumed.json.gz" \
    --model "$root/resumed-model.json" --report "$root/resumed-summary.json"
}
smoke ordinary
smoke statistical --depth 2 --initialization identity --statistical-receiving
```

Load the paired checkpoints with `experiments.training_checkpoint.load_training_checkpoint`
and compare `model`, `state.pressures`, and the serialized `activation_states`
for the statistical check. The verification ran on Linux x86-64 with Python
3.14.7, NumPy 2.5.3, and single-threaded BLAS.
