# Unary–Count projection

## Implementation

`lcl.unary_count.UnaryCount` is a reusable unary LUT projection. Every
output/input pair stores two Boolean parameters. All four functions remain
trainable, including constant zero and constant one. Output channels are
independent; residual one-vote and zero-vote channels need not sum to a fixed
mass after learning.

Forward execution uses `W = U1 - U0`, `b = sum(U0)`, and `S = X W.T + b`.
Weights are derived ternary integers, not latent continuous parameters.
The shared exact contraction uses floating-point matrix multiplication only
when its integer partial-sum bound proves exact representability; larger
contractions use integer arithmetic. Input wishes are `G W` in example-major
layout. No activation surrogate is introduced inside this projection.

The existing matrix reductions compute addressed sums of `G` and `G²`.
Power-of-two scaling protects numerical range; it cancels in RMS normalization.
For each entry the signed sum is multiplied by `1 - 2U`, divided by
`sqrt(visits * sum(G²))`, then passed to the existing accumulator. Deterministic
threshold actions reset the flipped entries. There is no per-parameter
execution or batch-by-output-by-input evidence tensor.

The trainable residual embedding uses this forward, evidence, and transition
implementation. Its sparse seed convention remains 90% off, 5% identity, and
5% negation per original connection, initially assigning the corresponding
votes to the two channels. Subsequent channel updates are independent. Off
initialization is a trainable constant-zero LUT, not a connectivity mask.

The terminal unary class projection shares the forward and transition code.
Fresh heads now use the same 90/5/5 sparse convention instead of dense random
bits. Restoring a checkpoint uses its stored head parameters without
reinitialization. Terminal count CE retains its existing exact contribution
cases and finite-intervention input wishes; replacing those with a loss
derivative would change the learning policy.

LCL receiver and readout forward paths share Unary–Count execution, and the
residual backward path uses its input-wish contraction for both LCL mixers.
LCL moment aggregation already uses the same batched reduction kernel.
Receiver activation slopes, exact-intervention alternatives, prospective slot
eligibility, accumulators, readiness, and recycling remain under their existing
policies. Explicit packed execution remains available for checking and legacy
callers. Legacy frozen embeddings retain their previous execution semantics.

## Verification

Scalar tests cover all four unary functions, exact integer outputs, input wishes,
both evidence moments, visit-normalized RMS, unvisited entries, zero utility,
and repeated deterministic threshold/reset actions. Residual tests cover sparse
head initialization, exact CE flip evidence, checkpoint continuation, and
exported execution.

Run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover
OPENBLAS_NUM_THREADS=1 python -m experiments.profile_unary_count
```

The full suite passes 213 tests. No MNIST learning experiment was launched.

## Timing check

Synthetic arrays use batch 512, input width 784, output width 1,568, seed 7,
one BLAS thread, and five timed repetitions after warm-up. Forward output is
also compared exactly with the packed implementation. These are local stage
timings, not a claim about full-training throughput.

| Stage | Milliseconds |
| --- | ---: |
| Affine forward | 19.168 |
| Packed forward reference | 62.447 |
| Input wishes | 22.850 |
| First/second moment reductions | 134.814 |
| RMS normalization | 8.425 |
| Parameter transitions | 7.947 |

The affine forward was about 3.3 times faster in this check. Moment reduction
remains the largest measured stage. Transitions include LUT validation and
start from the same frozen state on each timing repetition.
