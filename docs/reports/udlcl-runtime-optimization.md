# UD-LCL runtime optimization

The optimized depth-4 learner processed **5,715 MNIST examples/s**, up from
**3,801 examples/s** on the original implementation. Mean step wall time
fell from 134.72 ms to 89.58 ms. Depth 1 improved from 10,133 to 11,722
examples/s. Both measurements used the same model settings and input order
before and after the change.

## Uninstrumented training measurements

The baseline was commit `54c1e67`. Each trial started with seed 42, trained
for 120 warmup steps, and timed the following 30 full minibatches of 512
examples. The bank budget was 500,000 bits per bank. All runs used one BLAS
thread on an AMD EPYC 7B13, with Python 3.14.7 and NumPy 2.5.3. The table
pools two trials per depth and implementation, run in alternating order.
Process CPU phases use the learner's own timers. Wall time and throughput
cover `UnifiedPlasticity.step`, excluding dataset loading, minibatch
selection, evaluation, and checkpoint writes.

| Depth | Implementation | Wall ms/step | CPU ms/step | Examples/s | Forward CPU ms | Backward CPU ms | Embedding and reader CPU ms | Constructive CPU ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Original | 50.53 | 50.36 | 10,133 | 4.37 | 3.68 | 13.40 | 28.90 |
| 1 | Optimized | 43.68 | 43.62 | 11,722 | 4.13 | 2.91 | 12.03 | 24.52 |
| 4 | Original | 134.72 | 134.20 | 3,801 | 8.43 | 10.98 | 18.73 | 96.00 |
| 4 | Optimized | 89.58 | 89.50 | 5,715 | 8.85 | 10.02 | 18.46 | 52.11 |

At depth 4, the measured banks grew from [12, 5, 12, 59] to
[14, 10, 18, 64], with the classifier last. The two original wall-time
means were 138.75 and 130.68 ms. The optimized means were 96.83 and
82.34 ms. These measurements characterize the sampled window early in
training. Bank width, retirement sampling, and the number of bit flips
vary during longer runs.

## Changes and their effect

- **Array-backed banks.** Contiguous Boolean arrays now carry the
  prospective parameters through development. An update reuses unedited
  parameter families and their affine and packed caches. Only admissions,
  refinements, and slot replacements materialize individual packed module
  records. Publication carries existing rows forward and decodes new
  modules only. The old snapshot remains available throughout credit
  calculation. Full encoding and validation remain at executable
  boundaries. The array-only checkpoint averaged **106.97 ms** at depth 4
  in one trial, with 62.76 ms of constructive CPU time.
- **Reuse published work.** Classifier reference and retirement scoring
  select module outputs from the forward trace. The selected computations
  use the same outgoing LUT words and preserve the retirement sample order.
  Empty selections skip their readout.
- **Reuse addressing and temporary arrays.** A bounded mass-and-resolution
  cache stores the exact CountQuant address and central-difference probe
  addresses. It stores addresses independently of trainable table bits.
  Receiving evidence and visit counts share flat indices, and evidence
  scaling and readiness reset reuse temporary buffers. These changes and
  forward-trace reuse are measured together in the optimized rows.

## Instrumented profile and remaining costs

The original four-step replay made 103,988 calls to integer `from_bytes`
and `to_bytes` per step. The optimized replay moved both conversions below
the 12 highest self-time entries. The whole-bank `revised()` path was
removed. The following times come from the separate instrumented replay.
Cumulative entries overlap.

| Path | Original cumulative ms/step | Optimized cumulative ms/step |
| --- | ---: | ---: |
| Training step | 209.46 | 79.64 |
| Constructive bank step, summed across banks | 169.51 | 47.01 |
| Scaled moment reductions | 36.85 | 33.97 |

The optimized profile still spent 19.39 ms per step inside complement
moments and 7.94 ms in receiving statistics. The remaining costs include
the contractions for first and second moments, the per-group scaling and
sparse-complement recovery needed to preserve evidence, and CountQuant
address gathers. The uninstrumented depth-4 measurements attribute about
58% of step CPU time to constructive updates and 21% to embedding and
reader updates.

The measured hotspots suggest trying scratch-buffer reuse around the
moment contractions, and reducing gathers and temporary arrays around
CountQuant probes. Each requires a fresh benchmark and bitwise replay.
Changing the accumulation order or combining contractions can change
rounded evidence and threshold decisions, so those changes need their
own numerical comparison.

## Verification and reproduction

The equivalence replay used the same initialization and MNIST minibatch
sequence against the original implementation. It compared parameter
arrays and serialized programs, embedding, reader, and bank bit
accumulators, signed readiness, structural events, active module order,
reference identities, retirement outcomes, RNG state, intermediate traces,
and scores. The replay exercised 215 steps at each of UD-LCL depths 1
and 4. It also exercised 40 steps each for exact, smoothed, and BinaryVote
DT-LCL, which shares the constructive implementation. Packed and affine
scores were checked during and at the end of the replay. All 28 repository
tests passed, including a regression check for snapshot isolation, derived
cache reuse, and sparse replacement and publication.

Use the [profiler](../../experiments/README.md#ud-lcl-training-step-profile)
to reproduce the measurement window.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \\
  python -m experiments.profile_unified_lcl \\
  --depth 4 --budget 500000 --warmup-steps 120 --steps 30 --profile-steps 0
```

Local raw benchmark data is recorded in `artifacts/udlcl-runtime-optimization.json`.

For the baseline, run the same profiler script with the library and
experiment helpers from `54c1e67`. Set `--profile-steps 4` for a separate
instrumented replay of the first four measured batches.
