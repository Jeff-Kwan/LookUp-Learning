# UD-LCL computational optimization

The optimized sequential learner improved mature depth-4 throughput from
**4,014 to 5,039 MNIST examples/s**. Finite-intervention credit and CountQuant
work got cheaper. Moment reductions are now the largest remaining hotspot.
Two update workers can reduce the wall time for a single run, while
independent sequential jobs delivered more total throughput on this host.

## Measurements

The baseline is the [array-backed implementation](udlcl-runtime-optimization.md)
at the start of this investigation. All runs used seed 42, width 256, 512-image
MNIST batches, and a 500,000-bit budget per bank. The early and mature states
had completed 120 and 1,100 updates, respectively. At depth 4 their published
widths were [12, 5, 12, 59] and [23, 30, 47, 147], with the head last. At
depth 1 the heads had 63 and 134 modules.

Each configuration had two plain timing trials, alternating the order of
implementations. After loading the same frozen learner and one warm-cache
batch, each trial timed the next 24 full minibatches with one BLAS thread.
The cold-start window had one warm-cache update and still started the timed
window with empty banks. The host was an AMD EPYC 7B13 with two physical
cores and four logical CPUs, Python 3.14.7, and NumPy 2.5.3. Single-run
comparisons used two logical CPUs on separate cores. Loading the state,
evaluation, and file I/O are outside the timings. Peak RSS is the maximum
observed process high-water mark across trials and includes the loaded
learner and input batches.

| Depth and window | Mode | Wall ms/step | Examples/s | CPU µs/example | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 · early | Baseline | 62.9 | 8,136 | 122.9 | 90.3 |
| 1 · early | Optimized, 1 worker | 67.2 | 7,616 | 125.0 | 78.4 |
| 1 · early | Optimized, 2 workers | 50.2 | 10,191 | 131.5 | 91.8 |
| 1 · mature | Baseline | 67.8 | 7,554 | 131.9 | 90.4 |
| 1 · mature | Optimized, 1 worker | 56.9 | 9,003 | 111.0 | 80.0 |
| 1 · mature | Optimized, 2 workers | 45.5 | 11,258 | 117.0 | 93.4 |
| 4 · cold start | Baseline | 113.5 | 4,510 | 221.0 | 111.2 |
| 4 · cold start | Optimized, 1 worker | 77.2 | 6,635 | 150.4 | 100.7 |
| 4 · cold start | Optimized, 2 workers | 64.6 | 7,930 | 170.1 | 116.7 |
| 4 · early | Baseline | 142.1 | 3,604 | 259.3 | 112.9 |
| 4 · early | Optimized, 1 worker | 93.4 | 5,480 | 181.4 | 102.5 |
| 4 · early | Optimized, 2 workers | 115.4 | 4,437 | 243.0 | 118.7 |
| 4 · mature | Baseline | 127.6 | 4,014 | 245.0 | 114.5 |
| 4 · mature | Optimized, 1 worker | 101.6 | 5,039 | 192.6 | 104.7 |
| 4 · mature | Optimized, 2 workers | 90.7 | 5,647 | 241.0 | 120.7 |

Sequential depth 1 at the early window was slower by 6.8% in wall time, with
lower peak memory. The other timed sequential windows improved. The
two-worker mode helped shallow runs and the depth-4 cold and mature windows.
It worsened early depth-4 wall time on this host.

### Mature depth-4 phase breakdown

The table shows mean process CPU milliseconds per step. The parallel
update interval includes all worker CPU time and ends at the publication
barrier. Its duration is a CPU sum across threads. Wall time above measures
how long the caller waited for the entire step.

| Training phase | Baseline | Optimized, sequential | Optimized, 2 workers |
| --- | ---: | ---: | ---: |
| Published forward | 10.84 | 10.32 | 13.13 |
| Published backward | 14.58 | 8.65 | 12.76 |
| Embedding and reader updates | 22.00 | 22.67 | — |
| Constructive banks and publication | 77.95 | 56.90 | — |
| Overlapping updates and publication | — | — | 97.05 |

### Fixed CPU budget

Twenty synchronized measured steps per job at mature depth 4, with two
trials per setup. Throughput is total completed examples divided by the
span from the first timed start to the last completion. CPU cost pools
the child processes. The four-logical-CPU allocation includes both
hardware threads per core.

| Budget | Concurrent jobs and threads per job | Aggregate examples/s | CPU µs/example |
| --- | --- | ---: | ---: |
| 4 logical CPUs | Baseline, 4 × 1 worker / 1 BLAS | 7,717 | 314.4 |
| 4 logical CPUs | Optimized, 4 × 1 worker / 1 BLAS | 8,421 | 265.8 |
| 4 logical CPUs | Optimized, 2 × 2 workers / 1 BLAS | 7,805 | 254.0 |
| 4 logical CPUs | Optimized, 1 × 2 workers / 2 BLAS | 4,123 | 452.5 |
| 2 physical cores | Optimized, 2 × 1 worker / 1 BLAS | 7,078 | 242.7 |
| 2 physical cores | Optimized, 1 × 2 workers / 1 BLAS | 6,365 | 233.1 |

The exploratory BLAS sweep also tested 1, 2, and 4 BLAS threads without
update workers. Depth 4 favored one in both warmed windows. Four update
workers, and four workers restricted to bank updates, offered no consistent
latency advantage over two workers. Sequential with one BLAS thread
remains the default. The optional two-worker configuration is useful when
per-run latency matters and enough cores are available.

## Accepted and rejected changes

The table shows paired median CPU times per call on tensors captured from
real training steps. Each kernel measurement has a separate timer and
replays the same inputs in both implementations.

| Accepted numerical change | Baseline ms/call | Optimized ms/call |
| --- | ---: | ---: |
| Hard-label candidate feature gain | 6.524 | 0.781 |
| Orienting class vote evidence for FP32 moments | 2.986 | 2.563 |
| CountQuant centered probes | 0.744 | 0.422 |
| Complement moments with an all-zero utility batch | 2.246 | 0.070 |
| Receiving moments and visits with an all-zero utility batch | 1.106 | 0.324 |

The hard-label terminal path computes the same integer count products from
class totals and true-class shifts. Class-distribution targets retain the
full calculation. Outgoing vote evidence still uses the original loss
formulas and rounds to FP32 before expanding class arrays. CountQuant uses
a bounded lookup for the two probe addresses packed into one index.
The zero-utility paths skip moment work for an entirely zero batch of
utility. Receiving visits still count every address, and the learner
still applies readiness decay, threshold checks, and resets.

The scheduler gives one task to each independent bank, reader, and
embedding update. It starts after the shared forward and backward passes
and joins all tasks before publication. Each bank retains its own state
and RNG streams. A persistent worker pool is optional in the trainer
and profiler.

Exactly zero values were common at mature depth 4. The fractions were
77.9% for embedding utilities, 86.8% for residual outgoing utilities, and
89.8% for mixer utilities. Respectively, 13.2%, 23.2%, and 18.2% of whole
utility columns were zero. Receiving wishes were 44.4% zero, but only
0.3% of their columns were empty. The classifier head's vote evidence was
dense. No entire utility arrays were zero in the 16-step mature sampling
window. The whole-array shortcut mainly benefits cold start.

- **Compact zero columns before matrix contractions** changed the first
  replayed step. In that step, 2,072 signed embedding moments and 1,453
  squared ones differed at the bit level. Changing the matrix shape
  changed floating-point rounding.
- **Change the complement operand to column-major layout** preserved some
  sampled moments. One embedding reduction differed by one FP32 ULP in
  64 signed entries when the sample was broadened.
- **Filter individual zero receiving updates** preserved the measured
  early trace, but mask creation and indexing offset the saved scatter
  additions. The warmed screening runs used more CPU.
- **Reshape the head reduction to share its address mask** reduced the
  size of that mask, but failed to improve step time. Earlier FP32
  orientation gave a measurable gain with the original reduction.
- **Share converted minibatch features, reuse affine or evidence buffers,
  and special-case unit decay** gave small or inconsistent warmed-window
  gains. Sharing the embedding input conversion also increased peak RSS by
  roughly 3 MiB in the screening runs and required another forward interface.
- **Disable diagnostic aggregation** was left as a future option. Runner
  work outside the learner used 1.8% of process CPU time in a mature
  depth-4 window, including batch indexing and the diagnostic reductions.

## Profile and equivalence

Separate, six-step sequential function profiles at mature depth 4 recorded
cumulative time of 39.56 → 20.97 ms per step for terminal development and
12.69 → 7.11 ms for CountQuant probes. Scaled moment reductions still
took 47.09 ms per step, including 28.36 ms in complement moments. Cumulative
profile entries overlap. These instrumented values are separate from the
plain timing trials. Moment contractions and precision-preserving scaling
remain the main costs. Further reuse of scratch storage or a different
contraction layout would need a new isolated benchmark and bitwise replay.

The sequential version and the two-worker version reproduced 150 training
steps each against the baseline, across five cold, early, and mature
windows. The two-worker check also matched with two BLAS threads in the
tested environment. Comparisons covered parameters, bit and module
accumulators, structural actions, reference identities, RNG state, forward
and backward traces, and executable scores. Packed and affine scores agreed
at the end of every window. The shared kernels also reproduced 120 steps
across exact, smoothed, and BinaryVote Dense Tape LCL. All 31 repository
tests passed.

## Five-epoch training check

A sequential depth-4 rerun from empty used seed 42, minibatches of 512, a
500,000-bit budget per bank, and one BLAS thread. It matched the corrected
Step 12.f run at every epoch in train and validation metrics, bank widths,
structural events, bit-flip counts, and reader diagnostics. The final
serialized model payload matched exactly.

| Epoch 5 | Train accuracy | Validation accuracy | Train count CE | Validation count CE | Bank widths |
| --- | ---: | ---: | ---: | ---: | :--- |
| Original and optimized | 92.94% | 91.62% | 0.79213 | 0.81319 | [21, 28, 38, 114] |

The optimized run took 49.4 s of training wall time, excluding evaluation.
The [original benchmark](step12-f-unified-deep-lcl.md#corrected-mnist-results)
recorded 126.2 s while running alongside the other depths. These are
historical run times. The controlled speed comparison appears above.

## Reproduction

Run from the repository root with MNIST cached. Add `--workers 2` for the
parallel phase timing, and set `--profile-steps 6` for a separate sequential
function profile. Use `--warmup-steps 120` for the early window.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,1 python -m experiments.profile_unified_lcl \
  --depth 4 --budget 500000 --warmup-steps 1100 --steps 24 --profile-steps 0
```

The local `artifacts/udlcl-computational-benchmarks.json` file holds the
trial, profile, kernel, and replay results. The local
`artifacts/udlcl-computational-reproduction.tar.gz` bundle contains the
baseline reconstruction patch and the shared-state timing and replay
commands. See the [profiler guide](../../experiments/README.md#ud-lcl-training-step-profile)
for the report fields.
