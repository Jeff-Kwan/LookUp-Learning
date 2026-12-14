# LCL experiments

Run commands from the repository root with NumPy installed. The MNIST runners
read `data/mnist` by default and accept `--data-dir PATH`.

| Tool | Function |
| --- | --- |
| [train_unified_lcl.py](train_unified_lcl.py) | Train UD-LCL with ZoomNorm before every stream reader and export metrics and packed executables |
| [train_icl.py](train_icl.py) | Train ICL with fixed-slot refinement and export packed executables and projection telemetry |
| [step14_synthetic.py](step14_synthetic.py) | Compare ICL and UD-LCL on the seven historical finite-domain tasks |
| [probe_unified_lcl.py](probe_unified_lcl.py) | Load a UD-LCL executable and measure residual votes and layer bypass effects |
| [train_tape_lcl.py](train_tape_lcl.py) | Train DT-LCL, record directional evidence and bank activity, and export packed executables |
| [profile_unified_lcl.py](profile_unified_lcl.py) | Time real MNIST training steps and identify hot functions in UD-LCL |
| [profile_unary_count.py](profile_unary_count.py) | Profile the unary affine projection and its evidence reductions |
| [epoch_data.py](epoch_data.py) | Load and binarize MNIST splits and determine minibatch order |
| [training.py](training.py) | Share runner options, evaluation, and telemetry fields |
| [io.py](io.py) | Read reports and save checkpoints and metrics |

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
  --destination artifacts/udlcl-example
```

Use `--embedding-initialization ordinary` to draw UD-LCL embedding bits independently.

The UD-LCL trainer supports depths 1, 2, 4, and 8 and defaults to depth 2
and five epochs. Use `--population`
to set the prospective modules per bank (default 128).
Use `--bit-decay-factor` to set the fraction of bit inertia retained per
minibatch (default 0.99).
Module readiness retention uses `--module-decay-factor`.
Use `--bit-threshold` and `--module-threshold` to set the accumulator
thresholds (defaults 0.5 and 1.0).
Use `--surrogate-radius` to set the CQLUT probe radius as a fraction of
attainable count mass (default 1/64).
Use `--restart` to set the random prospect restart probability per update
(default 1e-3).
Use `--module-penalty PRICE` to charge an equal count CE price per published
module in every bank. The default price is 3e-5. UD-LCL metrics list ordinary count CE, bank widths, and lifecycle
events alongside the separate `complexity_cost` and train/validation
`regularized_objective` fields.
UD-LCL runs sequentially by default. To use concurrent updates, add
`--workers 2` and set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` before
starting the process. Give each run enough CPU capacity for its update
workers and BLAS threads.

Use a fresh destination for each configuration. The [output inventory](results/README.md)
lists local output filenames and their reports.

For DT-LCL, use `--head-exports-only` at depth 2 or 4 to restrict the classifier
to the bits appended by the intermediate blocks. Add `--seed-intermediate` to
initialize each intermediate bank with one published module.
Use `--smooth-credit` for central-difference credit with CountQuant readers.
Use `--zoom-readers` to pre-normalize the embedding and export readers with ZoomNorm and use smooth credit.

## ICL training

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_icl \
  --blocks 1 --stream-width 256 --hidden-width 128 --epochs 5 \
  --destination artifacts/icl-example
```

`--blocks` counts residual blocks and defaults to zero for shallow ICL. Each
block contains two projections. Use `--bit-threshold` to set the additive bit
inertia threshold (default 1.0) and `--module-threshold` for publication
and retirement readiness (default 1.0). Fixed-slot retirement is enabled by default. Use
`--no-functional-retirement` to disable it. Use `--initialization inactive` for constant published
non-embedding projections with independently initialized candidates.
Use `--initialization sparse` to extend the embedding's sparse unary
initializer to every projection.
Use `--inplace-receivers` to train published CQLUTs directly and refine only unary columns.
The sparse embedding learns in place by default. Use
`--no-inplace-embedding` to refine it. CQLUTs are paired with their unary columns by default.
With `--inplace-embedding`, set `--embedding-initialization ordinary` for dense random unary LUTs.
Use `--row-refinement` with both in-place options to refine and retire incoming unary rows.
Use `--inplace-output` to update the published classifier CQLUTs and unary LUTs directly.
Use `--inplace-output-receiver` to update classifier CQLUTs directly while refining the unary columns.
Use `--fully-inplace` to update all projections directly. The constant
threshold is the default. Use `--threshold-schedule linear --bit-threshold 0.5
--threshold-end 2.0` to start at 0.5 and reach 2.0 on the final minibatch.
The synthetic runner accepts `--direct` for direct ICL. It shares the
depth and threshold schedule options with the MNIST runner.
Use `--grouped-residuals` to train the stream readers in place and refine complete hidden unary–CQLUT–unary paths.
`--direct-control` runs the shallow experimental
bit-update control. The runner saves `model.json.gz` and `metrics.json`
under `blocks-N/` or `direct-control/`. Load the executable with
`ICLProgram.from_payload` and use `forward(inputs, packed=True).scores` for
packed inference.

## UD-LCL inference probe

Pass the path to an existing local checkpoint.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.probe_unified_lcl \
  experiments/results/step12f/100ep-100k-depth-4-model.json.gz \
  --destination artifacts/udlcl-residual-probe
```

The probe uses the baseline validation split by default. It also accepts
`--split train`, `--split test`, and `--packed`. `summary.json` records direct
votes by coordinate, changes to downstream reader and classifier activations,
and changes to accuracy, CE, and predicted digits after each bank bypass.
A bypass removes the bank's votes and count mass and reruns downstream
computation. See the [residual-bank analysis](../docs/reports/step12-f-unified-deep-lcl.md#residual-bank-inference-probe).

`examples.npz` holds image indices in the source MNIST archive, labels,
intact and bypassed score vectors, votes, and counts of changed bits at each
downstream stage. Each `block_N_changed_bit_stages` array names the columns
of its corresponding `block_N_changed_bits` array.

## UD-LCL training-step profile

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.profile_unified_lcl \
  --depth 4 --warmup-steps 120 --steps 12 --profile-steps 4 \
  --output artifacts/udlcl-step-profile.json
```

The profiler uses the training runner's split, minibatch order, and
structural options. Step wall times exclude dataset loading and minibatch
selection. The forward and backward CPU phases cover the published model.
The remaining phases cover embedding and reader updates, prospective
development, and publication. With `--workers 2`, these updates overlap and
the report groups their process CPU time under `parallel_updates`.
Function profiling replays the first measured minibatches sequentially
from a separate copy of the warmed learner. Use `--profile-steps 0` when
measuring peak RSS without that extra copy and `--warmup-steps 0` for
the initial empty banks. JSON output includes per-step bank widths, phase
timings, examples per second, CPU time per example, and the function table.
