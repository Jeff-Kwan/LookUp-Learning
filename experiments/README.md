# ICL experiments

Run these commands from the repository root with NumPy installed.

| Tool | Function |
| --- | --- |
| [train_icl.py](train_icl.py) | Train ICL on binarized MNIST and save metrics and packed checkpoints |
| [step14_synthetic.py](step14_synthetic.py) | Train ICL on the seven historical finite-domain tasks |
| [profile_unary_count.py](profile_unary_count.py) | Time unary count execution, credit, and bit updates |
| [threshold_schedule.py](threshold_schedule.py) | Compute constant or linear thresholds by minibatch |
| [mnist.py](mnist.py) | Validate and decode MNIST archives and create stratified splits |
| [epoch_data.py](epoch_data.py) | Prepare binarized MNIST splits and determine minibatch order |
| [training.py](training.py), [io.py](io.py) | Shared evaluation, bit telemetry, and checkpoint I/O |
| [artifacts/results/](../artifacts/results/README.md) | Inventories for historical experiment outputs |

## MNIST training

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_icl \
  --blocks 1 --epochs 5 --destination artifacts/icl-example
```

The runner defaults to a shallow network, five epochs, a sparse embedding,
ordinary initialization for the other projections, and a constant bit
threshold of 1.0. Each residual block has two projections. Set widths
with `--stream-width` and `--hidden-width`. The runner reads `data/mnist`
by default and accepts `--data-dir PATH`.

Use `--threshold-schedule linear --bit-threshold 0.5 --threshold-end 2.0`
to anneal the threshold from the first to the final minibatch. Use
`--embedding-initialization ordinary` or `--initialization sparse`
to change the embedding or non-embedding initializer, respectively.

Each `blocks-N/` run directory contains `metrics.json` and `model.json.gz`.
Load the checkpoint with `ICLProgram.from_payload` and use
`forward(inputs, packed=True).scores` for packed inference.

## Synthetic training

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step14_synthetic \
  --seed 42 --blocks 1 --bit-threshold 0.5 --threshold-schedule linear \
  --threshold-end 2.0 --destination artifacts/icl-synthetic
```

Each task runs for 300 updates on its complete 64-example domain. See
[Step 14.1](../docs/reports/step14-1-direct-bit-learning.md) for comparisons.
The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates the earlier refinement, UD-LCL, and DT-LCL runners.
