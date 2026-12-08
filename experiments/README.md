# LCL experiment tools

Run these modules from the repository root with NumPy installed. Put MNIST
input files in `data/mnist` or pass `--data-dir PATH` to the training driver.

| Tool | Function |
| --- | --- |
| [`step122_learning.py`](step122_learning.py) | Matched objective, backward, initialization, batch, and adaptation experiments |
| [`step122_checkpoint.py`](step122_checkpoint.py) | Atomic executable, FP32 moment, and RNG checkpoints |
| [`step122_diagnostics.py`](step122_diagnostics.py), [`step122_evidence.py`](step122_evidence.py) | Frozen score, executable, and statistical memory assays |
| [`step122_controls.py`](step122_controls.py), [`step122_restoration.py`](step122_restoration.py) | Matched addition and intervention controls |
| [`step122_curves.py`](step122_curves.py) | Render and index learning trajectories on the example, update, and CPU axes |
| [`train_lcl.py`](train_lcl.py) | Train sequential LUT layers, write checkpoints, and export Boolean models |
| [`step121_equivalence.py`](step121_equivalence.py) | Replay tagged Step 12 and the architecture-only LCL snapshot |
| [`training_checkpoint.py`](training_checkpoint.py), [`epoch_data.py`](epoch_data.py) | Atomic raw-count learner checkpoints and deterministic data schedules |
| [`io.py`](io.py) | Structured result files and shared command-line data options |

```sh
python -m experiments.train_lcl --checkpoint artifacts/lcl/checkpoint.json.gz \
  --model artifacts/lcl/model.json --report artifacts/lcl/run.json
```

The small default schedule uses 1,240 training and 512 validation
examples. Set `--epochs`, `--train-limit`, and `--validation-limit` to
choose a budget. Add `--resume` to continue the same configuration from a
complete epoch. See the [output inventory](results/README.md) and
[historical checkout guide](../docs/reports/README.md#historical-checkout)
for archived experiment files.
