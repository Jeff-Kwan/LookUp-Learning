# MNIST experiment tools

Run the modules from the repository root with NumPy installed.
Put the MNIST input files in `data/mnist` or pass `--data-dir PATH`.
Drivers that prepare MNIST accept `--download` to fetch missing files.

| Tool | Function |
| --- | --- |
| [`step11_learning.py`](step11_learning.py) | Matched learning runs with periodic evaluation, executable export, and checkpoint resume |
| [`step11_equivalence.py`](step11_equivalence.py) | Replay the tagged reference and compare active and archived learner arithmetic |
| [`step11_oracle.py`](step11_oracle.py) | Exhaustively enumerate small frozen receiver neighborhoods |
| [`step11_rewrite_probe.py`](step11_rewrite_probe.py) | Compare proposal policies on frozen receiver states |
| [`step11_pending.py`](step11_pending.py) | Matched single-bank control with anchored proposal memory |
| [`step11_restoration.py`](step11_restoration.py) | Restore initialized dependencies and banks in fitted models with a fixed head |
| [`step11_curves.py`](step11_curves.py) | Collect run records and render learning figures |
| [`step11_metrics.py`](step11_metrics.py) | Read-only CE, executable, and representation measurements |
| [`epoch_data.py`](epoch_data.py), [`training_checkpoint.py`](training_checkpoint.py) | Packed data orders and atomic optimizer checkpoints |
| [`parallel.py`](parallel.py), [`io.py`](io.py) | Process scheduling and structured output |

```sh
python -m experiments.step11_learning --condition greedy --epochs 5 \
  --checkpoints-dir artifacts/checkpoints --models-dir artifacts/models \
  --output artifacts/greedy.json.gz
```

See the [output inventory](results/README.md) for saved artifacts and the
[historical checkout guide](../docs/reports/README.md#historical-checkout)
for earlier runners.
