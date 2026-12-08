# MNIST experiment tools

Run the modules from the repository root with NumPy installed.
Put the MNIST input files in `data/mnist` or pass `--data-dir PATH`.
Drivers that prepare MNIST accept `--download` to fetch missing files.

| Tool | Function |
| --- | --- |
| [`step12_learning.py`](step12_learning.py) | Matched programmable receiving-LUT, unary readout, and statistical learning runs |
| [`step12_diagnostics.py`](step12_diagnostics.py) | Receiving-table specialization, closest-threshold and restoration interventions, and terminal credit checks |
| [`step12_statistical_probe.py`](step12_statistical_probe.py) | Controlled and matched frozen receiving-LUT evidence |
| [`step12_output_control.py`](step12_output_control.py) | Read-only classwise output-adaptation control |
| [`step12_curves.py`](step12_curves.py) | Render and index programmable-learning trajectories |
| [`step11_learning.py`](step11_learning.py) | Matched learning runs with periodic evaluation, executable export, and checkpoint resume |
| [`step11_equivalence.py`](step11_equivalence.py) | Replay the tagged reference and compare active and archived learner arithmetic |
| [`step11_oracle.py`](step11_oracle.py) | Exhaustively enumerate small frozen receiver neighborhoods |
| [`step11_rewrite_probe.py`](step11_rewrite_probe.py) | Compare proposal policies on frozen receiver states |
| [`step11_pending.py`](step11_pending.py) | Matched single-bank control with anchored proposal memory |
| [`step11_restoration.py`](step11_restoration.py) | Restore initialized dependencies and banks in fitted models with a fixed head |
| [`step11_curves.py`](step11_curves.py) | Collect run records and render learning figures |
| [`step11_metrics.py`](step11_metrics.py) | Read-only CE, executable, and representation measurements |
| [`dense_runs.py`](dense_runs.py), [`step12_metrics.py`](step12_metrics.py) | Shared training schedule and programmable entry observations |
| [`epoch_data.py`](epoch_data.py), [`training_checkpoint.py`](training_checkpoint.py) | Packed data orders and atomic optimizer checkpoints |
| [`parallel.py`](parallel.py), [`io.py`](io.py) | Process scheduling and structured output |

```sh
python -m experiments.step12_learning --condition dense-lut --epochs 5 \
  --checkpoints-dir artifacts/checkpoints --models-dir artifacts/models \
  --output artifacts/dense-lut.json.gz
```

See the [output inventory](results/README.md) for saved artifacts and the
[historical checkout guide](../docs/reports/README.md#historical-checkout)
for earlier runners.
