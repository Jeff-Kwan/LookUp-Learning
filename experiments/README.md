# Experiments

| Module | Functionality |
| --- | --- |
| [`mnist.py`](mnist.py) | Train and save one model or load a saved model for evaluation |
| [`run_sweep.py`](run_sweep.py) | Run independent MNIST configurations using worker processes |
| [`step06_mixing.py`](step06_mixing.py) | Select sparse, direct dense, hidden mixing, and composed MNIST conditions |
| [`step07_communication.py`](step07_communication.py) | Run inertia, topology, information preservation, encoding, and depth comparisons |
| [`step08_composition.py`](step08_composition.py), [`step08_credit_benchmark.py`](step08_credit_benchmark.py) | Run credit, state, and selector comparisons and packed fan-out timing |
| [`step08_inference.py`](step08_inference.py) | Resolve static selectors and compare loaded inference traces and predictions |
| [`step09_learning.py`](step09_learning.py), [`step09_probe.py`](step09_probe.py) | Run packed credit, coherent instruction, and operand access comparisons and frozen probes |
| [`step10_learning.py`](step10_learning.py), [`epoch_data.py`](epoch_data.py), [`training_checkpoint.py`](training_checkpoint.py) | Run fixed-protocol dense learning, prepare shared epoch orders, and persist executable and optimizer state |
| [`step10_kernel.py`](step10_kernel.py), [`step10_diagnostics.py`](step10_diagnostics.py), [`step10_replay.py`](step10_replay.py), [`step10_curves.py`](step10_curves.py) | Benchmark dense arithmetic, reconstruct selected frozen and actual updates, and render curves |
| [`step107_learning.py`](step107_learning.py), [`step107_metrics.py`](step107_metrics.py) | Run fixed-protocol numerical, allocation, depth, and initialization comparisons |
| [`step107_precision_probe.py`](step107_precision_probe.py), [`step107_prefix_probe.py`](step107_prefix_probe.py), [`step107_composition_probe.py`](step107_composition_probe.py) | Measure frozen numerical agreement, proposal selection, and functional contributions |
| [`step107_curves.py`](step107_curves.py) | Normalize Step 10.7 learning archives and render the trajectory figures |
| [`step106_learning.py`](step106_learning.py), [`step106_metrics.py`](step106_metrics.py) | Run array learning, continuation, and matched local and global measurements |
| [`step106_profile.py`](step106_profile.py), [`step106_kernel_probe.py`](step106_kernel_probe.py), [`step106_equivalence.py`](step106_equivalence.py) | Profile packed and array operations and compare exact Q16 updates |
| [`step106_precision_probe.py`](step106_precision_probe.py), [`step106_staleness.py`](step106_staleness.py), [`step106_representation.py`](step106_representation.py) | Inspect frozen numerical precision, pressure reconciliation, and restored executable entries |
| [`step106_curves.py`](step106_curves.py) | Normalize trajectory archives and render learning curves |
| [`step106_pressure_probe.py`](step106_pressure_probe.py) | Compare memory policies from the same frozen optimizer state |
| [`step105_learning.py`](step105_learning.py), [`step105_curves.py`](step105_curves.py) | Run or resume the matched dense and sparse conditions, export curve data, and render plots |
| [`step105_objective_probe.py`](step105_objective_probe.py), [`step105_credit_probe.py`](step105_credit_probe.py), [`step105_adaptation_probe.py`](step105_adaptation_probe.py) | Inspect frozen output supervision and internal credit, and benchmark local mixer reconsideration |
| [`step105_offset_probe.py`](step105_offset_probe.py), [`step105_centered_probe.py`](step105_centered_probe.py), [`step105_coherence_probe.py`](step105_coherence_probe.py) | Replay unary mixer, fixed-threshold centering, and joint mixer and activation proposals |
| [`step105_representation_probe.py`](step105_representation_probe.py) | Inspect learned mixer contributions and profile packed kernels on fixed batches |
| [`step105_deferred_probe.py`](step105_deferred_probe.py) | Replay mixer deferrals and verify later edits on frozen batches |
| [`results/`](results/README.md) | Machine-readable outputs |
| [`__init__.py`](__init__.py) | Enables module execution from the repository root |

Run an experiment module with `python -m experiments.<module> --help` from the repository root.
See the [report index](../docs/reports/README.md) for commands and historical
revisions.
