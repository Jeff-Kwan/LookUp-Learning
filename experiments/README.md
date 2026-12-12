# LCL experiment tools

Run these modules from the repository root with NumPy installed. For MNIST
runs, put the input files in `data/mnist` or pass `--data-dir PATH`.

| Tool | Function |
| --- | --- |
| [`profile_unary_count.py`](profile_unary_count.py) | Time unary affine projection, input wishes, evidence reduction, and bit transitions independently on synthetic arrays |
| [`step12e_residual.py`](step12e_residual.py) | Train and resume integer residual LCL on MNIST with fixed input votes or a seeded input mixer |
| [`train_unified_lcl.py`](train_unified_lcl.py) | Benchmark shallow and residual Unified LCL with per-stage timing, structure, and credit diagnostics |
| [`train_tirn.py`](train_tirn.py) | Train and compare TIRN depths on MNIST, export packed-inference models, and record metrics |
| [`step12d_learning.py`](step12d_learning.py), [`step12d_analysis.py`](step12d_analysis.py) | Unified additive bit and module readiness, resumable cold-start runs, and archive verification |
| [`step12d_synthetic.py`](step12d_synthetic.py) | Unified additive readiness and recycling on fixed Boolean and numeric domains |
| [`step12c_learning.py`](step12c_learning.py), [`step12c_diagnostics.py`](step12c_diagnostics.py), [`step12c_geometry.py`](step12c_geometry.py), [`step12c_analysis.py`](step12c_analysis.py) | Independent windows, readiness and deletion, exact frozen replays, and archiving |
| [`step12b_learning.py`](step12b_learning.py), [`step12b_analysis.py`](step12b_analysis.py) | Constructive MNIST schedules, checkpointing, frozen discovery, and archive verification |
| [`step12a_learning.py`](step12a_learning.py), [`step12a_analysis.py`](step12a_analysis.py) | Constructive growth, resume, packed auditing, fixed-width replays, and figures |
| [`step127_behavior.py`](step127_behavior.py), [`step127_memory.py`](step127_memory.py) | Exact module and history replays on finite synthetic domains |
| [`step127_policies.py`](step127_policies.py), [`step127_learning.py`](step127_learning.py) | Controlled serial, modular, elementary, and behavior-history learning |
| [`step127_refactor.py`](step127_refactor.py) | Occupied-address, reachability, and one-time neutral-refactoring assays |
| [`step127_figures.py`](step127_figures.py), [`step127_refactor_figures.py`](step127_refactor_figures.py) | Render learning, repair and preservation, and refactoring figures |
| [`step126_tasks.py`](step126_tasks.py), [`step126_learning.py`](step126_learning.py) | Build synthetic targets and train or continue shallow LCL panels |
| [`step126_geometry.py`](step126_geometry.py), [`step126_landscape.py`](step126_landscape.py) | Exact finite differences, subcube enumeration, and proposal replays |
| [`step126_redundancy.py`](step126_redundancy.py), [`step126_repair.py`](step126_repair.py), [`step126_reference.py`](step126_reference.py) | Replication, numerical floors, program repair, and reference verification |
| [`step126_learning_figures.py`](step126_learning_figures.py), [`step126_geometry_figures.py`](step126_geometry_figures.py), [`step126_repair_figure.py`](step126_repair_figure.py) | Render the synthetic learning and frozen-study plots |
| [`step125_capture.py`](step125_capture.py), [`step125_chronology.py`](step125_chronology.py) | Reconstruct reference runs and index minibatch and epoch checkpoints |
| [`step125_replay.py`](step125_replay.py), [`step125_drift.py`](step125_drift.py) | Run read-only paired proposal replays, history comparisons, and finite receiver attribution |
| [`step125_late_support.py`](step125_late_support.py) | Reconstruct and replay matched trained support-four states |
| [`step125_policy_replay.py`](step125_policy_replay.py) | Reconstruct warm policy transitions and replay committed family and bank masks |
| [`step125_learning.py`](step125_learning.py), [`step125_figures.py`](step125_figures.py) | Train and resume commitment controls, and assemble paired metrics and plots |
| [`step124_learning.py`](step124_learning.py), [`step124_curves.py`](step124_curves.py), [`step124_generalization.py`](step124_generalization.py) | Training panels, within-epoch trajectories, and paired full-training and validation metrics |
| [`step124_shallow.py`](step124_shallow.py), [`step124_basis_diagnostics.py`](step124_basis_diagnostics.py) | Shallow utilization, grouped evidence, receiving-basis replays, and threshold replacements |
| [`step124_composition.py`](step124_composition.py), [`step124_mechanisms.py`](step124_mechanisms.py) | Connected-graph probes, path ablations, frozen priority calibration, and continued exposure weighting |
| [`step123_learning.py`](step123_learning.py), [`step123_curves.py`](step123_curves.py) | Matched training panels and trajectory plots |
| [`step123_generalization.py`](step123_generalization.py) | Full-training and validation comparisons at epoch boundaries |
| [`step123_profile.py`](step123_profile.py), [`step123_equivalence.py`](step123_equivalence.py), [`step123_chain_equivalence.py`](step123_chain_equivalence.py), [`step123_trace.py`](step123_trace.py) | Tagged profile, replay and scale comparisons, and per-update decision fingerprints |
| [`step123_diagnostics.py`](step123_diagnostics.py), [`step123_initialization.py`](step123_initialization.py) | Read-only restorations, graph probes, and identity initialization checks |
| [`step123_sign.py`](step123_sign.py), [`step123_interference.py`](step123_interference.py) | Frozen sign comparisons, interaction replays, and history probes |
| [`step123_priority.py`](step123_priority.py), [`step123_forgetting.py`](step123_forgetting.py) | Frozen probability calibration, stochastic adaptation, and exposure weighting |
| [`step122_learning.py`](step122_learning.py) | Matched objective, backward, initialization, batch, and adaptation experiments |
| [`step122_checkpoint.py`](step122_checkpoint.py) | Atomic executable, FP32 moment, and RNG checkpoints |
| [`step122_diagnostics.py`](step122_diagnostics.py), [`step122_evidence.py`](step122_evidence.py) | Frozen score, executable, and statistical memory assays |
| [`step122_controls.py`](step122_controls.py), [`step122_restoration.py`](step122_restoration.py) | Matched addition and intervention controls |
| [`step122_curves.py`](step122_curves.py) | Render and index learning trajectories on the example, update, and CPU axes |
| [`train_lcl.py`](train_lcl.py) | Train and resume the raw-count MNIST reference and export Boolean models |
| [`step121_equivalence.py`](step121_equivalence.py) | Replay tagged Step 12 and the architecture-only LCL snapshot |
| [`training_checkpoint.py`](training_checkpoint.py), [`epoch_data.py`](epoch_data.py) | Atomic raw-count learner checkpoints and deterministic data schedules |
| [`io.py`](io.py) | Structured result files and shared command-line data options |

Step 12.d uses `python -m experiments.step12d_learning --epochs 20`.
Set `--objective softmax` to train against softmax of the raw class counts.
The default `--objective count` uses add-one count normalization.
Use `--batch-size` to select the number of training examples per update (default 512).
Additive readiness updates as `s ← factor × s + x`. The factor is the retained
fraction, with `--module-decay-factor 0.99` for admission and retirement and
`--bit-decay-factor 1.0` for bit inertia as the defaults. Earlier commands used
fractions forgotten: `--module-decay 0.01 --decay 0` translates to these defaults.
For a historical run with zero decay in both accumulators, pass
`--module-decay-factor 1.0`.

The optional `--tanh-scale 0.1` stores readiness in `[-1, 1]` and updates it
as `r ← tanh(r + scale × x)`. Both retained factors are 1. The default bit
and module thresholds are `0.5 × scale` and `scale`. Explicit thresholds
use the chosen accumulator's stored units.

The optional `--retirement-budget-bits` uses the unclamped ratio
`b = committed_lut_bits / budget_bits` at the start of each batch. Additive
retirement adds `b` to its decision score. Deterministic tanh retirement
adds `b × (1 + K)`, where `K` is the module threshold.
With `--budget-admission-offset`, additive acquisition subtracts `b` and
deterministic tanh acquisition subtracts `b × (1 − K)`. At or above full
occupancy, deterministic tanh closes budgeted acquisition and qualifies
every sampled retirement, subject to the refinement conflict policy.
The bit count includes the receiving table even for fixed-threshold receivers. See the
[Step 12.d report](../docs/reports/step12-d-continuous-plasticity.md#unified-additive-readiness)
for the update and checkpoint compatibility.

Both Step 12.d runners use reference–candidate learning with in-place
refinement, retirement, and recycling. The MNIST runner accepts
`--no-retirement` for acquisition and refinement alone. Add
`--fixed-threshold` to freeze the receivers at the midpoint while the incoming
mixer and head continue learning. The run ledger records each structural move.

Both Step 12.d runners accept `--receiving-entries K` to select fixed-resolution
CountQuant addressing for shallow receivers. Omit the flag for one entry per
raw count. Use `--receiving-entries 2 --fixed-threshold` for a frozen midpoint
or `--receiving-entries 16` for a trainable 16-entry LUT.

Both runners accept `--surrogate-mixer-credit adaptive` for adaptive locally
additive mixer evidence, or `--surrogate-mixer-credit narrow` for a signed
band around each raw-count transition. Narrow credit uses
`--surrogate-radius` counts per side, with a default of two. Exact finite
interventions are the default.

The command below runs the raw-count reference. The [step reports](../docs/reports/README.md) contain the commands for the statistical and synthetic experiments.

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
