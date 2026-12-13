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
| [`step122_checkpoint.py`](step122_checkpoint.py) | Load reference optimizer checkpoints for constructive warm starts and comparisons |
| [`step126_tasks.py`](step126_tasks.py), [`step126_geometry.py`](step126_geometry.py) | Synthetic task fixtures and packed scoring used by constructive studies |
| [`step127_policies.py`](step127_policies.py) | Fixed-width comparison policies used by the Step 12.a analysis |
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

The optional `--retirement-budget-bits` uses the unclamped ratio
`b = committed_lut_bits / budget_bits` at the start of each batch.
Retirement adds `b` to its decision score. With `--budget-admission-offset`,
new admissions subtract `b` from their score.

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

The [output inventory](results/README.md) lists saved constructive runs and
reference inputs. The [historical checkout guide](../docs/reports/README.md#historical-checkout)
locates the earlier experiment runners.
