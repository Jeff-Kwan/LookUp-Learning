# LCL source

| Files | Function |
| --- | --- |
| [`architecture.py`](architecture.py), [`program.py`](program.py), [`dense.py`](dense.py) | Build, serialize, and execute packed networks of unary mixers and receiving LUTs |
| [`kernels.py`](kernels.py), [`aggregation.py`](aggregation.py), [`bitvectors.py`](bitvectors.py) | Exact integer counts, packed operations, sensitivities, and grouped evidence |
| [`count_quant.py`](count_quant.py) | Integer mapping from raw votes to fixed-resolution LUT addresses |
| [`unary_count.py`](unary_count.py) | Reusable trainable unary LUT sum: exact affine counts, input wishes, batched evidence moments, and deterministic accumulator updates |
| [`surrogate.py`](surrogate.py) | Cached raw-count slopes for adaptive and narrow surrogate mixer credit |
| [`residual.py`](residual.py) | Compose constructive LCL blocks with integer majority voting, VoteNorm, and smoothed voting-proportion credit |
| [`unified.py`](unified.py) | Single-count residual streams, trainable CQLUT readers, packed inference, and count- and mass-aware constructive credit |
| [`tirn.py`](tirn.py) | Ternary integer residual execution, packed inference, and deterministic constructive training |
| [`connectivity.py`](connectivity.py) | Residual, persistent, and coupling traces with exact local Boolean sensitivities and additive graph credit |
| [`unary_head.py`](unary_head.py), [`behavior.py`](behavior.py) | Unary class readout, cross-entropy, and hard- and soft-target finite-intervention evidence |
| [`learner.py`](learner.py), [`inertia.py`](inertia.py) | Array trainer, ordinary pressure, conditional receiving fits, and simultaneous updates |
| [`adaptation.py`](adaptation.py), [`statistical.py`](statistical.py) | Global scaled example moments, reproducible commitment, and the receiving-only reference |
| [`constructive_transactions.py`](constructive_transactions.py) | Frozen correction support, exact deletion scoring, and consolidation previews |
| [`plasticity.py`](plasticity.py) | Reference-to-candidate gains, readiness, prospective refinement, and retirement recycling |
| [`constructive_scale.py`](constructive_scale.py), [`semantic_consolidation.py`](semantic_consolidation.py) | Batched candidate credit, stable count and raw-softmax decisions, and incremental exact consolidation |
| [`constructive.py`](constructive.py), [`consolidation.py`](consolidation.py) | Shallow additive executables, prospective evidence, and exact score-preserving width reduction |
| [`stability.py`](stability.py) | Provisional objective evaluation and checkpointable staged commitment for statistical updates |
| [`receiving_basis.py`](receiving_basis.py) | Invertible receiving-table coefficient bases, grouped evidence, and LUT compilation |
| [`sign_history.py`](sign_history.py) | Graded current evidence, uint64 sign history, and sign-only historical adaptation |
| [`objectives.py`](objectives.py), [`mnist.py`](mnist.py) | Packed class scoring and MNIST loading and encoding |

Build a model with `lcl.build_programmable_classifier` for packed execution
or use `lcl.learner.build_learner` for NumPy training. The
[experiment inventory](../experiments/README.md) describes the runnable driver.
