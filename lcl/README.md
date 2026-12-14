# LCL library

Use `UnifiedProgram`, `TapeProgram`, or `ICLProgram` to load and execute a saved model.
Use `DirectBitLearner` for direct bit updates to an `ICLProgram`.
`UnifiedPlasticity`, `TapePlasticity`, and `ICLLearner` support their respective refinement and constructive learners.
The [experiment inventory](../experiments/README.md) lists the command-line entry points.

| Module | Responsibility |
| --- | --- |
| [unified.py](unified.py) | UD-LCL execution and learning with pre-norm ZoomNorm on the residual count stream |
| [tape.py](tape.py) | DT-LCL execution and learning over appended Boolean features |
| [icl.py](icl.py) | ICL residual composition, frozen training passes, and executable encoding |
| [projection.py](projection.py) | Array-native CountQuant–UnaryCount projections with affine and packed execution |
| [projection_credit.py](projection_credit.py) | ICL projection replacement, receiver, and bit evidence |
| [bit_learning.py](bit_learning.py) | Direct bit learning on frozen traces and shared per-bit readiness updates |
| [refinement.py](refinement.py) | Fixed-slot learning, publication, retirement, and candidate renewal |
| [grouped_refinement.py](grouped_refinement.py) | Joint refinement of a residual hidden unit and direct updates to its stream reader |
| [constructive.py](constructive.py) | Bank encoding, array snapshots, initialization, and packed or affine execution |
| [plasticity.py](plasticity.py) | Bank readiness, publication, retirement, recycling, and renewal |
| [bank_credit.py](bank_credit.py) | Residual vote credit and prospective bit updates |
| [terminal_credit.py](terminal_credit.py) | Shared count CE statistics for classifier proposals, retirement, receiver wishes, and bit development |
| [tape_credit.py](tape_credit.py) | Credit for interventions that change tape export votes or mass |
| [count_loss.py](count_loss.py) | Count cross-entropy, terminal vote and feature gains, and evaluation metrics |
| [adaptation.py](adaptation.py) | Evidence moments, visit-normalized RMS, and additive flip thresholds |
| [scheduling.py](scheduling.py) | Run independent frozen-trace updates on a caller-owned worker pool |
| [readers.py](readers.py) | Trainable CountQuant LUT readers shared across architectures |
| [count_quant.py](count_quant.py) | Count addressing and LUT activation sensitivities |
| [zoom_norm.py](zoom_norm.py) | Standalone integer vote normalization and tied-extrema utility propagation |
| [unary_count.py](unary_count.py) | Trainable unary projections and cached embedding execution |
| [kernels.py](kernels.py), [bitvectors.py](bitvectors.py) | Integer contractions, packed bit operations, and evidence reductions |
| [mnist.py](mnist.py) | MNIST archive decoding and dataset splitting |
