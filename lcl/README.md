# LCL library

Use `UnifiedProgram` or `TapeProgram` to load and execute a saved model.
`UnifiedPlasticity` and `TapePlasticity` coordinate training on their respective traces.
The [experiment inventory](../experiments/README.md) lists the command-line entry points.

| Module | Responsibility |
| --- | --- |
| [unified.py](unified.py) | UD-LCL execution and learning over the shared residual count stream |
| [tape.py](tape.py) | DT-LCL execution and learning over appended Boolean features |
| [constructive.py](constructive.py) | Bank encoding, array snapshots, initialization, and packed or affine execution |
| [plasticity.py](plasticity.py) | Bank readiness, publication, retirement, recycling, and renewal |
| [bank_credit.py](bank_credit.py) | Candidate interventions, residual vote credit, and prospective bit updates |
| [tape_credit.py](tape_credit.py) | Credit for interventions that change tape export votes or mass |
| [count_loss.py](count_loss.py) | Count cross-entropy, terminal vote and feature gains, and evaluation metrics |
| [adaptation.py](adaptation.py) | Evidence moments, visit-normalized RMS, and additive flip thresholds |
| [scheduling.py](scheduling.py) | Run independent frozen-trace updates on a caller-owned worker pool |
| [readers.py](readers.py) | Trainable CountQuant LUT readers shared by both architectures |
| [count_quant.py](count_quant.py), [binary_vote.py](binary_vote.py) | Count addressing, strict majority, and activation sensitivities |
| [unary_count.py](unary_count.py) | Trainable unary projections and cached embedding execution |
| [kernels.py](kernels.py), [bitvectors.py](bitvectors.py) | Integer contractions, packed bit operations, and evidence reductions |
| [mnist.py](mnist.py) | MNIST archive decoding and dataset splitting |
