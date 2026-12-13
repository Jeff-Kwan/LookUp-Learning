# Unified Deep LCL library

| Module | Function |
| --- | --- |
| [unified.py](unified.py) | Train and execute the embedding, integer residual stream, and constructive classifier |
| [constructive.py](constructive.py) | Packed bank representation, initialization, count reads, and exact head gain |
| [plasticity.py](plasticity.py) | Reference–candidate readiness, publication, retirement, and recycling |
| [constructive_scale.py](constructive_scale.py), [adaptation.py](adaptation.py) | Batched count-loss credit, evidence reductions, and additive inertia |
| [count_quant.py](count_quant.py), [unary_count.py](unary_count.py) | Fixed-resolution count readers and trainable unary affine projections |
| [kernels.py](kernels.py), [bitvectors.py](bitvectors.py) | Integer, packed, and grouped numerical operations |
| [unary_head.py](unary_head.py), [mnist.py](mnist.py) | Exact terminal feature credit and MNIST decoding |

Use `UnifiedPlasticity` for training and `UnifiedProgram` to load an exported
executable. See the [experiment inventory](../experiments/README.md) for the
MNIST runner.
