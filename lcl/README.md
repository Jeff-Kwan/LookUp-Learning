# LCL source

| Files | Function |
| --- | --- |
| [`architecture.py`](architecture.py), [`program.py`](program.py), [`dense.py`](dense.py) | Build, serialize, and execute sequential programs of unary mixers and receiving LUTs |
| [`kernels.py`](kernels.py), [`aggregation.py`](aggregation.py), [`bitvectors.py`](bitvectors.py) | Exact integer counts, packed operations, sensitivities, and grouped evidence |
| [`unary_head.py`](unary_head.py), [`behavior.py`](behavior.py) | Unary class readout, stable raw-count loss, and finite-intervention evidence |
| [`learner.py`](learner.py), [`inertia.py`](inertia.py) | Array trainer, ordinary pressure, conditional receiving fits, and simultaneous updates |
| [`adaptation.py`](adaptation.py), [`statistical.py`](statistical.py) | Global scaled example moments, reproducible commitment, and the receiving-only reference |
| [`objectives.py`](objectives.py), [`mnist.py`](mnist.py) | Packed class scoring and MNIST loading and encoding |

Build a model with `lcl.build_programmable_classifier` for packed execution
or use `lcl.learner.build_learner` for NumPy training. The
[experiment inventory](../experiments/README.md) describes the runnable driver.
