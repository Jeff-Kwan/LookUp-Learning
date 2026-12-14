# ICL library

Use `ICLProgram` to initialize a network or load a saved executable.
`DirectBitLearner` updates each bit from a signed readiness accumulator.
See the [experiment inventory](../experiments/README.md) for training runners.

| Module | Responsibility |
| --- | --- |
| [zoom_norm.py](zoom_norm.py) | Integer normalization and tied-extrema backward credit |
| [cqlut.py](cqlut.py) | CountQuant addressing, Boolean LUT reads, surrogate sensitivities, and addressed bit credit |
| [unary_count.py](unary_count.py) | Unary LUT initialization, affine and packed execution, input wishes, and addressed bit credit |
| [icl.py](icl.py) | Residual composition, forward traces, and executable encoding |
| [count_loss.py](count_loss.py) | Count cross-entropy, and exact classifier bit credit |
| [adaptation.py](adaptation.py) | Shared evidence moment reductions and visit-normalized RMS scaling |
| [bit_learning.py](bit_learning.py) | Direct bit updates and readiness state |
| [kernels.py](kernels.py) | Packed bit operations and address reductions |

```python
from icl import DirectBitLearner, ICLProgram

program = ICLProgram.initialize(inputs=784, classes=10, blocks=1)
learner = DirectBitLearner(program)
learner.step(binary_inputs, labels, threshold=1.0)
scores = learner.network.forward(binary_inputs, packed=True).scores
```
