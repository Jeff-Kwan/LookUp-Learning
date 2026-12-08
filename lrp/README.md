# LRP source

| Files | Function |
| --- | --- |
| [`program.py`](program.py), [`lut.py`](lut.py), [`bitvectors.py`](bitvectors.py), [`aggregation.py`](aggregation.py) | Packed Boolean programs and exact lookup and count execution |
| [`dense.py`](dense.py), [`kernels.py`](kernels.py) | Packed dense receiver representation and vectorized exact counts, sensitivities, and entry evidence |
| [`architecture.py`](architecture.py), [`dense_architecture.py`](dense_architecture.py) | Model construction, serialization, and architecture summaries |
| [`behavior.py`](behavior.py), [`learner.py`](learner.py) | Signed FP32 credit, frozen evaluation, and simultaneous executable adaptation |
| [`inertia.py`](inertia.py), [`fitting.py`](fitting.py) | Standard greedy fitting, historical pressure, and analytical sparse LUT fitting |
| [`rewrite11.py`](rewrite11.py), [`oracle11.py`](oracle11.py) | Structured computational proposal policies and the bounded exhaustive synthesis diagnostic |
| [`mnist.py`](mnist.py), [`datasets.py`](datasets.py), [`objectives.py`](objectives.py), [`loss.py`](loss.py) | Example encoding, packed targets, scoring, and Hamming loss |

Use `lrp.learner.build_learner` for the standard dense learner or
`lrp.program.forward` for execution of a packed program. See the
[experiment inventory](../experiments/README.md) for runnable drivers.
