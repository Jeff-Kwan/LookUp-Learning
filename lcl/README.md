# LRP source

| Files | Function |
| --- | --- |
| [`program.py`](program.py), [`lut.py`](lut.py), [`bitvectors.py`](bitvectors.py), [`aggregation.py`](aggregation.py) | Packed Boolean programs and exact lookup and count execution |
| [`dense.py`](dense.py), [`kernels.py`](kernels.py) | Packed dense receiver representation and vectorized exact counts, sensitivities, and entry evidence |
| [`architecture.py`](architecture.py), [`dense_architecture.py`](dense_architecture.py) | Model construction, serialization, and architecture summaries |
| [`behavior.py`](behavior.py), [`learner.py`](learner.py) | Signed FP32 credit, frozen evaluation, and simultaneous executable adaptation |
| [`unary_head.py`](unary_head.py) | Dense unary class projection and exact final-feature interventions |
| [`inertia.py`](inertia.py), [`fitting.py`](fitting.py), [`statistical.py`](statistical.py) | Greedy mixer fitting, analytical LUT fitting, ordinary and statistical evidence transition |
| [`rewrite11.py`](rewrite11.py), [`oracle11.py`](oracle11.py) | Structured computational proposal policies and the bounded exhaustive synthesis diagnostic |
| [`mnist.py`](mnist.py), [`datasets.py`](datasets.py), [`objectives.py`](objectives.py), [`loss.py`](loss.py) | Example encoding, packed targets, scoring, and Hamming loss |

Use `lrp.learner.build_programmable_classifier` and
`ArrayTrainer(model, conditional=True)` to train programmable receiving LUTs.
Use `lrp.program.forward` to execute a packed program. The Step 11
`lrp.learner.build_learner` builder provides the fixed-threshold reference. See the
[experiment inventory](../experiments/README.md) for runnable drivers.
