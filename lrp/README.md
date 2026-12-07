# LRP package

| Module | Functionality |
| --- | --- |
| [`__init__.py`](__init__.py) | Public execution and local fitting exports |
| [`bitvectors.py`](bitvectors.py), [`lut.py`](lut.py) | Packed signal conversions and scalar and packed LUT evaluation |
| [`program.py`](program.py) | Immutable feedforward routing, execution, and table replacement |
| [`credit.py`](credit.py) | Packed consensus credit across the forward trace |
| [`optimization.py`](optimization.py) | LUT entry evidence, pressure accumulation, and simultaneous table updates |
| [`architecture.py`](architecture.py) | Layered networks, class populations, routing analysis, and model JSON |
| [`objectives.py`](objectives.py) | Integer class scores, margins, and direct output credit |
| [`training.py`](training.py) | One-epoch training, evaluation, and diagnostics |
| [`mnist.py`](mnist.py) | IDX loading, stratified splits, binarization, and packing |
| [`datasets.py`](datasets.py), [`loss.py`](loss.py), [`fitting.py`](fitting.py) | Exhaustive Boolean examples, Hamming loss, and exact local fitting |

## Bit and signal ordering

- LUT bit `a | (b << 1) | (c << 2)` selects the output for inputs `a, b, c`.
- Packed signal bit `j` corresponds to batch example `j`. For example,
  `pack([1, 0, 1, 1])` gives `0b1101`.
- Signal indices start with the external inputs and continue with cell outputs
  in topological order. Output grouping follows the model's declared order.
- Credit is a pair of disjoint bit masks requesting zero and one. An observation
  mask can select examples independently for each declared output.
- The optimizer associates eight integer pressures with each trainable LUT.
  Model JSON stores executable tables, routes, and inference metadata.
