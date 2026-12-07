# LRP package

| Module | Functionality |
| --- | --- |
| [`__init__.py`](__init__.py) | Public execution and local fitting exports |
| [`bitvectors.py`](bitvectors.py), [`lut.py`](lut.py) | Packed signal conversions and scalar and packed LUT evaluation for arities 1–6 |
| [`program.py`](program.py) | Feedforward routing for LUTs and fixed thresholds, execution, and table replacement |
| [`credit.py`](credit.py) | Packed consensus credit across the forward trace |
| [`optimization.py`](optimization.py) | LUT entry evidence, pressure accumulation, and simultaneous table updates |
| [`architecture.py`](architecture.py) | Layered networks, class populations, routing analysis, and model JSON |
| [`mixing.py`](mixing.py) | Fixed input partitions, direct dense scores, and composed encoded mixing blocks |
| [`aggregation.py`](aggregation.py) | Packed count planes, threshold masks, and exact pivotal sensitivity |
| [`objectives.py`](objectives.py) | Integer class scores, margins, and direct output credit |
| [`training.py`](training.py) | One-epoch training, evaluation, and diagnostics |
| [`diagnostics.py`](diagnostics.py) | Frozen evidence comparison, representation probes, and same-batch loss changes |
| [`mnist.py`](mnist.py) | IDX loading, stratified splits, binarization, and packing |
| [`datasets.py`](datasets.py), [`loss.py`](loss.py), [`fitting.py`](fitting.py) | Exhaustive Boolean examples, Hamming loss, and exact local fitting |

## Bit and signal ordering

- Input slot `i` supplies bit `i` of the truth-table address.
- Packed signal bit `j` corresponds to batch example `j`. For example,
  `pack([1, 0, 1, 1])` gives `0b1101`.
- Signal indices start with the external inputs and continue with cell outputs
  in topological order. Output grouping follows the model's declared order.
- Credit is a pair of disjoint bit masks requesting zero and one. An observation
  mask can select examples independently for each declared output.
- The optimizer associates one integer pressure with each truth-table entry.
  Model JSON stores executable tables, routes, fixed cutoffs, and inference metadata.
