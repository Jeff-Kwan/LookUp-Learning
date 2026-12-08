# LRP package

| Module | Functionality |
| --- | --- |
| [`__init__.py`](__init__.py) | Public execution and local fitting exports |
| [`bitvectors.py`](bitvectors.py), [`lut.py`](lut.py) | Packed signal conversions and scalar and packed LUT evaluation for arities 1–6 |
| [`program.py`](program.py) | Feedforward execution, static operand selectors, fixed nodes, and resolution to selected operand indices |
| [`credit.py`](credit.py) | Packed consensus, majority, and 2:1 supermajority credit across the forward trace |
| [`graded_credit.py`](graded_credit.py) | Packed signed paths, fixed-point directional agreement, and weighted evidence |
| [`coherent.py`](coherent.py) | Conditional LUT profiles and joint table-and-selector proposals |
| [`coherent_diagnostics.py`](coherent_diagnostics.py), [`coherence_study.py`](coherence_study.py), [`hierarchy.py`](hierarchy.py) | Frozen credit, conditional route, instruction-interaction, and reuse probes |
| [`optimization.py`](optimization.py) | Frozen LUT entry and routing evidence, pressure, and simultaneous updates |
| [`architecture.py`](architecture.py) | Layered networks, class populations, routing analysis, and model JSON |
| [`composition.py`](composition.py) | Layered and accumulating operand pools, paired candidate banks, and selected graph summaries |
| [`dense.py`](dense.py), [`dense_architecture.py`](dense_architecture.py) | Packed count-indexed receivers, weighted connection and activation fitting, and dense classifier composition |
| [`dense_diagnostics.py`](dense_diagnostics.py) | Count geometry, functional dependencies, frozen credit, and actual edit replays |
| [`adaptive_diagnostics.py`](adaptive_diagnostics.py), [`interventions.py`](interventions.py) | Exact read-only loss probes, route turnover, and table/route cross-scoring |
| [`mixing.py`](mixing.py) | Fixed input partitions, direct dense scores, and composed encoded mixing blocks |
| [`communication.py`](communication.py) | Grouped and mixed-radix routing, reversible couplings, input retention, and inverses |
| [`aggregation.py`](aggregation.py) | Packed count planes and exact signed sensitivity for threshold, binary, and Gray encoders |
| [`objectives.py`](objectives.py) | Integer class scores, margins, and direct output credit |
| [`objectives105.py`](objectives105.py), [`credit105.py`](credit105.py) | Finite vote interventions, shared classification scoring, and packed graded propagation with optional consumer normalization |
| [`learning105.py`](learning105.py), [`adaptation105.py`](adaptation105.py) | Graded training batches, mixer edit selection, and conditional activation fitting from frozen input traces |
| [`centered105.py`](centered105.py), [`diagnostics105.py`](diagnostics105.py) | Matched fixed-threshold initialization and read-only proposal diagnostics |
| [`training.py`](training.py) | One-epoch training, evaluation, and diagnostics |
| [`diagnostics.py`](diagnostics.py) | Frozen evidence comparison, representation probes, and same-batch loss changes |
| [`encoding_diagnostics.py`](encoding_diagnostics.py) | Encoding distinctness, pivotal credit, and joint vote cancellation probes |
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
- The optimizer associates one integer pressure with each truth-table entry or enabled selector.
  Model JSON stores executable tables, routes, fixed operations, and architecture metadata.

- [`kernels106.py`](kernels106.py), [`credit106.py`](credit106.py), [`optimizer106.py`](optimizer106.py), and [`learning106.py`](learning106.py) implement regular dense array execution, graded learning, and executable pressure transitions.

- [`standard107.py`](standard107.py) exposes the standard dense learner. [`composition107.py`](composition107.py) adds exact sequential identity and explicit XOR pathways. [`prefix107.py`](prefix107.py) contains the ranked-prefix reference.
