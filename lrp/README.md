# LRP package

Reference implementation of Boolean lookup, routing, and popcount. The `lrp`
package exports the core execution interfaces. Credit and learning functions
are available from their modules.

| Module | Functionality |
| --- | --- |
| [`__init__.py`](__init__.py) | Public package exports |
| [`bitvectors.py`](bitvectors.py) | Packed signal conversion and batch masks |
| [`lut.py`](lut.py) | Scalar and packed LUT evaluation |
| [`program.py`](program.py) | Immutable program definitions, routing, and forward execution |
| [`loss.py`](loss.py) | Masked Hamming loss |
| [`fitting.py`](fitting.py) | Exact local LUT fitting |
| [`datasets.py`](datasets.py) | Complete Boolean datasets and observation masks |
| [`credit.py`](credit.py) | Interventions, individual costs, reverse credit, and nearest inverse targets |
| [`dag_credit.py`](dag_credit.py) | Signed and packed consensus credit, weighted local fitting, and work counters |
| [`dag_oracle.py`](dag_oracle.py) | Exact multi-output intervention credit |
| [`joint.py`](joint.py) | Bounded joint intervention and relational inference |
| [`learning.py`](learning.py) | Frozen-trace fitting and bounded parameter optimization |
| [`overparameterization.py`](overparameterization.py) | Replica expansion, teacher embedding, and fixed output aggregation |
| [`margin.py`](margin.py) | Integer vote objectives and their direct credit masks |
| [`optimization.py`](optimization.py) | Frozen-trace evidence, integer inertia, and transactional acceptance |

## Bit and signal ordering

- In a LUT, table bit `a | (b << 1) | (c << 2)` is the output for inputs `a, b, c`. Table values span `0x00` through `0xFF`.
- In a packed signal, bit `j` is the signal value for example `j`. For instance, `pack([1, 0, 1, 1])` gives `0b1101`.
- In a complete dataset, input `i` on example `j` is `(j >> i) & 1`. Three exhaustive input columns therefore have packed values `0xAA`, `0xCC`, and `0xF0`.
- In a program, signal indices start with external inputs, followed by each cell's output in topological order. Output indices are selected in the declared order.

## Public interfaces

| Interface | Contract |
| --- | --- |
| `batch_mask(batch_size)`, `pack(bits)`, `unpack(signal, batch_size)` | Construct the contiguous low-bit batch mask and convert between packed integers and example-ordered bits. |
| `eval_lut_scalar(table, a, b, c)` | Evaluate one assignment by indexing the table. |
| `eval_lut(table, a, b, c, full_mask)` | Partition a packed batch into eight input patterns and combine the masks for entries set to one. |
| `Cell(table, sources)`, `Program(n_inputs, cells, outputs)` | Construct an immutable LUT cell and a validated feedforward program. |
| `forward(program, packed_inputs, batch_size)` | Return a tuple containing each external input and intermediate signal. |
| `select_outputs(program, signals)` | Select output signals from the complete forward result. |
| `hamming_loss(prediction, target, batch_size, observation_mask=None)` | Count mismatches among observed examples for one output. |
| `total_hamming_loss(predictions, targets, batch_size, observation_mask=None)` | Sum those mismatch counts across outputs using the same observation mask. |
| `fit_lut(a, b, c, w0, w1, existing_table, full_mask)` | Given disjoint zero and one label masks, return the fitted table and minimum local error. |
| `fit_lut_target(a, b, c, target, existing_table, batch_size, observation_mask=None)` | Fit from an ordinary packed target and an optional observation mask. |
| `truth_table_inputs(n_inputs)`, `packed_targets(n_inputs, reference)` | Return packed columns for a complete dataset. The reference receives one scalar bit per input and can return either one bit or a sequence of bits. |
| `observation_mask(batch_size, indices)` | Build a mask from explicit example indices. Repeated indices select the same example. |

## Validation and fitting behavior

Batch sizes are positive integers. Every packed signal and observation mask must fall within the declared batch, even for unobserved examples. Functions taking a `full_mask` require a positive contiguous set of low bits. For loss and fitting, `None` observes all examples and zero observes none. Validation raises `TypeError` for invalid types and `ValueError` for invalid values, dimensions, or routing. Scalar LUT inputs and values passed to `pack` accept integers 0 and 1 or booleans. The packed representation leaves the batch length with the caller so trailing zero bits are retained when unpacking.

Program construction snapshots connectivity and cell sequences as tuples. Cells may reuse source indices, and outputs can select any available signal, including an external input. Programs can have zero outputs. A zero-input program has no signals, since every cell requires three source indices. Constants are ordinary LUTs and still require valid routes.

Each example matches exactly one of the eight masks. For each entry the fitter chooses the label with more matches, so its contribution to the minimum error is the smaller of the two counts. It preserves the existing entry on ties, including unobserved patterns. Opposite labels on separate examples with identical inputs contribute to the same counts. A single example present in both label masks raises an error.

## Credit and parameter interfaces

| Interface | Contract |
| --- | --- |
| [`credit.intervention_forward`](credit.py) | Replay the program with selected packed cell outputs overridden. |
| [`credit.individual_credit`](credit.py) | Return observed zero and one error masks and derived preferences by cell signal index. |
| [`credit.reverse_credit`](credit.py) | Return exact individual costs for active cells on a single-output tree. Repeated slots within one consumer are evaluated together. |
| [`credit.inverse_credit`](credit.py) | Return nearest compatible local targets and ambiguity counts. Pass a seed for randomized tie selection. |
| [`joint.joint_credit`](joint.py) | Enumerate a non-ancestral cut within an assignment budget and report the per-example optimum. |
| [`joint.relational_credit`](joint.py) | Infer and reconstruct a joint optimum for a tree of cut-dependent factors. |
| [`learning.fit_updates`](learning.py) | Fit preference masks on a frozen forward trace, install tables simultaneously, and score the candidate on observed examples. |
| [`learning.parameter_oracle`](learning.py) | Optimize one or two named LUTs within an enumeration budget. The output LUT can be fit analytically when selected. |
| [`learning.replace_tables`](learning.py) | Return a new program with selected LUTs replaced. |

Credit and learning functions that score predictions require one declared
output. Cell indices for interventions, cuts, preferences, and parameter
neighborhoods are absolute signal indices, including the external-input
offset. Preference pairs are ordered as `(wants_zero, wants_one)`.

## DAG credit interfaces

- [`dag_credit.signed_credit`](dag_credit.py) returns a signed integer for each signal and example.
- [`dag_credit.consensus_credit`](dag_credit.py) returns disjoint packed zero and one wishes for each signal.
- [`dag_credit.fit_signed_lut`](dag_credit.py) fits one LUT to weighted evidence and returns the eight pattern totals.
- [`dag_oracle.exact_credit`](dag_oracle.py) returns the exact signed intervention difference for selected cell signals.

These interfaces support more than one declared output. Targets and per-output
masks follow output order. Both backward rules consume a frozen trace from
`forward`.

## Integer optimization interfaces

- [`margin.score_margin`](margin.py) scores hard Boolean errors, incorrect
  votes, and an optional integer vote deficit on a flat population.
- [`margin.margin_supervision`](margin.py) generates per-member labels and
  masks for the existing packed-consensus backward pass.
- [`optimization.entry_evidence`](optimization.py) returns signed popcount
  evidence for each entry of each selected LUT on the frozen trace.
- [`optimization.initialize_state`](optimization.py) attaches zero pressure
  to a Boolean program. [`propose_update`](optimization.py) and
  [`accept_update`](optimization.py) propose and commit or reject the
  full integer-pressure and executable-table update.

Population labels and observation masks follow logical-output order.
Multi-member flat objectives require distinct member signals within
each logical population. Optimizer pressures are kept in trainable
signal order and do not participate in forward execution.
