# Investigation reports

Keep a separate report for each major investigation step. Include its methods,
reproduction commands, observations, and limitations in the step report.

## Quest 1

- [Step 1 Lookup, Routing, and Popcount](step01-lookup-routing-popcount.md)
- [Step 2 Global Credit Assignment](step02-global-credit-assignment.md)
- [Step 3 General DAG Learning](step03-general-dag-learning.md)
- [Step 4 Overparameterization and Discrete Effective Smoothness](step04-overparameterization.md)
- [Step 5 Native Discrete Optimization](step05-native-discrete-optimization.md)

## Quest 2

- [Step 5.5 Consolidation and MNIST Migration](step05-5-consolidation-mnist.md)
- [Step 6 Dense Programmable Mixing](step06-dense-programmable-mixing.md)
- [Step 7 Programmable Communication and Information Preservation](step07-programmable-communication.md)
- [Step 8 Generalized Credit and Adaptive Computational Composition](step08-generalized-credit.md)
- [Step 9 Coherent Programmable Learning](step09-coherent-programmable-learning.md)
- [Step 10 Dense Programmable Transformations](step10-dense-programmable-transformations.md)
- [Step 10.5 Graded Supervision and Coherent Dense Adaptation](step10-5-dense-graded-adaptation.md)
- [Step 10.6 — Computational consolidation and evidence reconciliation](step10-6-computational-consolidation.md)
- [Step 10.7 — Methodological consolidation, parallel optimization, and deep credit](step10-7-methodological-consolidation.md)
- [Step 11 Computational Rewrite Synthesis and Functional Optimization Geometry](step11-computational-rewrite-synthesis.md)
- [Step 12 Programmable LUT Layers and Statistical Learning Evidence](step12-programmable-lut-learning.md)
- [Step 12.1 LCL Architectural Consolidation and Numerical Cleanup](step12-1-lcl-consolidation.md)

## Quest 3

- [Step 12.2 Minimal LCL Learning and Statistical Evidence](step12-2-minimal-lcl-learning.md)
- [Step 12.3 Efficient Statistical Learning and Computational Composition](step12-3-efficient-learning-and-composition.md)
- [Step 12.4 Boolean Learning Geometry, Shallow Scaling, and Compositional Learning](step12-4-boolean-learning-geometry.md)
- [Step 12.5 Collective Learning Stability and Computational Interference](step12-5-collective-learning-stability.md)
- [Step 12.6 Effective Smoothness and the Dynamics of Programmable Learning](step12-6-effective-smoothness.md)
- [Step 12.7 Behavior-Centric Learning and Computational Refinability](step12-7-behavior-centric-learning.md)
- [Step 12.a Constructive LCL Learning and Semantic Consolidation](step12-a-constructive-lcl-learning.md)
- [Step 12.b Constructive Learning on MNIST](step12-b-constructive-mnist.md)
- [Step 12.c Independent Discovery and Objective-Aware Program Growth](step12-c-independent-discovery.md)
- [Step 12.d Continuous Computational Plasticity](step12-d-continuous-plasticity.md)
- [Step 12.d Synthetic Recycling](step12-d-synthetic-recycling.md)
- [CountQuant and Fixed-Resolution Receiving LUTs](count-quant.md)
- [Adaptive Surrogate Mixer Credit](adaptive-surrogate-mixer-credit.md)
- [Step 12.e Compositional LCL with Integer Residual Votes](step12-e-residual-lcl.md)
- [Unary–Count Projection Implementation](unary-count-projection.md)
- [TIRN implementation and first MNIST comparison](tirn-mnist.md)
- [Shallow Additive LCL with Softmax and Count Cross-Entropy](shallow-additive-objectives.md)

## Quest 4

- [Unified Deep LCL initial benchmark archive](unified-deep-lcl.md)
- [Step 12.f Unified Deep LCL](step12-f-unified-deep-lcl.md)
- [UD-LCL runtime optimization](udlcl-runtime-optimization.md)
- [UD-LCL computational optimization](udlcl-computational-optimization.md)
- [Step 12.g Dense Tape LCL](step12-g-dense-tape-lcl.md)
- [Step 13.1 Unified LCL depth on MNIST](step13-1-unified-lcl-depth.md)

## Integer Count LookUp

- [Step 14 Refinement Learning of Integer Count LookUp Networks](step14-integer-count-lookup.md)
- [Step 14.1 Direct Bit Learning in ICL](step14-1-direct-bit-learning.md)

The [figure index](figures/README.md) links to the plots used in the reports.

## Historical checkout

Revision `e72355a` contains the pre-consolidation LCL runners, including
ICL refinement, UD-LCL, and DT-LCL. The [source snapshot](../../archive/README.md)
preserves that generation of the library. Use a separate checkout of the
revision to run its historical commands. Pass the local MNIST cache via
`--data-dir` for runners that load MNIST.

Commit `6db5917` contains the older constructive, residual LCL, and TIRN implementations before the UD-LCL-only cleanup. Use the matching Git tag for earlier study versions. From the
repository root, clone the tag into a separate directory.

```sh
git clone --branch step05-research . /tmp/lcl-step05
```

Replace `step05-research` with the tag for your report, then open the
report in that checkout to follow its original source links. To read one
archived file from the current checkout, use
`git show step05-research:lrp/credit.py`. The
[experiment archive index](../../experiments/results/README.md) links the
saved outputs available here.

| Steps | Research tags, in step order |
| --- | --- |
| 1–5 | `step05-research` |
| 5.5 | `step05-5-research` |
| 6–9 | `step06-research`, `step07-research`, `step08-research`, `step09-research` |
| 10, 10.5, 10.6, 10.7 | `step10-research`, `step105-research`, `step106-research`, `step107-research` |
| 11, 12 | `step11-research`, `step12-research` |
| 12.1–12.4 | `step121-research`, `step122-research`, `step123-research`, `step124-research` |
| 12.5–12.7 | `step125-research`, `step126-research`, `step127-research` |
| 12.a | `step12a-research` |
| 12.b | `step12b-research` |
| 12.c | `step12c-research` |
| 12.d | `6db5917` |

Step 12.1 also uses `step121-architecture-reference` for its intermediate
equivalence reference.

Return to the [documentation index](../README.md).
