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
- [Step 10.6 — Computational consolidation and evidence reconciliation](step10-6-computational-consolidation.md) documents the array learner, numerical and optimizer comparisons, and reproduction commands.
- [Step 10.7 — Methodological consolidation, parallel optimization, and deep credit](step10-7-methodological-consolidation.md) documents the numerical, allocation, depth, and initialization comparisons and the selected learner.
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

The [figure index](figures/README.md) links to the plots used in the reports.

## Historical checkout

The sources and runners behind Steps 1–5 are available at the
`step05-research` Git tag. Create a historical checkout from the repository root.

```sh
git clone . /tmp/lrp-steps-1-5
git -C /tmp/lrp-steps-1-5 checkout --detach step05-research
```

For Step 5.5, use the tag `step05-5-research`.

```sh
git clone . /tmp/lrp-step05-5
git -C /tmp/lrp-step05-5 checkout --detach step05-5-research
```

Steps 6–9 are available at `step06-research`, `step07-research`,
`step08-research`, and `step09-research`. Use the source links and commands inside the matching checkout. The
[experiment archives](../../experiments/results/README.md) contain their saved
outputs.

Use `step10-research`, `step105-research`, `step106-research`, and
`step107-research` for Steps 10 through 10.7. Use `step11-research` and `step12-research` for Steps 11 and 12.
Use `step125-research` for Step 12.5.
Use `step126-research` for Step 12.6 and `step127-research` for Step 12.7.
Use `step12a-research` for the constructive LCL milestone.
Use `step12b-research` for constructive MNIST learning.
Use `step12c-research` for independent discovery and program transactions on MNIST.
Use `step124-research`, `step123-research`, and `step122-research` for Steps 12.4, 12.3, and 12.2. Use `step121-research` for the LCL consolidation and
`step121-architecture-reference` for its intermediate equivalence reference. Start with the matching
report inside each checkout to access its source links and reproduce its commands.

Return to the [documentation index](../README.md).
