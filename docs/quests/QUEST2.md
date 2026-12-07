# Quest 2 — Can Boolean programs learn from real data?

Quest 2 begins at Step 5.5, when the investigation moves from synthetic Boolean teachers to MNIST. The first question is whether the learning rule developed on known programs can discover useful features in real observations with held-out examples. [Quest 1 covers Steps 1–5](QUEST1.md).

## Step 5.5 — Consolidation and MNIST migration

Step 5.5 changed the evidence source. Earlier runs revisited a fixed Boolean dataset drawn from a known teacher. On MNIST the teacher and its routing are unknown. Each minibatch contains fresh examples, and held-out validation measures statistical generalization. A repeated executable state can still carry pressure into a different minibatch, so repeating a state has a different meaning here. The protocol uses all 55,000 training examples once and keeps pressure across the entire epoch.

The learning path is packed consensus, popcount evidence, and unconditional simultaneous integer inertia. The Step 5 run replayed exactly after consolidation. Immediate fitting remains an ablation through threshold one. Robust one-vs-all carries forward the old objective, with nine negative populations for each positive one. Direct multiclass margin rewards the correct class relative to its strongest rival. Its per-vote credit is the exact integer loss change when that vote alone changes. Hidden credit still uses the same local approximation through reconvergent paths.

On the three paired MNIST starts, multiclass with weak inertia finished ahead of immediate fitting and robust one-vs-all. The seed-42 weak model reached 18.98% validation accuracy and 18.67% on the official test after selection. Its updates averaged roughly 1,087 table flips, compared with 2,895 under immediate fitting. One-vs-all cut its own margin deficit substantially and at one checkpoint predicted the same digit for all 5,000 validation examples. Even the strongest principal model concentrated its predictions on a few classes. Most hidden cells received requests during training, while fewer than half of their table entries received nonzero evidence on the average batch. That separates broad credit arrival from a useful, stable update at the parameter level.

A single wider model reached 25.62% validation after the epoch. It drew a new graph and initialization at that width and the seed-42 result supplies a starting point for a controlled architecture study. The teacher experiments' question about the advantage of redundancy at equal compute remains open. [Step 5.5 report](../reports/step05-5-consolidation-mnist.md)

## Where we are consolidating

| Decision | Role in the next experiments |
| --- | --- |
| **Executable model** | Three-input LUTs, fixed routing, packed forward execution, and integer class populations. A plain layered network with uniform LUT tables gives an architecture reference for comparisons. |
| **Learning rule** | Use one frozen trace per minibatch, packed consensus and simultaneous entry updates. Compare weak inertia with threshold-one immediate fitting. Compare direct multiclass against robust one-vs-all on paired starts. |
| **Evaluation** | Start from the untrained model and a majority-class baseline. Record validation accuracy, margins, ties, and credit and flip dynamics across the epoch. Freeze a validation-based selection before opening the official test split. |
| **Research archive** | Use the Step 1–5 Git checkpoint for the activation oracles, guarded and layer-wise schedules, search baselines, and teacher replication experiments. |
