# Step 12.f — Unified Deep LCL

Unified Deep LCL (UD-LCL) carries one integer count per residual coordinate and one shared count mass. The same two operations, Unary–Count and a 16-entry count-addressed LUT, implement the trainable embedding, residual branches, and constructive classifier. In the corrected five-epoch MNIST runs, depth 4 achieved the highest validation accuracy and lowest validation loss. Depth 1 came within 0.84 percentage points of its validation accuracy with 41% of its training wall time.

## How the design evolved

[Step 12.e](step12-e-residual-lcl.md) carried separate one- and zero-vote counts. Binary Vote converted each pair to a bit, and VoteNorm capped its mass. Its first runs showed that a constructive block could learn and that bypassing it could destroy useful computation. Stacking more blocks still degraded both training and validation accuracy. The follow-ups varied the fixed votes assigned to each input, the mass cap, and the Binary Vote surrogate. The smoothed voting proportion supplied credit beyond the immediate majority boundary, but the architecture still required separate choices for the initial mass, the cap, and the Binary Vote derivative.

Replacing fixed input votes with a random mixer separated the embedding from pixel identity. The frozen mixer left the representation fixed and, in the recorded run, every coordinate hit the VoteNorm cap. A trainable sparse embedding improved the earlier residual model substantially. Restoring that learned embedding to its initial values with the trained banks held fixed reduced validation accuracy to near chance. The important result was that the input mapping itself had to learn. The fixed unary classifier and the constructive LCL head were both explored. UD-LCL retains the constructive head so that its class-vote functions can be acquired, refined, and retired under the terminal objective. The [Unary–Count implementation](unary-count-projection.md) supplied the common affine execution and batch evidence reductions for these projections.

[TIRN](tirn-mnist.md) was a separate discrete alternative. It translated unary projections into ternary affine layers, used binary activations and an integer L1 cap, and trained on softmax of integer logits. Its constructive variants demonstrated that the additive learning policy also works with ternary parameters. Their results prompted probes of parameter activity, module turnover, and initialization. UD-LCL carries forward the constructive policy and batched affine computation while using unary LUTs, programmable count readers, and count cross-entropy.

The [first unified benchmark](unified-deep-lcl.md) introduced the single-count stream. It also omitted the trainable embedding at depth 1, extended sparse initialization to bank mixers, and used a surrogate that probed a whole normalized LUT bin on either side. The final configuration trains the embedding at every depth, restricts sparse initialization to the embedding, restores ordinary random bank mixers, and uses the 1%-of-mass surrogate. The results below come from the corrected runs. The corrections were evaluated together on one seed, so their individual effects remain unmeasured.

## Forward execution

A Unary–Count projection assigns a two-entry Boolean table \(U_{ji}\) to each input-output connection. On binary input \(x\), its integer output is

\[
S_j=\sum_i U_{ji}(x_i), \qquad
W_{ji}=U_{ji}(1)-U_{ji}(0),\qquad b_j=\sum_i U_{ji}(0).
\]

This gives the exact affine form \(S=Wx+b\). The vectorized trainer uses this form and inference supports packed integer execution. The MNIST embedding projects 784 input bits onto 256 counts and initializes the mass to \(M=784\). Each embedding connection begins as constant zero or constant one with probability 0.45 each, or as identity or negation with probability 0.05 each. Every entry is trainable.

A count-addressed LUT (CQLUT) reads \(H(s;M)=T[\min(15,\lfloor16s/M\rfloor)]\). All receiving LUTs have 16 trainable entries initialized to a midpoint threshold. A residual block proceeds as follows.

1. A CQLUT reader turns each stream count into a bit using the current mass.
2. A constructive bank maps those bits through Unary–Count mixers and its own CQLUTs. These CQLUTs use the mixer fan-in as their mass.
3. A unary readout emits a 256-coordinate count vector \(V\). With \(w\) published modules in the bank, the skip update is \((S,M)\leftarrow(S+V,M+w)\).

The final stream reader feeds the same kind of bank, whose readout emits ten class counts \(o\). Depth includes this head. The depth-1 model has zero residual banks and still learns its embedding, stream reader, and head. Depths 2 and 4 have one and three residual banks respectively.

## Backward credit and construction

For target \(y\) and \(C\) classes, the terminal loss is \(-\log((o_y+1)/(\sum_c o_c+C))\). The head evaluates exact loss changes for isolated structural proposals. Its downstream wish for a receiver feature is the loss gain from forcing that feature to one versus zero.

Within the network, the count surrogate turns a wish \(q\) into the count sensitivity

\[
G_s=\frac{50q}{M}\big[H(s+0.01M;M)-H(s-0.01M;M)\big].
\]

The probes retain fractional counts through addressing and use endpoint values outside the valid range. A stream reader also contributes \(G_M=-\sum_j G_{s,j}s_j/M\), from differentiating the normalized coordinate. The skip adds the direct downstream sensitivities to the branch sensitivities. Adding a module to a residual block changes the emitted count vector and raises mass by one, so its first-order gain is \(G_S^\top V_{\rm module}+G_M\). Retirement subtracts both contributions. A same-width refinement uses the difference between candidate and reference vote vectors at fixed mass.

Mixer evidence uses the signed count displacement of an addressed LUT-bit flip. Receiving entries collect the ordinary finite-intervention evidence for their addressed bit. The embedding, readers, and prospective bank entries use RMS-normalized signed evidence and additive inertia with retention factor \(1\). Crossing the bit threshold \(0.5\) flips the bit and resets its accumulator. Evidence moments are reduced in batches.

Each bank starts with an empty published program and 64 prospective modules. A candidate is judged against zero for admission or against its own published reference for refinement. RMS-normalized module gain enters an additive readiness accumulator with retention factor \(0.99\) and threshold \(1.0\). At occupancy \(b=\text{published logical bank bits}/500{,}000\), admission uses \(r_{\rm on}-b\), retirement uses \(r_{\rm off}+b\), and same-width refinement uses its unshifted readiness. The occupancy ratio is unclamped. Retired modules can recycle into the prospective pool. Weak prospects can be refreshed by reflected stochastic replacement. Parameter flips and structural threshold decisions are deterministic given their evidence.

## Corrected MNIST results

The runs used the binarized 55,000/5,000 train/validation split, seed 42, batch size 512, and the same data order for five epochs. The 500,000-bit budget applies independently to each bank. Logical model bits below include the embedding and trainable stream readers. The final entry in each width list is the output head.

| Depth | Train accuracy | Validation accuracy | Train CE | Validation CE | Bank widths | Logical bits | Training wall time | CPU time |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 1 | 91.43% | 90.78% | 0.82749 | 0.84207 | [104] | 462,496 | 52.2 s | 43.0 s |
| 2 | 90.68% | 89.58% | 0.83357 | 0.85339 | [44, 106] | 513,448 | 80.9 s | 71.3 s |
| 4 | 92.94% | 91.62% | 0.79213 | 0.81319 | [21, 28, 38, 114] | 570,744 | 126.2 s | 117.5 s |

Training wall time excludes evaluation. CPU time includes evaluation and the per-epoch packed execution check. The three runs executed concurrently.

| Depth | Commits | Retirements | Refinements | Prospective bank bit flips | Embedding bit flips | Reader bit flips |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117 | 13 | 117 | 134,291 | 454,400 | 5,978 |
| 2 | 162 | 12 | 115 | 286,617 | 554,585 | 10,724 |
| 4 | 213 | 12 | 125 | 634,708 | 629,516 | 18,109 |

All retirements occurred in the heads. The three depth-4 residual banks made 21, 28, and 38 commits, with 2, 3, and 8 same-width refinements. The runs recorded actions and reader-credit diagnostics. Inertia and readiness distributions were unavailable.

Depth 1 led validation through epoch 3 and depth 4 led in epochs 4 and 5. Depth 2 trailed depth 1 in both training and validation accuracy at epoch 5, so its deficit in this run was already present on the training split. Depth 4's best fit came with three additional banks and more total parameters. The depth comparison therefore measures the deployed configurations together with their learned capacity. It leaves depth effects at matched capacity, seed variance, and the contribution of each residual branch open.

## Reproduction and artifacts

From the repository root, choose a fresh output directory. The command below runs the three depths sequentially, so wall times can differ from the concurrent run.

```sh
destination=$(mktemp -d artifacts/unified-lcl-step12f-XXXXXXXX)
for depth in 1 2 4; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
    --depth "$depth" --epochs 5 --budget 500000 --destination "$destination"
done
```

The corrected implementation passed 227 repository tests before the rerun. The trainer also compared packed and affine inference logits on 64 validation examples at every saved epoch.

- [Depth 1 metrics](../../experiments/results/step12f/corrected-depth-1-metrics.json) and [executable](../../experiments/results/step12f/corrected-depth-1-model.json.gz)
- [Depth 2 metrics](../../experiments/results/step12f/corrected-depth-2-metrics.json) and [executable](../../experiments/results/step12f/corrected-depth-2-model.json.gz)
- [Depth 4 metrics](../../experiments/results/step12f/corrected-depth-4-metrics.json) and [executable](../../experiments/results/step12f/corrected-depth-4-model.json.gz)
