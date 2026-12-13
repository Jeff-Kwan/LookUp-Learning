# Step 12.d — Signed recycling on seven synthetic tasks

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

The tanh experiments below record historical configurations. The current training code uses additive accumulators.

The MNIST formulation transferred to all seven finite learning problems. Majority and parity reached exact accuracy on every seed. Interval and nonmonotonic count had occasional endpoint errors. The overlapping teacher stayed short of exact recovery. Both regression fits came within about 2% of the RMSE imposed by the thermometer encoding.

## Protocol

Every run started with an empty active executable and reused the existing 64-point task definition. Each update saw the entire domain. The Boolean tasks used all six-bit input patterns, and the numeric tasks used the existing 15-threshold thermometer encoding and original probability targets. We used seeds 42, 43, and 44. The initial ten updates checked that full-domain CE improved over the empty classifier before extending a run to 300 updates. All 21 runs passed that check.

The learner used 64 independently developing candidates, recurrent signed tanh readiness, ReLU transition probabilities, H=2 inertia on prospective parameters, sampled retirement, and recycling with zero readiness and parameter history at re-entry. Both classification and regression optimized count-normalized cross-entropy. For regression, the learner used the target probability of each class to weight its exact log-probability change. The domains were fully observed, so the results measure fitting on the finite specifications.

## Boolean classification

| Task | Correct at update 300, seeds 42 / 43 / 44 | First 64/64, seeds 42 / 43 / 44 | Seed 42 CE | Seed 42 active width |
| --- | ---: | ---: | ---: | ---: |
| Majority | 64 / 64 / 64 | 12 / 19 / 12 | .05292 | 40 |
| Interval | 64 / 63 / 64 | 54 / 173 / 110 | .13715 | 49 |
| Parity | 64 / 64 / 64 | 7 / 8 / 15 | .11157 | 8 |
| Nonmonotonic count | 64 / 60 / 64 | 24 / — / 156 | .19481 | 11 |
| Overlapping teacher | 61 / 63 / 62 | — / — / — | .20109 | 66 |

- **Majority** puts the boundary at a single count. For seed 42 the mean positive-class probability jumps from .049 at count 3 to .924 at count 4. All 40 final modules either abstain in their relative class vote or favor the correct class on every input.
- **Parity** fit fastest even though neighboring counts have opposite labels. An ordinary programmable receiving table can alternate across count addresses. A mixer that counts all six bits, including any complemented subset, preserves parity up to a fixed sign. In seed 42, seven of the eight final modules each independently voted for the correct parity class across all 64 inputs. This run retired no modules, so its quick discovery did not depend on recycling.
- **Interval and nonmonotonic count** require selecting several count addresses. They were representable, but confidence and classification were less uniform. In the seed-42 interval model, the two rejected endpoint counts averaged positive-class probabilities .467 and .400, closer to the boundary than the interior accepted counts. Seed 43 reached 64/64 once and finished with one tie error. Nonmonotonic seed 43 peaked at 61/64 and finished at 60/64.
- **Overlapping teacher** requires distinguishing permutations with the same total count. The best predictor using only the total count gets 43/64. These runs finished at 61–63/64, which demonstrates that they used information about which bits were on. The seed-42 model gave three false positives with scores 10/13, 10/15, and 6/7 for classes 0/1. The remaining errors are real vote disagreements, while the available teacher shows exact fitting is representable.

Objective and classification performance can diverge under turnover. For interval seed 43, the epoch-end classifier at update 300 had lower CE (.13216) than the seed-42 perfect classifier (.13715), even though it made one more top-one error. In a stochastic presence learner, first exact fit and terminal exact fit are distinct measurements.

## Numeric regression

| Task | RMSE at update 300, seeds 42 / 43 / 44 | Encoding-only RMSE floor | Seed 42 excess CE | Seed 42 active width |
| --- | ---: | ---: | ---: | ---: |
| Triangle | .03596 / .03620 / .03593 | .03549 | .00639 | 50 |
| Shifted sinusoid | .04008 / .04021 / .04027 | .03964 | .00652 | 80 |

The 64 scalar samples collapse to 16 distinct input codes. Every executable must make one prediction per code. Predicting each code's mean target gives the RMSE floor even if those means could be represented exactly. The remaining gap to that floor is small across all three seeds. In seed 42, triangle predictions ranged from .048 to .933 and sinusoid predictions from .021 to .980. The plot shows the fitted stair-step shape and why errors persist between points sharing each code. Excess CE is measured above the per-example target entropy, which is why the raw CE of a good soft-target fit stays well above zero.

![Boolean learning curves, regression RMSE with dotted encoding floors, and the seed-42 numerical fits](figures/step12d-synthetic.png)

## Turnover and verification

For seed 42, the retired and recycled counts were 18 for majority, 23 for interval, zero for parity, 7 for nonmonotonic count, 25 for the overlapping teacher, 6 for triangle, and 20 for shifted sinusoid. Every retirement was recycled. These runs test the whole formulation. They do not isolate the effect of recycling from the statistical parameter update or the presence rule.

Every run checked all 64 final score rows against a separate packed execution of the archived Boolean program. The archive (historical path `experiments/results/step12d/synthetic/README.md`) contains all 21 full trajectories and checkpoint states.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 43 44; do
    python -m experiments.step12d_synthetic --seed "$seed" --updates 300
done
~~~

## Unified additive accumulator on synthetic tasks

Both learners start empty and see the full 64-point domain on each update. The comparison uses seeds 42, 43, and 44, a budget of 300 updates, and the existing ten-update loss check. The unified runs use the default additive settings, including reflected replacement. The historical runs used H=2 bit inertia and signed stochastic module readiness. The comparison describes fit on the finite domains.

| Task | Metric | Historical, seeds 42 / 43 / 44 | Additive, seeds 42 / 43 / 44 | Additive width, seeds 42 / 43 / 44 |
| --- | --- | ---: | ---: | ---: |
| Majority | Correct / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 130 / 113 / 135 |
| Interval | Correct / 64 | 64 / 63 / 64 | 64 / 64 / 64 | 99 / 73 / 76 |
| Parity | Correct / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 23 / 18 / 22 |
| Nonmonotonic count | Correct / 64 | 64 / 60 / 64 | 64 / 64 / 64 | 26 / 19 / 26 |
| Overlapping teacher | Correct / 64 | 61 / 63 / 62 | 63 / 64 / 64 | 87 / 87 / 79 |
| Triangle | RMSE | 0.03596 / 0.03620 / 0.03593 | 0.03675 / 0.03811 / 0.03561 | 64 / 41 / 42 |
| Shifted sinusoid | RMSE | 0.04008 / 0.04021 / 0.04027 | 0.03994 / 0.04036 / 0.03987 | 94 / 95 / 101 |

A final update is shown in parentheses for any early stop. The checkpoints (historical path `experiments/results/step12d/unified/synthetic/README.md`) include every update and the packed score audit.

### Width at first exact Boolean fit

| Task | Historical first width, seeds 42 / 43 / 44 | Additive first width, seeds 42 / 43 / 44 |
| --- | ---: | ---: |
| Majority | 19 / 26 / 13 | 11 / 14 / 18 |
| Interval | 26 / 42 / 39 | 16 / 28 / 31 |
| Parity | 1 / 3 / 4 | 2 / 1 / 2 |
| Nonmonotonic count | 4 / — / 10 | 6 / 11 / 20 |
| Overlapping teacher | — / — / — | 26 / 57 / 74 |

A dash means the learner never reached 64/64 within 300 updates. Among the 11 matched task-seed pairs where both reached exact fit, additive width was smaller in seven. Summed width at first fit was 149 for additive and 187 for historical H=2. Those same runs finished at 741 and 331 modules respectively. These are first exact fits, including visits to 64/64 that did not persist to update 300.

### What growth buys after first exact Boolean fit

Each row compares the first recorded 64/64 checkpoint with update 300. Count cross-entropy and mean true-class vote margin use the full domain. Admissions and retirements count events strictly after that first exact update. Runs that never reached 64/64 have no such window.

| Task | Learner | Seed | First exact update | Width | Count CE | Mean vote margin | Admitted | Retired | Final correct / 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| majority | H=2 | 42 | 12 | 19 → 40 | 0.25829 → 0.05292 | 11.00 → 19.61 | 37 | 16 | 64 |
| majority | H=2 | 43 | 19 | 26 → 54 | 0.30909 → 0.04353 | 11.72 → 25.02 | 57 | 29 | 64 |
| majority | H=2 | 44 | 12 | 13 → 45 | 0.23349 → 0.05511 | 6.53 → 18.73 | 43 | 11 | 64 |
| majority | Additive | 42 | 5 | 11 → 130 | 0.17939 → 0.02032 | 7.75 → 63.52 | 123 | 4 | 64 |
| majority | Additive | 43 | 7 | 14 → 113 | 0.14281 → 0.02348 | 10.19 → 55.78 | 105 | 6 | 64 |
| majority | Additive | 44 | 7 | 18 → 135 | 0.20191 → 0.02188 | 12.31 → 66.97 | 126 | 9 | 64 |
| interval | H=2 | 42 | 54 | 26 → 49 | 0.24099 → 0.13715 | 9.75 → 11.84 | 36 | 13 | 64 |
| interval | H=2 | 43 | 173 | 42 → 55 | 0.18720 → 0.13216 | 10.02 → 13.39 | 23 | 10 | 63 |
| interval | H=2 | 44 | 110 | 39 → 40 | 0.20368 → 0.13957 | 9.81 → 9.91 | 16 | 15 | 64 |
| interval | Additive | 42 | 21 | 16 → 99 | 0.22675 → 0.08400 | 7.88 → 24.78 | 88 | 5 | 64 |
| interval | Additive | 43 | 30 | 28 → 73 | 0.22761 → 0.08078 | 11.56 → 21.36 | 56 | 11 | 64 |
| interval | Additive | 44 | 38 | 31 → 76 | 0.19629 → 0.07545 | 13.45 → 22.05 | 54 | 9 | 64 |
| parity | H=2 | 42 | 7 | 1 → 8 | 0.40547 → 0.11157 | 1.00 → 7.50 | 7 | 0 | 64 |
| parity | H=2 | 43 | 8 | 3 → 7 | 0.23663 → 0.14317 | 2.91 → 5.88 | 4 | 0 | 64 |
| parity | H=2 | 44 | 15 | 4 → 10 | 0.20787 → 0.10908 | 3.45 → 7.92 | 6 | 0 | 64 |
| parity | Additive | 42 | 4 | 2 → 23 | 0.28768 → 0.05735 | 2.00 → 16.00 | 21 | 0 | 64 |
| parity | Additive | 43 | 2 | 1 → 18 | 0.40547 → 0.06899 | 1.00 → 13.00 | 17 | 0 | 64 |
| parity | Additive | 44 | 4 | 2 → 22 | 0.28768 → 0.05297 | 2.00 → 17.50 | 20 | 0 | 64 |
| nonmonotonic | H=2 | 42 | 24 | 4 → 11 | 0.31380 → 0.19481 | 2.47 → 4.12 | 9 | 2 | 64 |
| nonmonotonic | H=2 | 44 | 156 | 10 → 12 | 0.27658 → 0.19845 | 3.59 → 4.16 | 6 | 4 | 64 |
| nonmonotonic | Additive | 42 | 17 | 6 → 26 | 0.24127 → 0.14607 | 3.11 → 6.08 | 21 | 1 | 64 |
| nonmonotonic | Additive | 43 | 21 | 11 → 19 | 0.24758 → 0.13048 | 6.08 → 6.89 | 13 | 5 | 64 |
| nonmonotonic | Additive | 44 | 78 | 20 → 26 | 0.23724 → 0.13018 | 7.14 → 6.89 | 16 | 10 | 64 |
| teacher | Additive | 42 | 28 | 26 → 87 | 0.30491 → 0.16107 | 6.09 → 12.78 | 70 | 9 | 63 |
| teacher | Additive | 43 | 136 | 57 → 87 | 0.24031 → 0.17730 | 9.55 → 12.83 | 34 | 4 | 64 |
| teacher | Additive | 44 | 251 | 74 → 79 | 0.18345 → 0.17828 | 12.83 → 13.30 | 5 | 0 | 64 |

## Fixed threshold with a 10,000-bit antisymmetric budget on synthetic tasks

Both variants start empty and see the complete 64-example domain per update. The runs use the original three seeds (42, 43, 44), a 300-update budget, and the existing check at update 10 for improvement over the empty classifier. Additive uses 0.01 decay for module readiness and zero for bit inertia. Tanh uses scale 0.1 for both and zero explicit decay. Both use fixed midpoint receivers and reflected replacement. The earlier programmable additive results are context; receiver type and budget both differ.

| Task | Measure | Earlier programmable additive | Fixed additive | Fixed tanh |
| --- | --- | ---: | ---: | ---: |
| Majority | Correct / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 |
| Interval | Correct / 64 | 64 / 64 / 64 | 59 / 62 / 58 | 61 / 58 / 63 |
| Parity | Correct / 64 | 64 / 64 / 64 | 63 / 64 / 64 | 63 / 64 / 64 |
| Nonmonotonic count | Correct / 64 | 64 / 64 / 64 | 56 / 56 / 52 | 53 / 53 / 52 |
| Overlapping teacher | Correct / 64 | 63 / 64 / 64 | 63 / 63 / 62 | 62 / 60 / 62 |
| Triangle | RMSE | 0.03675 / 0.03811 / 0.03561 | 0.03632 / 0.03673 / 0.03655 | 0.03642 / 0.03668 / 0.03723 |
| Shifted sinusoid | RMSE | 0.03994 / 0.04036 / 0.03987 | 0.04054 / 0.04102 / 0.04077 | 0.04032 / 0.04159 / 0.04069 |

A final update shown in parentheses indicates an early stop. The following sizes and retirement outcomes are end-of-run totals across seeds unless otherwise indicated.

| Task | Additive bits, seeds 42 / 43 / 44 | Tanh bits, seeds 42 / 43 / 44 | Additive retired / re-admitted | Tanh retired / re-admitted |
| --- | ---: | ---: | ---: | ---: |
| Majority | 1,748 / 1,633 / 1,955 | 1,932 / 1,955 / 2,438 | 26 / 13 | 25 / 13 |
| Interval | 1,932 / 2,208 / 1,955 | 2,185 / 1,863 / 2,116 | 57 / 24 | 72 / 25 |
| Parity | 644 / 621 / 713 | 736 / 874 / 690 | 14 / 7 | 17 / 10 |
| Nonmonotonic count | 460 / 437 / 414 | 552 / 483 / 644 | 7 / 2 | 13 / 1 |
| Overlapping teacher | 1,357 / 1,495 / 1,311 | 1,518 / 1,725 / 1,426 | 46 / 10 | 48 / 15 |
| Triangle | 2,150 / 1,750 / 2,500 | 3,750 / 1,950 / 2,200 | 6 / 3 | 11 / 4 |
| Shifted sinusoid | 4,000 / 3,650 / 3,700 | 4,450 / 3,300 / 3,700 | 10 / 6 | 10 / 6 |

The checkpoints (historical path `experiments/results/step12d/unified/synthetic-antisymmetric-10k/README.md`) include complete per-update histories and packed execution audits.
Peak size across all updates was 4,000 bits for additive and 4,450 bits for tanh. Neither arm crossed the 10,000-bit budget. The offset still affected decisions below budget.

## Fixed threshold with a 50,000-bit antisymmetric budget on synthetic tasks

The 50,000-bit sweep changes only the budget from the 10,000-bit sweep. Both learners start empty and see the full 64-example domain at each update, using seeds 42, 43, and 44 and the same 300-update protocol.

| Task | Measure | Additive 10k → 50k | Tanh 10k → 50k | Additive width at 50k | Tanh width at 50k |
| --- | --- | ---: | ---: | ---: | ---: |
| Majority | Correct / 64 | 64 / 64 / 64 → 64 / 64 / 64 | 64 / 64 / 64 → 64 / 64 / 64 | 67 / 67 / 81 | 83 / 102 / 91 |
| Interval | Correct / 64 | 59 / 62 / 58 → 57 / 62 / 60 | 61 / 58 / 63 → 60 / 59 / 62 | 84 / 82 / 79 | 76 / 85 / 87 |
| Parity | Correct / 64 | 63 / 64 / 64 → 63 / 63 / 64 | 63 / 64 / 64 → 64 / 64 / 64 | 26 / 29 / 25 | 26 / 36 / 27 |
| Nonmonotonic count | Correct / 64 | 56 / 56 / 52 → 52 / 55 / 52 | 53 / 53 / 52 → 52 / 55 / 52 | 19 / 18 / 20 | 17 / 25 / 27 |
| Overlapping teacher | Correct / 64 | 63 / 63 / 62 → 62 / 61 / 63 | 62 / 60 / 62 → 58 / 61 / 61 | 65 / 60 / 63 | 65 / 67 / 62 |
| Triangle | RMSE | 0.03632 / 0.03673 / 0.03655 → 0.03651 / 0.03718 / 0.03692 | 0.03642 / 0.03668 / 0.03723 → 0.03645 / 0.03705 / 0.03667 | 70 / 41 / 44 | 45 / 40 / 46 |
| Shifted sinusoid | RMSE | 0.04054 / 0.04102 / 0.04077 → 0.04054 / 0.04132 / 0.04100 | 0.04032 / 0.04159 / 0.04069 → 0.04068 / 0.04056 / 0.04051 | 91 / 70 / 70 | 97 / 80 / 84 |

| Accumulator | Exact Boolean fits at 10k → 50k | Mean final units at 10k → 50k | Retired at 10k → 50k | Re-admitted at 10k → 50k | Peak bits at 50k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive | 5 → 4 | 56.0 → 55.8 | 166 → 157 | 65 → 54 | 4,550 |
| Tanh | 5 → 6 | 62.2 → 60.4 | 196 → 198 | 74 → 70 | 4,850 |

All entries use seed order 42 / 43 / 44. The checkpoints (historical path `experiments/results/step12d/unified/synthetic-antisymmetric-50k/README.md`) include every update and the packed score audits.

## Fixed and programmable receivers with a 3,000-bit antisymmetric budget

All four arms use the same complete 64-example domains, seeds 42–44, zero bit decay, reflected replacement, and a 300-update budget with the existing update-10 loss check. The fixed arms train mixers and heads with midpoint receivers. The programmable arms also train the receiving LUT. Additive uses module decay 0.01, and tanh uses scale 0.1 with zero explicit decay. Both receiver types are charged the same number of logical LUT bits per module.

| Task | Measure | Fixed additive | Fixed tanh | LUT additive | LUT tanh |
| --- | --- | ---: | ---: | ---: | ---: |
| Majority | Correct / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 |
| Interval | Correct / 64 | 57 / 62 / 61 | 62 / 62 / 58 | 64 / 64 / 64 | 64 / 64 / 64 |
| Parity | Correct / 64 | 64 / 64 / 64 | 63 / 64 / 64 | 64 / 64 / 64 | 64 / 64 / 64 |
| Nonmonotonic count | Correct / 64 | 52 / 54 / 52 | 56 / 52 / 52 | 64 / 64 / 64 | 64 / 64 / 64 |
| Overlapping teacher | Correct / 64 | 63 / 60 / 62 | 63 / 61 / 62 | 63 / 63 / 63 | 63 / 63 / 63 |
| Triangle | RMSE | 0.03737 / 0.03693 / 0.03656 | 0.03665 / 0.03706 / 0.03714 | 0.03601 / 0.03815 / 0.03604 | 0.03574 / 0.03724 / 0.03625 |
| Shifted sinusoid | RMSE | 0.04099 / 0.04206 / 0.04160 | 0.04059 / 0.04090 / 0.04120 | 0.04074 / 0.04078 / 0.04037 | 0.04053 / 0.04050 / 0.04032 |

| Task | Fixed additive units | Fixed tanh units | LUT additive units | LUT tanh units |
| --- | ---: | ---: | ---: | ---: |
| Majority | 68 / 69 / 94 | 78 / 77 / 90 | 95 / 109 / 111 | 112 / 103 / 112 |
| Interval | 73 / 81 / 79 | 79 / 78 / 90 | 78 / 78 / 77 | 97 / 80 / 96 |
| Parity | 24 / 32 / 25 | 28 / 31 / 26 | 21 / 16 / 20 | 20 / 21 / 22 |
| Nonmonotonic count | 15 / 22 / 20 | 17 / 19 / 23 | 19 / 16 / 16 | 25 / 19 / 21 |
| Overlapping teacher | 55 / 52 / 56 | 65 / 65 / 59 | 81 / 75 / 85 | 88 / 87 / 76 |
| Triangle | 43 / 32 / 49 | 45 / 33 / 43 | 58 / 38 / 41 | 58 / 41 / 39 |
| Shifted sinusoid | 62 / 55 / 66 | 71 / 68 / 65 | 72 / 73 / 72 | 76 / 76 / 73 |

| Rule | Exact final Boolean fits | Mean final units | Retired / re-admitted | Runs above 3k at any update | Peak bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed additive | 6 / 15 | 51.0 | 153 / 57 | 2 / 21 | 3,300 |
| Fixed tanh | 5 / 15 | 54.8 | 199 / 71 | 3 / 21 | 3,550 |
| LUT additive | 12 / 15 | 59.6 | 234 / 112 | 3 / 21 | 3,750 |
| LUT tanh | 12 / 15 | 63.9 | 281 / 135 | 3 / 21 | 3,850 |

Per-seed columns use seed order 42 / 43 / 44. The checkpoints (historical path `experiments/results/step12d/unified/synthetic-antisymmetric-3k/README.md`) contain complete update histories and packed score audits.
