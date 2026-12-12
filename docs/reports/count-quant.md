# CountQuant and fixed-resolution receiving LUTs

The shallow constructive learner can set the number of receiving entries independently of input width. A receiver counts its unary mixer outputs, then indexes its packed activation table at $\min(K-1,\lfloor Ks/N\rfloor)$ for raw count $s$, input width $N$, and resolution $K$.

The runners initialize a rising midpoint table. A frozen two-entry table has entries 0 and 1 in address order. At an even resolution, the upper half starts at $K/2$, so the output becomes one at the first integer count at or above $N/2$. An exact midpoint tie is high. An odd reduced resolution starts its high half at address $\lfloor K/2\rfloor$, whose bin can straddle the raw midpoint. At full resolution $K=N+1$, the address is exactly $s$ and initialization uses the original raw-count midpoint.

The trace retains raw counts as well as LUT addresses. For a mixer bit edit, the counterfactual evaluates the receiving LUT at the normalized address of the changed count. Raw counts that fall into the same bin can have different sensitivities to an incoming bit edit. Receiving bit interventions and their visit counts use the normalized addresses. The existing readiness, recycling, retirement decision, and terminal count cross-entropy operate on the resulting exact changes.

The budget charges $2N+K+2C$ logical bits per module for $C$ classes. For MNIST this is 1,590 bits at $K=2$, 1,604 at $K=16$, and 2,373 at the original $K=785$. Executables and checkpoints record the resolution when a normalized table is used. Existing full-resolution payloads retain their direct count addressing.

## Verification

Checks cover both endpoint addresses, the midpoint tie for even and odd input widths, equivalence at full resolution, and packed and array execution. On a complete six-input domain, the tests compare mixer, receiving, and outgoing LUT bit evidence and visit-normalized readiness with direct count-loss calculations after each edit. They also check budget accounting and exact resume with a reduced receiver.

The short constructive smoke run below exercised a trainable four-entry LUT on the nonmonotonic count task. It finished at 62/64 with 11 modules after 20 updates, and its score ledger matched packed execution.

```sh
python -m experiments.step12d_synthetic --task nonmonotonic --updates 20 \
  --receiving-entries 4 --retirement-budget-bits 3000 \
  --budget-admission-offset --destination artifacts/step12e-count-quant-smoke
```

## Twenty-epoch MNIST comparison

The trainable 16-entry CountQuant run started empty and used additive reference–candidate learning, seed 42, batch size 512, and a 500,000-bit antisymmetric budget. The saved full-resolution run used the same configuration with a 785-entry receiving LUT. The budget counts the actual receiving bits, so CountQuant receives a smaller budget offset at the same width.

| Receiver | Train / validation accuracy | Train / validation cross-entropy | Active modules / logical bits | Acquisitions / refinements / retirements |
| --- | ---: | ---: | ---: | ---: |
| Full resolution, 785 entries | 87.70% / 87.24% | 1.00621 / 1.01729 | 84 / 199,332 | 97 / 367 / 13 |
| CountQuant, 16 entries | 88.29% / 87.62% | 0.98436 / 0.99753 | 85 / 136,340 | 101 / 373 / 16 |

At epoch 20, CountQuant led by 0.38 percentage points in validation accuracy and used 31.6% fewer bits, with one more module. It reached 86.26% at epoch five, 87.92% at epoch ten, and its peak of 88.08% in epoch 11. Its 1,863 receiving-bit edits exercised trainable activation, and its final checkpoint passed full-split score, packed execution, retirement ledger, and checkpoint round-trip checks.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12d_learning \
  --epochs 20 --batch-size 512 --receiving-entries 16 --retirement-budget-bits 500000 \
  --budget-admission-offset --destination artifacts/step12d-reference-countquant16-500k-20e
```

### Fixed-threshold comparison and learned tables

The matched fixed-midpoint reference–candidate run finished at 88.41% training accuracy and 87.82% validation accuracy, with cross-entropy of 0.91085 and 0.92612. It used 99 modules versus 85 for CountQuant, a difference of 14 modules. It peaked at 88.06% validation accuracy versus 88.08% for CountQuant. The fixed run charged 234,927 logical bits for full-width frozen tables. Encoding those same 99 midpoint receivers with two entries gives 157,410 logical bits, compared with 136,340 for the CountQuant checkpoint. This size estimate applies to the frozen executable. [Fixed-threshold run](step12-d-continuous-plasticity.md#twenty-epoch-fixed-threshold-follow-up)

Of the 85 published CountQuant LUTs, 81 exactly matched the initial midpoint `0000000011111111`, one was a rising threshold at address 9, and three were nonmonotone over all 16 entries. Each module visited two to four addresses on validation, with a median of three. On those visited addresses, 84 of 85 LUTs behaved as rising thresholds. The sole exception had a high entry at address 6 and low entries at 7 and 8, all visited on both splits.

As a read-only intervention, a rising threshold was fitted to each LUT using training-set address frequencies, with all mixers and heads frozen. Those fitted thresholds agreed with 99.887% of validation activations. Substitution moved validation accuracy from 87.62% to 87.60% and cross-entropy from 0.99753 to 1.00154.

## Hundred-epoch MNIST continuation

All three additive reference–candidate runs resumed their epoch-20 checkpoints and reached 10,800 updates. They used seed 42, batch size 512, and the 500,000-bit antisymmetric budget. The fixed midpoint run retained the original 785-entry frozen encoding for budget decisions. The CountQuant and full programmable runs trained their 16- and 785-entry LUTs, respectively.

| Receiver | Train / validation accuracy at epoch 100 | Train / validation cross-entropy | Active modules / logical bits | Peak validation accuracy | Refinements / retirements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed midpoint | 88.99% / 88.48% | 0.72825 / 0.74940 | 172 / 408,156 | 88.66% at epoch 49 | 648 / 20 |
| CountQuant, 16 entries | 89.04% / 88.44% | 0.81270 / 0.82878 | 128 / 205,312 | 88.56% at epoch 68 | 590 / 16 |
| Full programmable, 785 entries | 89.06% / 88.52% | 0.80643 / 0.82336 | 135 / 320,355 | 88.64% at epoch 92 | 620 / 13 |

The final validation accuracies differed by at most 0.08 percentage points, or four examples. Mean validation accuracy over epochs 91–100 was 88.48% for fixed midpoint, 88.43% for CountQuant, and 88.56% for full programmable. Cross-entropy continued to fall across the continuation, with fixed midpoint lowest. CountQuant used 35.9% fewer bits than full programmable. Encoding the same trained fixed program with two bits per receiver would cost 273,480 logical bits, so CountQuant also used 24.9% fewer bits than that deployment estimate.

Between epochs 20 and 100, fixed midpoint added 73 modules and published 255 refinements. CountQuant added 43 and published 217 refinements. Full programmable added 51 and published 253 refinements. All three recorded zero retirements during the continuation. At epoch 100, 122 of 128 CountQuant tables still exactly matched the initial midpoint and 125 of 128 behaved as rising thresholds on their visited validation addresses. Final checkpoints passed full-split score, packed execution, checkpoint round-trip, and structural event audits.

![Validation accuracy, validation loss, logical program bits, and module counts from epochs 20 to 100 for fixed midpoint, CountQuant, and full programmable receivers](figures/count-quant-mnist-100.png)

The checkpoints and full histories are under `artifacts/step12d-reference-fixed-500k-5e`, `artifacts/step12d-reference-countquant16-500k-20e`, and `artifacts/step12d-reference-mnist-smoke`. To resume the same experiment, pass `--epochs 100 --batch-size 512 --retirement-budget-bits 500000 --budget-admission-offset` with the corresponding `--destination`. Use `--fixed-threshold` for fixed midpoint or `--receiving-entries 16` for CountQuant. The default receiver is full programmable.
