# Shallow additive LCL with softmax and count cross-entropy

Historical paths refer to earlier checkouts. See the [historical checkout guide](README.md#historical-checkout).

Two cold-start MNIST runs use the same reference–candidate shallow LCL, programmable 16-entry CountQuant receivers, exact finite-intervention credit, and additive accumulators. Both use seed 42, batches of 512, the existing 55,000/5,000 train/validation split, and a 500,000-bit antisymmetric budget. The objective drives bit evidence, admissions, refinements and retirements. The training schedule and optimizer settings match between runs.

For a class count vector $v$, the count objective uses $p_y=(v_y+1)/(\sum_c v_c+C)$, where $C$ is the number of classes. The softmax objective treats $v$ as logits at temperature one and uses $p_y=\exp(v_y)/\sum_c\exp(v_c)$. Both predict the class with the highest count. Cross-entropy values compare across models when evaluated with the same probability formula.

## Results

| Epoch | Count train / val. accuracy | Softmax train / val. accuracy | Count width | Softmax width |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 79.48% / 79.14% | 83.05% / 81.86% | 50 | 25 |
| 2 | 82.76% / 82.76% | 84.88% / 84.18% | 52 | 27 |
| 3 | 85.41% / 85.40% | 85.18% / 84.02% | 52 | 27 |
| 4 | 85.30% / 85.12% | 85.94% / 84.86% | 58 | 28 |
| 5 | 86.34% / 86.26% | 86.36% / 85.38% | 60 | 29 |

| Training objective | Count CE, train / val. | Softmax CE, train / val. | Logical LUT bits |
| --- | ---: | ---: | ---: |
| Count | 1.15520 / 1.15968 | 0.47284 / 0.47700 | 96,240 |
| Softmax | 1.92101 / 1.92439 | 0.44441 / 0.47701 | 46,516 |

Softmax led validation accuracy in epochs one and two. By epoch five it used 51.7% fewer bits and had almost identical training accuracy, while count training led validation accuracy by 0.88 percentage points. Both models had essentially the same validation CE when evaluated under softmax. The softmax-trained model had lower training softmax CE and a larger train–validation gap. These are single-seed results.

Softmax training admitted 29 modules, published 43 same-width refinements and retired zero modules. Count training admitted 76, published 221 refinements and retired 16. Despite its smaller program, the softmax-trained model averaged 130.45 total class votes per validation example, versus 14.00 for the count-trained model. Softmax is invariant to a common vote added to every class. Under count normalization, common votes pull the probabilities toward uniform.

The score caches matched executable recomputation at epochs one and five, and all 201 tests passed. Count checkpoint (former local output `artifacts/step12f-objective-comparison/count/turnover/epoch-005.json.gz`) · Softmax checkpoint (former local output `artifacts/step12f-objective-comparison/softmax/turnover/epoch-005.json.gz`)

## Reproduction

```sh
for objective in count softmax; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.step12d_learning \
    --epochs 5 --objective "$objective" --receiving-entries 16 \
    --retirement-budget-bits 500000 --budget-admission-offset \
    --destination "artifacts/step12f-objective-comparison/$objective"
done
```

Use fresh destinations for cold starts. Each checkpoint records both losses on both splits and the state for continued training.
