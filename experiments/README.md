# Unified Deep LCL experiments

Run commands from the repository root with NumPy installed. The MNIST runner
reads `data/mnist` by default and accepts `--data-dir PATH`.

| Tool | Function |
| --- | --- |
| [train_unified_lcl.py](train_unified_lcl.py) | Train UD-LCL, record per-epoch metrics and bank activity, and export packed executables |
| [profile_unary_count.py](profile_unary_count.py) | Profile the unary affine projection and its evidence reductions |
| [epoch_data.py](epoch_data.py), [io.py](io.py) | Supply the deterministic MNIST split and order and write result files |

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.train_unified_lcl \
  --depth 4 --epochs 5 --destination artifacts/udlcl-example
```

Use a fresh destination for each configuration. The [output inventory](results/README.md)
links to saved runs.
