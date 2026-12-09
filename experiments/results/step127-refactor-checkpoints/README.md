# Step 12.7 neutral refactoring continuations

- `original` uses the archived executable with fresh moments.
- `matched-neutral` applies the seeded neutral control edit.
- `frontier-neutral` applies the one-time frontier-selected neutral edit.

Each prefix has an initial `e000` checkpoint and continuation checkpoints named by the number of new exhaustive passes. The `starting.json` and `final.json` files are standard packed LCL exports. Load an NPZ using `experiments.step122_checkpoint.load_checkpoint`.

[Refactoring runner](../../step127_refactor.py) · [Refactoring archive](../step127-refactor.json.gz) · [Results index](../README.md)
