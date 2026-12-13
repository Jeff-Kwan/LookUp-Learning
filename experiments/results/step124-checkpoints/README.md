# Step 12.4 optimizer checkpoints

- Epoch 1 (archive path `experiments/results/step124-checkpoints/epoch1/README.md`) contains the early states used by frozen assays.
- Epoch 5 (archive path `experiments/results/step124-checkpoints/epoch5/README.md`) contains the main panel states.
- [Epoch 15](epoch15/README.md) contains continued states.

NPZ checkpoints contain the executable, run configuration, data schedule, training history, and optimizer arrays. Load them with `experiments.step122_checkpoint.load_checkpoint` and the trainer for the stored condition. [Experiment tools](../../README.md)
