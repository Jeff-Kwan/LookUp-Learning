# Step 12.5 optimizer checkpoints

- [Reference snapshots](collapse/README.md) contains the reference program and optimizer at selected minibatch and epoch boundaries.
- [Paired late support states](late-support/README.md) contains the matched warm and cold support-four replay checkpoints.
- [Epoch 5](epoch5/README.md) contains reference, global control, and policy checkpoints.
- [Epoch 10](epoch10/README.md) stores the continued smaller-batch condition.
- [Epoch 15](epoch15/README.md) contains continuation checkpoints.

Each NPZ stores executable bits, optimizer moments, and the data and configuration metadata needed to replay a condition. Load it with `experiments.step122_checkpoint.load_checkpoint`. [Experiment tools](../../README.md)
