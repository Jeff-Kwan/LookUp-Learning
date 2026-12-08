# Step 12.2 optimizer checkpoints

- [Epoch 1](epoch1/README.md) contains early checkpoints used by frozen replay.
- [Epoch 5](epoch5/README.md) contains the main endpoint checkpoints.
- [Epoch 15](epoch15/README.md) contains the continuation checkpoints.

The NPZ files store the Boolean executable, configuration, data-order
identity, optimizer memory, and training trace. Stochastic learners also
store their PCG64 state. Load them with
`experiments.step122_checkpoint.load_checkpoint`.
