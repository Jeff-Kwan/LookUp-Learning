# Step 12.3 training checkpoints

- Epoch 1 (archive path `experiments/results/step123-checkpoints/epoch1/README.md`) contains early states for frozen replay.
- Epoch 5 (archive path `experiments/results/step123-checkpoints/epoch5/README.md`) contains the main training checkpoints.
- [Epoch 15](epoch15/README.md) contains continuation checkpoints.

Each NPZ stores the Boolean executable, trainer configuration, data-order
identity, optimizer memory, and training trace. Use
`experiments.step122_checkpoint.load_checkpoint` to read it.
The executable index (archive path `experiments/results/step123-models/README.md`) lists model-only exports.
