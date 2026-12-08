# Step 11 optimizer checkpoints

- [Epoch 1](epoch1/README.md) contains continuation points for the reference runs.
- [Epoch 5](epoch5/README.md) contains final continuation points for the substantive runs.

Each gzip file contains the exact executable, FP32 pressure, configuration,
data identity, and completed-epoch history. Use the active training driver's
`--resume` flag with the corresponding configuration and checkpoint directory.
