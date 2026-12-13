# Step 12.6 learning checkpoints

Each NPZ stores the packed executable, FP32 statistical evidence, training
trajectory, and exposure cursor. A filename such as
`teacher-w32-s42-h2-full-e020.npz` identifies the task, width, circuit seed,
global support, observation regime, and completed domain-equivalent exposures.

- Matched-fit states (archive path `experiments/results/step126-checkpoints/matched-fit/README.md`) indexes reconstructed checkpoints selected from the recorded trajectories.

Load a file with `experiments.step122_checkpoint.load_checkpoint`. Task and
schedule code lives in [the experiment runners](../../README.md).
