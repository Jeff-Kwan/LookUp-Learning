# Step 12.6 repair executables and checkpoints

- The files prefixed `teacher-mixer`, `teacher-receiving`, and `teacher-head` index the three teacher-defect conditions.
- `changed-specification` indexes the target-change condition.
- `learned-cleared` and `learned-retained` index the two optimizer-state conditions for the learned executable.

Each condition has a starting and a constructive-repair executable in JSON plus a final NPZ with its optimizer state and trajectory. Use `lcl.architecture.load_model` for executables and `experiments.step122_checkpoint.load_checkpoint` for checkpoints.

[Repair archive](../step126-repair.json.gz) · [Result inventory](../README.md)
