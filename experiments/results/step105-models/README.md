# Step 10.5 executable models

- [One-epoch models](epoch1/README.md) contain executables saved after one training epoch.
- [Five-epoch models](epoch5/README.md) contain executables saved after five training epochs.

File names identify the condition and circuit seed. Load a JSON executable with
[`lrp.architecture.load_model`](../../../lrp/architecture.py). Use the
[run archive index](../README.md) for condition records and the
[checkpoint index](../step105-checkpoints/README.md) for resumable states.
