# Step 10.5 training checkpoints

- [Epoch-one checkpoints](epoch1/README.md) contain continuation starting states.
- [Epoch-five checkpoints](epoch5/README.md) contain final states from five-epoch runs.

Each compressed JSON stores the executable, optimizer pressures, configuration,
data-order identity, and epoch history. For continuation, pass `--resume` and
set `--checkpoints-dir` to the directory containing the checkpoint file in the
[training runner](../../step105_learning.py). For inference, see the
[executable models](../step105-models/README.md).
