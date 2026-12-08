# Step 10.5 training checkpoints

- [Epoch-one checkpoints](epoch1/README.md) contain continuation starting states.
- [Epoch-five checkpoints](epoch5/README.md) contain final states from five-epoch runs.

Each compressed JSON stores the executable, optimizer pressures, configuration,
data-order identity, and epoch history. For continuation, use
`experiments.step105_learning` from the `step105-research` tag, with `--resume`
and `--checkpoints-dir` set to the directory containing the checkpoint.
See the [historical checkout guide](../../../docs/reports/README.md#historical-checkout).
For inference, see the
[executable models](../step105-models/README.md).
