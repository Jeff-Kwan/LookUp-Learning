# MNIST cache

This folder holds the gzip-compressed IDX files used by the
[MNIST loader](../../experiments/mnist.py).

| Split | Images | Labels |
| --- | --- | --- |
| Training archive | `train-images-idx3-ubyte.gz` | `train-labels-idx1-ubyte.gz` |
| Test archive | `t10k-images-idx3-ubyte.gz` | `t10k-labels-idx1-ubyte.gz` |

The runners derive a stratified validation split from the training archive.
Use `--data-dir PATH` to point them at another cache. Return to the
[dataset index](../README.md).
