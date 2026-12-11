# Step 1 Lookup, Routing, and Popcount

Step 1 established packed execution for feedforward Boolean programs and verified
that popcount-based fitting finds an optimal truth table for a single LUT with
fixed inputs and supplied labels.

The substrate implements all 256 three-input LUTs, topologically ordered
routing, forward traces, masked Hamming loss, exact local fitting, and small
Boolean dataset utilities. In `step05-research`, `lrp/README.md` describes
the interfaces, and `tests/README.md` and `examples/README.md` locate the
verification code. [Historical checkout guide](README.md#historical-checkout)

Program configurations are immutable, and forward execution retains every
intermediate signal. The fitter chooses the majority label for each input
pattern, preserves the existing entry on ties, and rejects overlapping label
masks. This lets later steps supply their own conflict-resolution rule.

## Correctness results

All 30 tests passed on CPython 3.14.7 and 3.12.3. The suite checks all 256 LUTs
on all eight assignments, packed batches through 1,024 examples, program
composition and intermediate signals, observation masks, and malformed inputs.
Exact local fitting recovered every three-input Boolean function and matched
an independent search over all 256 tables on 32 deterministic noisy batches.
A separate check compared all intermediate signals of a random 70-cell
program with scalar execution over 8,193 examples.

## Demonstration and timing results

With seed 42, the demo fit a three-input conditional function across all eight
assignments. The starting table was `0x39` with Hamming loss 4. The fitted table
was `0xD8` with loss 0. The separate hand-authored nine-bit parity program used
four cells and one output and matched scalar parity for all 512 assignments.

The benchmark ran on an AMD EPYC 7B13 under Linux x86_64 with CPython 3.14.7.
Times are wall-clock microseconds per batch. Each entry is the median of five
`timeit` repeat totals divided by the calls per repeat (2,000 for each packed
operation, 100 for scalar LUT batches). Seed 202602 fixes the generated inputs
and targets. Setup, unpacking, and correctness checks are outside timing. Packed
forward evaluates all four parity cells and retains intermediates.

| Examples | Packed LUT | Scalar LUT | Packed forward | Exact local fit |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 4.870 | 34.413 | 19.279 | 7.230 |
| 512 | 5.216 | 447.691 | 19.632 | 7.768 |
| 1,024 | 3.098 | 680.657 | 21.402 | 9.438 |

These are measurements of evaluation and fitting on already prepared batches.
Short timings vary under shared load.

## Limits and implications for Step 2

Complete enumeration is exponential in the input count. The dataset helpers cap complete truth tables at 16 inputs, or 65,536 examples. The cap applies only to enumeration. Packed operators accept caller-supplied batches of any positive size that fits in memory. Forward execution retains one packed signal per external input and cell, so its memory use grows with program width, depth, and batch size.

The fitting guarantee applies to one LUT with fixed input signals and supplied local labels. Step 2 still needs a method for deriving those labels for hidden cells, including resolving conflicts for signals with multiple downstream consumers. Retained intermediates and masked Hamming loss provide a way to evaluate future update rules against end-to-end error on observed and held-out examples.

## Reproduction

Run from the `step05-research` checkout with Python 3.11 or newer.

```sh
python -m unittest discover -s tests -v
python -m examples.step01_demo
python -m examples.step01_benchmark
```
