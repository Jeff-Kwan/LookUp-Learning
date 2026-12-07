"""Demonstrate exact local LUT fitting and manually specified composition."""

from random import Random

from lrp import (
    Cell,
    Program,
    batch_mask,
    eval_lut,
    fit_lut_target,
    forward,
    hamming_loss,
    packed_targets,
    select_outputs,
    truth_table_inputs,
)


def nine_bit_parity_program() -> Program:
    """Use three parallel three-input XOR cells followed by one more XOR."""
    xor = 0x96
    return Program(
        n_inputs=9,
        cells=(
            Cell(xor, (0, 1, 2)),
            Cell(xor, (3, 4, 5)),
            Cell(xor, (6, 7, 8)),
            Cell(xor, (9, 10, 11)),
        ),
        outputs=(12,),
    )


def main() -> None:
    """Run both demonstrations and verify predictions against scalar targets."""
    seed = 42
    n_inputs = 3
    batch_size = 1 << n_inputs
    a, b, c = truth_table_inputs(n_inputs)
    (target,) = packed_targets(n_inputs, lambda a, b, c: b if a else c)
    initial_table = Random(seed).randrange(256)
    mask = batch_mask(batch_size)

    initial_prediction = eval_lut(initial_table, a, b, c, mask)
    initial_loss = hamming_loss(initial_prediction, target, batch_size)
    fitted_table, minimum_error = fit_lut_target(
        a, b, c, target, initial_table, batch_size
    )
    final_prediction = eval_lut(fitted_table, a, b, c, mask)
    final_loss = hamming_loss(final_prediction, target, batch_size)
    if final_loss != 0 or minimum_error != final_loss:
        raise RuntimeError("The fitted LUT did not match the complete target truth table")

    print(f"Learned local LUT from all {batch_size} three-input assignments (seed {seed})")
    print(f"  Initial table {initial_table:#04x}, Hamming loss {initial_loss}")
    print(f"  Fitted table  {fitted_table:#04x}, Hamming loss {final_loss}")

    program = nine_bit_parity_program()
    batch_size = 1 << program.n_inputs
    inputs = truth_table_inputs(program.n_inputs)
    (expected,) = packed_targets(program.n_inputs, lambda *bits: sum(bits) % 2)
    (prediction,) = select_outputs(program, forward(program, inputs, batch_size))
    parity_loss = hamming_loss(prediction, expected, batch_size)
    if parity_loss != 0:
        raise RuntimeError("The hand-authored parity program did not match scalar parity")

    print("Hand-authored nine-bit parity program")
    print(f"  {len(program.cells)} cells, {len(program.outputs)} output")
    print(f"  Verified all {batch_size} assignments, Hamming loss {parity_loss}")


if __name__ == "__main__":
    main()
