import random
import unittest

from lrp import Cell, Program, forward, select_outputs, truth_table_inputs


class ProgramTests(unittest.TestCase):
    def test_exhaustive_composition(self):
        programs = (
            (
                "four-bit parity",
                Program(4, (Cell(0x96, (0, 1, 2)), Cell(0x66, (4, 3, 3))), (5,)),
                lambda *bits: (sum(bits) % 2,),
            ),
            (
                "nine-bit parity",
                Program(
                    9,
                    (
                        Cell(0x96, (0, 1, 2)),
                        Cell(0x96, (3, 4, 5)),
                        Cell(0x96, (6, 7, 8)),
                        Cell(0x96, (9, 10, 11)),
                    ),
                    (12,),
                ),
                lambda *bits: (sum(bits) % 2,),
            ),
            (
                "nested AND/OR",
                Program(4, (Cell(0x80, (0, 1, 1)), Cell(0xFE, (4, 2, 3))), (5,)),
                lambda a, b, c, d: (int((a and b) or c or d),),
            ),
            (
                "conditional selection",
                Program(3, (Cell(0xCA, (0, 1, 2)),), (3,)),
                lambda a, b, selector: (b if selector else a,),
            ),
            (
                "full adder",
                Program(3, (Cell(0x96, (0, 1, 2)), Cell(0xE8, (0, 1, 2))), (3, 4)),
                lambda a, b, c: ((a + b + c) % 2, (a + b + c) // 2),
            ),
        )
        for name, program, reference in programs:
            with self.subTest(program=name):
                size = 1 << program.n_inputs
                inputs = truth_table_inputs(program.n_inputs)
                signals = forward(program, inputs, size)
                predictions = select_outputs(program, signals)
                self.assertEqual(len(predictions), len(program.outputs))
                for example in range(size):
                    bits = tuple((example >> i) & 1 for i in range(program.n_inputs))
                    actual = tuple((column >> example) & 1 for column in predictions)
                    self.assertEqual(actual, reference(*bits), f"example {example}")

    def test_intermediates_and_optional_routes(self):
        program = Program(
            2,
            (
                Cell(0x80, (0, 1, 1)),
                Cell(0x66, (2, 0, 0)),
                Cell(0xFE, (2, 1, 1)),
                Cell(0xFF, (3, 4, 2)),
            ),
            (0, 3, 4, 3),
        )
        inputs = (0b1010, 0b1100)
        signals = forward(program, inputs, 4)
        self.assertEqual(signals, (0b1010, 0b1100, 0b1000, 0b0010, 0b1100, 0b1111))
        self.assertEqual(select_outputs(program, signals), (0b1010, 0b0010, 0b1100, 0b0010))
        self.assertEqual(forward(program, inputs, 4), signals)

    def test_random_feedforward_program_matches_scalar_intermediates(self):
        rng = random.Random(1402)
        size = 129
        for trial in range(12):
            with self.subTest(trial=trial):
                n_inputs = rng.randint(1, 6)
                n_cells = rng.randint(1, 14)
                cells = tuple(
                    Cell(rng.randrange(256), tuple(rng.randrange(index) for _ in range(3)))
                    for index in range(n_inputs, n_inputs + n_cells)
                )
                outputs = tuple(rng.randrange(n_inputs + n_cells) for _ in range(4))
                program = Program(n_inputs, cells, outputs)
                inputs = tuple(rng.getrandbits(size) for _ in range(n_inputs))
                signals = forward(program, inputs, size)
                self.assertEqual(len(signals), n_inputs + n_cells)
                for example in range(size):
                    expected = [(column >> example) & 1 for column in inputs]
                    for cell in cells:
                        a, b, c = (expected[source] for source in cell.sources)
                        expected.append((cell.table >> (a + 2 * b + 4 * c)) & 1)
                    self.assertEqual([(column >> example) & 1 for column in signals], expected)
                self.assertTrue(all(0 <= column < 1 << size for column in signals))
                self.assertEqual(
                    select_outputs(program, signals), tuple(signals[i] for i in outputs)
                )

    def test_configuration_owns_its_sequences(self):
        sources = [0, 0, 0]
        cells = [Cell(0xAA, sources)]
        outputs = [1]
        program = Program(1, cells, outputs)
        sources[0] = -1
        cells.clear()
        outputs[0] = -1
        self.assertEqual(forward(program, (1,), 1), (1, 1))
        self.assertEqual(select_outputs(program, (1, 1)), (1,))

    def test_empty_program(self):
        program = Program(0, (), ())
        self.assertEqual(forward(program, (), 1), ())
        self.assertEqual(select_outputs(program, ()), ())

    def test_invalid_cells(self):
        for table, sources in ((-1, (0, 0, 0)), (256, (0, 0, 0)), (0, (0, 0)), (0, (0, 0, 0, 0))):
            with self.subTest(table=table, sources=sources):
                with self.assertRaises(ValueError):
                    Program(1, (Cell(table, sources),), (1,))
        with self.assertRaises(TypeError):
            Program(1, (Cell(0, (0, 0, 0.5)),), (1,))

    def test_invalid_program_routing(self):
        for source in (-1, 1, 2):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    Program(1, (Cell(0, (0, 0, source)), Cell(0, (0, 0, 0))), (2,))
        for output in (-1, 2):
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    Program(1, (Cell(0, (0, 0, 0)),), (output,))
        with self.assertRaises(ValueError):
            Program(-1, (), ())
        with self.assertRaises(TypeError):
            Program(1, (0,), ())

    def test_invalid_execution_dimensions_and_bits(self):
        program = Program(1, (Cell(0xAA, (0, 0, 0)),), (1,))
        for inputs, size in (((), 7), ((0, 0), 7), ((128,), 7), ((-1,), 7), ((0,), 0)):
            with self.subTest(inputs=inputs, size=size):
                with self.assertRaises(ValueError):
                    forward(program, inputs, size)
        for signals in ((1,), (1, 1, 1)):
            with self.subTest(signals=signals):
                with self.assertRaises(ValueError):
                    select_outputs(program, signals)
