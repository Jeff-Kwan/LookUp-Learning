from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from lrp.architecture import Model, build_network, load_model, save_model
from lrp.objectives import classification_scores, predict_classes
from lrp.program import Program, forward


class ArchitectureTests(unittest.TestCase):
    def test_default_mnist_size_has_no_disconnected_cells_or_inputs(self):
        model = build_network(784, (512, 512), 10, 128, 42)
        self.assertEqual(len(model.program.cells), 2304)
        self.assertEqual(model.structurally_active_cells, 2304)
        self.assertEqual(model.disconnected_inputs, ())
        self.assertEqual(tuple(map(len, model.populations)), (128,) * 10)
        self.assertEqual(model, build_network(784, (512, 512), 10, 128, 42))
        self.assertNotEqual(model, build_network(784, (512, 512), 10, 128, 43))

    def test_routes_use_previous_layer_and_balance_slot_counts(self):
        for input_size, widths in ((1, (2, 5)), (2, (3, 4)), (7, (17, 5)), (4, ())):
            with self.subTest(input_size=input_size, hidden_widths=widths):
                model = build_network(input_size, widths, 3, 4, 915)
                start = input_size
                previous = range(input_size)
                for width in (*widths, 12):
                    usage = Counter({index: 0 for index in previous})
                    for signal in range(start, start + width):
                        cell = model.program.cells[signal - input_size]
                        self.assertTrue(all(source in previous for source in cell.sources))
                        self.assertEqual(len(set(cell.sources)), min(3, len(previous)))
                        usage.update(cell.sources)
                    self.assertLessEqual(max(usage.values()) - min(usage.values()), 1)
                    previous = range(start, start + width)
                    start += width

    def test_bottleneck_routes_maximize_structural_coverage(self):
        model = build_network(201, (81, 37), 2, 1, 84)
        # Two votes can reach six final hidden cells, then eighteen first
        # hidden cells, and finally 54 input bits.
        self.assertEqual(model.structurally_active_cells, 2 + 6 + 18)
        self.assertEqual(len(model.disconnected_inputs), 201 - 54)

    def test_json_roundtrip_retains_outputs_and_encoding(self):
        model = build_network(17, (7, 13), 4, 5, 247)
        model = Model(model.program, model.classes, model.votes_per_class, model.hidden_widths, 147)
        random = Random(227)
        packed = tuple(random.getrandbits(65) for _ in range(model.program.n_inputs))
        scores = classification_scores(model, forward(model.program, packed, 65), 65)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(model, path)
            loaded = load_model(path)
        self.assertEqual(loaded, model)
        predictions = classification_scores(loaded, forward(loaded.program, packed, 65), 65)
        self.assertEqual(predictions, scores)
        self.assertEqual(predict_classes(predictions), predict_classes(scores))

    def test_invalid_class_shapes_and_duplicate_votes(self):
        with self.assertRaises(ValueError):
            build_network(13, (5, 0), 10, 128, 42)
        with self.assertRaises(ValueError):
            Model(Program(2, (), (0, 0)), 2, 1)
        with self.assertRaises(ValueError):
            Model(Program(2, (), (0, 1)), 2, 2)
