"""Serialization and layout checks for the sequential executable."""

from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lcl import Cell, DenseReceiver, build_programmable_classifier, forward, load_model, pack, save_model
from lcl.architecture import Model, architecture_summary, model_from_payload, model_to_payload
from lcl.program import Program


class ArchitectureTests(unittest.TestCase):
    def test_all_shapes_use_programmable_receiving_luts_by_default(self):
        model = build_programmable_classifier(5, (4, 6), 3, 17)
        summary = architecture_summary(model)
        inputs, initial, second = 5, 4, 6
        self.assertEqual(model.votes_per_class, second)
        self.assertEqual(summary["output_entries"], 2 * 3 * second)
        self.assertEqual(summary["stored_entries"], initial * (3 * inputs + 1)
                         + second * (3 * initial + 1) + summary["output_entries"])
        self.assertEqual(summary["stored_entries"], summary["adjustable_entries"])
        for node in model.program.cells[:sum(model.hidden_widths)]:
            self.assertIsInstance(node, DenseReceiver)
            self.assertTrue(node.train_mixer)
            self.assertTrue(node.train_activation)

    def test_identity_and_family_flags_are_executable_properties(self):
        model = build_programmable_classifier(4, (3, 3), 2, 81, initialization="identity",
                                              train_mixer=False, train_activation=True)
        inputs = [pack(column) for column in zip(*product((0, 1), repeat=4))]
        signals = forward(model.program, inputs, 16)
        self.assertEqual(signals[4:7], signals[7:10])
        for cell in model.program.cells[:6]:
            self.assertFalse(cell.train_mixer)
            self.assertTrue(cell.train_activation)
            self.assertEqual(cell.adjustable_bits, cell.activation_bits)
        with self.assertRaisesRegex(ValueError, "matching hidden widths"):
            build_programmable_classifier(4, (3, 2), 2, 81, initialization="identity")

    def test_current_and_archived_dense_unary_formats_can_load(self):
        model = build_programmable_classifier(2, (3,), 2, 42)
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "model.json")
            save_model(model, path)
            self.assertEqual(load_model(path), model)
        payload = model_to_payload(model)
        self.assertEqual(payload["format"], "lcl-classifier-v1")
        recovered = deepcopy(payload)
        recovered["format"] = "lrp-classifier-v5"
        recovered["metadata"] = {"dense_head": False, "output_head": "dense-unary"}
        self.assertEqual(model_from_payload(recovered), model)
        recovered["cells"][-1] = ["lut", 19, 2, 3, 4]
        with self.assertRaisesRegex(ValueError, "historical architectures"):
            model_from_payload(recovered)

    def test_projection_layout_is_checked_before_training(self):
        model = build_programmable_classifier(2, (3,), 2, 42)
        program = model.program
        changed = Program(program.n_inputs, (*program.cells[:-1], Cell(0, (2,))), program.outputs)
        with self.assertRaisesRegex(ValueError, "every final feature"):
            Model(changed, model.classes, model.hidden_widths)
