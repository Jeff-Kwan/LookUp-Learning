from dataclasses import replace
from random import Random
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from lrp.architecture import load_model, save_model
from lrp.composition import build_composition, composition_summary
from lrp.program import forward


class BankBalancedCompositionTests(unittest.TestCase):
    def test_explicit_signal_and_all_port_defaults_preserve_program(self):
        settings = dict(state="body", routing="adaptive")
        legacy = build_composition(19, (9, 7, 11), 3, 4, 42, **settings)
        explicit = build_composition(
            19, (9, 7, 11), 3, 4, 42, operand_policy="signals", route_ports="all", **settings,
        )
        self.assertEqual(explicit, legacy)
        self.assertEqual(
            [cell.routing_ports for cell in legacy.program.cells],
            [(0, 1, 2, 3, 4)] * 27 + [(0, 1, 2)] * 12,
        )

    def test_fourth_stage_samples_banks_instead_of_number_of_signals(self):
        counts = {}
        for policy in ("signals", "banks"):
            selected = [0] * 4
            alternatives = [0] * 4
            for seed in (17, 42, 89):
                model = build_composition(
                    784, (128,) * 4, 10, 8, seed, state="body", routing="adaptive",
                    operand_policy=policy, route_ports="first",
                )
                layer = composition_summary(model)["layers"][3]
                self.assertEqual(list(layer["available_bank_sizes"].values()), [784, 128, 128, 128])
                for index, count in enumerate(layer["selected_slots_by_source_stage"].values()):
                    if index < 4:
                        selected[index] += count
                for index, count in enumerate(layer["alternate_slots_by_source_stage"].values()):
                    alternatives[index] += count
                self.assertEqual(sum(layer["candidate_slots_by_source_stage"].values()), 256)
                for cell in model.program.cells[384:512]:
                    self.assertEqual(len(set(cell.sources)), 5)
                    self.assertTrue(all(0 <= source < 1168 for source in cell.sources))
            counts[policy] = selected, alternatives
        for distribution in counts["signals"]:
            self.assertGreater(distribution[0] / sum(distribution), 0.60)
        for distribution in counts["banks"]:
            for count in distribution:
                self.assertAlmostEqual(count / sum(distribution), 0.25, delta=0.08)

    def test_one_port_pairs_controls_and_preserves_common_stages(self):
        rng = Random(123)
        inputs = tuple(rng.getrandbits(67) for _ in range(19))
        adaptive_controls = []
        for policy in ("signals", "banks"):
            options = dict(state="body", operand_policy=policy, route_ports="first")
            adaptive = build_composition(19, (9, 7, 11), 3, 4, 42, routing="adaptive", **options)
            frozen = build_composition(19, (9, 7, 11), 3, 4, 42, routing="frozen", **options)
            fixed = build_composition(19, (9, 7, 11), 3, 4, 42, routing="off", **options)
            self.assertEqual(forward(adaptive.program, inputs, 67), forward(frozen.program, inputs, 67))
            self.assertEqual(forward(adaptive.program, inputs, 67), forward(fixed.program, inputs, 67))
            self.assertEqual(
                frozen.program.cells,
                tuple(replace(cell, routing_trainable=False) for cell in adaptive.program.cells),
            )
            self.assertTrue(all(cell.routing_ports == (0,) for cell in adaptive.program.cells))
            self.assertTrue(all(cell.candidate_pairs[1:] == (None,) * (len(cell.sources) - 1)
                                for cell in adaptive.program.cells))
            adaptive_controls.append(adaptive)

            with TemporaryDirectory() as directory:
                path = Path(directory) / "model.json"
                save_model(adaptive, path)
                self.assertEqual(load_model(path), adaptive)

        uniform, balanced = (model.program.cells for model in adaptive_controls)
        self.assertEqual(uniform[:9], balanced[:9])
        self.assertEqual(uniform[27:], balanced[27:])
        self.assertNotEqual(uniform[9:27], balanced[9:27])
        self.assertEqual(tuple(cell.table for cell in uniform), tuple(cell.table for cell in balanced))

    def test_single_signal_pool_stays_fixed_and_narrow_banks_allow_repetition(self):
        model = build_composition(
            1, (1, 1), 2, 1, 42, state="body", routing="adaptive",
            operand_policy="banks", route_ports="first",
        )
        first, second, *head = model.program.cells
        self.assertEqual(first.routing_ports, ())
        self.assertEqual(second.routing_ports, (0,))
        self.assertEqual(len(second.sources), 5)
        self.assertEqual(set(second.sources[:2]), {0, 1})
        self.assertTrue(all(cell.routing_ports == () for cell in head))
