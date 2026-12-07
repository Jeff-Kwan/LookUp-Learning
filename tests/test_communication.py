"""Reference checks for communication, information retention, and inverses."""

from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from lrp.architecture import load_model, save_model
from lrp.bitvectors import pack
from lrp.communication import (
    _butterfly_groups,
    build_communication,
    communication_summary,
    inverse_body,
    verify_reconstruction,
)
from lrp.credit import consensus_credit
from lrp.optimization import entry_evidence, initialize_state, propose_update
from lrp.program import Cell, Xor, forward, replace_tables


def _scalar_trace(program, inputs):
    trace = list(inputs)
    for operation in program.cells:
        args = [trace[source] for source in operation.sources]
        if isinstance(operation, Xor):
            trace.append(sum(args) % 2)
        else:
            pattern = sum(bit * (2 ** i) for i, bit in enumerate(args))
            trace.append(operation.table // (2 ** pattern) % 2)
    return tuple(trace)


def _pixel_set(program, signal):
    if signal < program.n_inputs:
        return {signal}
    result = set()
    for source in program.cells[signal - program.n_inputs].sources:
        result.update(_pixel_set(program, source))
    return result


class CommunicationTests(unittest.TestCase):
    def test_mixed_radix_factor_strides(self):
        radices = (2, 3, 4)
        width = prod(radices)
        for stage, arity in enumerate(radices):
            groups = _butterfly_groups(radices, stage)
            self.assertEqual(sorted(coord for group in groups for coord in group), list(range(width)))
            stride = prod(radices[:stage])
            for group in groups:
                self.assertEqual({(coord // stride) % arity for coord in group}, set(range(arity)))
                self.assertEqual(len({coord % stride for coord in group}), 1)
                self.assertEqual(len({coord // (stride * arity) for coord in group}), 1)

    def test_equal_arities_and_tables_in_matched_topologies(self):
        models = [
            build_communication(11, (2, 3, 2), 3, 2, 3, 91, topology=topology)
            for topology in ("independent", "grouped", "butterfly")
        ]
        expected = models[0]
        for current in models[1:]:
            self.assertEqual(current.layer_widths, expected.layer_widths)
            self.assertEqual(
                [(cell.table, len(cell.sources)) for cell in current.program.cells if isinstance(cell, Cell)],
                [(cell.table, len(cell.sources)) for cell in expected.program.cells if isinstance(cell, Cell)],
            )
        for current in models[1:]:
            first = current.metadata["state_signals"][1]
            nodes = [current.program.cells[coord - current.program.n_inputs] for coord in first]
            self.assertEqual(len({cell.sources for cell in nodes}), len(first) // 2)
            self.assertEqual(
                sorted({source for cell in nodes for source in cell.sources}),
                list(range(12)),
            )

    def test_complete_butterfly_has_one_path_per_reached_pixel(self):
        model = build_communication(784, (5, 5, 4, 4, 2), 5, 10, 128, 45, topology="butterfly")
        stages = communication_summary(model)["embedding_stages"]
        full = stages[-2]
        self.assertEqual(full["structural_receptive_fields"]["min"], 784)
        self.assertEqual(full["structural_receptive_fields"]["max"], 784)
        self.assertEqual(full["structural_paths"]["min"], 784)
        self.assertEqual(full["structural_paths"]["max"], 784)
        self.assertEqual(full["paths_per_reachable_input"], 1)
        self.assertEqual(full["reconvergent_signal_fraction"], 0)
        self.assertEqual(full["depth"], 5)
        self.assertEqual(model.metadata["padding"], 16)
        self.assertEqual(model.program.cells[:16], (Xor(()),) * 16)

    def test_shuffled_inputs_preserve_butterfly_reach_and_permuted_inverse(self):
        config = (11, (2, 3, 2), 3, 2, 2, 37)
        base = build_communication(*config, topology="butterfly")
        shuffled = build_communication(*config, topology="butterfly", shuffle_inputs=True)
        initial = shuffled.metadata["state_signals"][0]
        expected = list(range(11))
        Random(config[-1] + 4).shuffle(expected)
        self.assertEqual(initial, (*expected, 11))
        self.assertNotEqual(initial, base.metadata["state_signals"][0])
        self.assertEqual(base.program.trainable_signals, shuffled.program.trainable_signals)
        self.assertEqual(
            [base.program.cells[index - 11].table for index in base.program.trainable_signals],
            [shuffled.program.cells[index - 11].table for index in shuffled.program.trainable_signals],
        )
        final_stage = communication_summary(shuffled)["embedding_stages"][-2]
        self.assertEqual(final_stage["structural_receptive_fields"]["min"], 11)
        self.assertEqual(final_stage["structural_paths"]["max"], 11)

        reversible = build_communication(*config, topology="butterfly", reversible=True, shuffle_inputs=True)
        pixels = tuple(Random(index).getrandbits(37) for index in range(11))
        trace = forward(reversible.program, pixels, 37)
        final = tuple(trace[index] for index in reversible.metadata["state_signals"][-1])
        self.assertEqual(inverse_body(reversible, final, 37), tuple(trace[index] for index in initial))
        self.assertEqual(verify_reconstruction(reversible, pixels, 37), 37)

    def test_identity_initializations_preserve_every_padded_coordinate(self):
        batch = 13
        inputs = tuple(Random(coord).getrandbits(batch) for coord in range(11))
        for topology, reversible in product(("grouped", "butterfly"), (False, True)):
            model = build_communication(
                len(inputs), (2, 3, 2), 4, 2, 2, 19, topology=topology,
                reversible=reversible, initialization="identity",
            )
            with self.subTest(topology=topology, reversible=reversible):
                trace = forward(model.program, inputs, batch)
                for signals in model.metadata["state_signals"]:
                    self.assertEqual(tuple(trace[signal] for signal in signals), (*inputs, 0))
                random = build_communication(
                    len(inputs), (2, 3, 2), 4, 2, 2, 19, topology=topology, reversible=reversible,
                )
                self.assertEqual(
                    tuple(cell.sources for cell in random.program.cells),
                    tuple(cell.sources for cell in model.program.cells),
                )
                self.assertEqual(random.program.cells[-4:], model.program.cells[-4:])

    def test_inverse_arbitrary_parameters_and_each_subround(self):
        inputs = tuple(product((0, 1), repeat=6))
        packed = tuple(pack(row[coord] for row in inputs) for coord in range(6))
        for topology in ("grouped", "butterfly"):
            model = build_communication(6, (2, 3), 3, 2, 2, 9, topology=topology, reversible=True)
            rng = Random(171)
            cells = model.program.cells
            arbitrary = replace_tables(model.program, {
                signal: rng.randrange(1 << cells[signal - 6].parameter_bits)
                for signal in model.program.trainable_signals
            })
            model = replace(model, program=arbitrary)
            trace = forward(arbitrary, packed, len(inputs))
            for example, row in enumerate(inputs):
                self.assertEqual(
                    tuple((signal >> example) & 1 for signal in trace),
                    _scalar_trace(arbitrary, row),
                )
            for index, state in enumerate(model.metadata["state_signals"]):
                inverse = inverse_body(model, tuple(trace[signal] for signal in state), len(inputs), subround=index)
                self.assertEqual(inverse, packed)

    def test_inversion_survives_consensus_and_optimizer_updates(self):
        length = 64
        model = build_communication(
            5, (2, 3), 2, 2, 3, 71, topology="butterfly", reversible=True, initialization="identity",
        )
        variables = model.program.trainable_signals
        pressure = initialize_state(model.program, variables)
        rng = Random(181)
        pixels = tuple(rng.getrandbits(length) for _ in range(5))
        target = tuple(rng.getrandbits(length) for _ in range(6))
        moved = False
        for _ in range(3):
            trace = forward(pressure.program, pixels, length)
            preferences = consensus_credit(pressure.program, trace, target, length)
            evidence = entry_evidence(pressure.program, trace, preferences, variables, length)
            proposal = propose_update(pressure, variables, evidence, 1)
            moved |= pressure.program != proposal.program
            pressure = proposal
            self.assertEqual(verify_reconstruction(replace(model, program=pressure.program), pixels, length), length)
        self.assertTrue(moved)
        self.assertTrue(all(isinstance(pressure.program.cells[offset - 5], Cell) for offset in variables))

    def test_summary_uses_actual_reversible_dependencies(self):
        model = build_communication(19, (4, 5), 2, 2, 4, 75, topology="butterfly", reversible=True)
        summary = communication_summary(model)
        self.assertEqual(summary["coupling_subrounds"], 4)
        for state, report in zip(model.metadata["state_signals"][::2], summary["embedding_stages"][:-1], strict=True):
            cardinalities = [len(_pixel_set(model.program, signal)) for signal in state]
            self.assertEqual(report["structural_receptive_fields"]["min"], min(cardinalities))
            self.assertEqual(report["structural_receptive_fields"]["max"], max(cardinalities))
        self.assertLess(summary["embedding_stages"][-2]["structural_receptive_fields"]["min"], 19)
        self.assertEqual(summary["sequential_computational_depth"], 9)

    def test_retention_keeps_original_signals_without_computing_aliases(self):
        retained = build_communication(11, (3, 4), 2, 2, 3, 15, retain=True)
        ordinary = build_communication(11, (3, 4), 2, 2, 3, 15)
        self.assertEqual(len(retained.program.cells), len(ordinary.program.cells))
        self.assertEqual(retained.layer_widths, ordinary.layer_widths)
        for state in retained.metadata["state_signals"][1:]:
            self.assertEqual(state[:11], tuple(range(11)))
            self.assertTrue(all(coord >= 11 for coord in state[11:]))
        self.assertTrue(any(any(s < 11 for s in node.sources) for node in retained.program.cells[13:25]))
        self.assertFalse(any(any(s < 11 for s in node.sources) for node in ordinary.program.cells[13:25]))

    def test_saved_model_retains_coupling_schedule_and_executable(self):
        model = build_communication(11, (3, 4), 2, 2, 3, 15, topology="grouped", reversible=True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "communication.json"
            save_model(model, path)
            restored = load_model(path)
        pixels = tuple(Random(idx).getrandbits(71) for idx in range(11))
        self.assertEqual(restored, model)
        self.assertEqual(forward(restored.program, pixels, 71), forward(model.program, pixels, 71))
        self.assertEqual(verify_reconstruction(restored, pixels, 71), 71)
