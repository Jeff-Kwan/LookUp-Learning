"""Exact local interventions and matched initialization across LCL programs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("composition and replay checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step123_diagnostics import closest_threshold, probe_graph, restorations
from lcl.architecture import build_programmable_classifier
from lcl.connectivity import connected_backward, trace_residual
from lcl.kernels import pack_columns, trace_bank
from lcl.learner import ArrayTrainer
from lcl.program import forward


def _all_words(width):
    return np.array(np.unravel_index(np.arange(2**width), (2,) * width)).T.astype(np.uint8)


def _scalar_output(row, mixer, table, receiver, connection, *, shortcut=True):
    count = sum(int(mixer[source, bit]) for source, bit in enumerate(row))
    skip = int(row[receiver]) if shortcut and connection in ("xor", "count_additive") else 0
    if connection == "count_additive":
        count += skip
    return int(table[count]) ^ (skip if connection == "xor" else 0)


def _scalar_backward(inputs, bank, outgoing, connection):
    result = np.zeros(inputs.shape, dtype=outgoing.dtype)
    for example, row in enumerate(inputs):
        for source in range(len(row)):
            zero, one = row.copy(), row.copy()
            zero[source], one[source] = 0, 1
            for receiver, (mixer, table) in enumerate(zip(bank.mixer, bank.activation, strict=True)):
                d = (_scalar_output(one, mixer, table, receiver, connection)
                     - _scalar_output(zero, mixer, table, receiver, connection))
                result[example, source] += outgoing[example, receiver] * d
    return result


class LatentIdentityTests(unittest.TestCase):
    def test_backgrounds_only_change_unvisited_addresses(self):
        args = (7, (8, 8), 3, 42)
        models = [build_programmable_classifier(*args, initialization="identity", identity_background=family)
                  for family in ("threshold", "random", "parity")]
        base = models[0].program.cells
        for other in models[1:]:
            cells = other.program.cells
            self.assertEqual(base[:8], cells[:8])
            self.assertEqual(base[16:], cells[16:])
            self.assertEqual([cell.mixer for cell in base[8:16]], [cell.mixer for cell in cells[8:16]])
            self.assertNotEqual([cell.activation for cell in base[8:16]],
                                [cell.activation for cell in cells[8:16]])

        trainers = [ArrayTrainer(model) for model in models]
        inputs = _all_words(7)
        counts = [trainer.forward(inputs) for trainer in trainers]
        for trace in counts:
            np.testing.assert_array_equal(trace.banks[1].outputs, trace.banks[0].outputs)
            np.testing.assert_array_equal(trace.head.votes, counts[0].head.votes)
        # Force each bank-one source independently, including configurations
        # that the input image can never produce at initialization.
        features = _all_words(8)
        for source in range(8):
            different = []
            for value in (0, 1):
                forced = features.copy()
                forced[:, source] = value
                outputs = [trace_bank(forced, bank.mixer, bank.activation).outputs
                           for bank in (trainer.banks[1] for trainer in trainers)]
                for output in outputs:
                    np.testing.assert_array_equal(output, forced)
                different.append(outputs[0])
            expected = np.zeros_like(features)
            expected[:, source] = 1
            np.testing.assert_array_equal(different[1] - different[0], expected)

    def test_sequential_random_later_banks_match_first_bank_and_head(self):
        args = (7, (8, 8, 8, 8), 3, 42)
        control = build_programmable_classifier(*args, initialization="identity")
        case = build_programmable_classifier(*args, initialization="random", later_receiving_init="random")
        self.assertEqual(control.program.cells[:8], case.program.cells[:8])
        self.assertEqual(control.program.cells[32:], case.program.cells[32:])
        self.assertNotEqual(control.program.cells[8:32], case.program.cells[8:32])


class ConnectedBankTests(unittest.TestCase):
    def test_matched_identities_and_packed_execution(self):
        inputs = _all_words(4)
        terminal = np.arange(len(inputs) * 5, dtype=np.float32).reshape(len(inputs), 5) - 12
        control = build_programmable_classifier(4, (5,) * 4, 3, 42, initialization="identity")
        initial = ArrayTrainer(control, backward="additive").forward(inputs)
        for kind in ("accumulating", "xor", "count_additive"):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(4, (5,) * 4, 3, 42, initialization="identity",
                                                      connectivity=kind)
                self.assertEqual(control.program.cells[:5], model.program.cells[:5])
                self.assertEqual(control.program.cells[20:], model.program.cells[20:])
                trainer = ArrayTrainer(model, backward="additive")
                frozen = trainer.forward(inputs)
                self.assertEqual(initial.packed(), frozen.packed())
                self.assertEqual(frozen.packed(), forward(model.program, pack_columns(inputs), len(inputs)))
                for credit in trainer.backward_credit(frozen, terminal):
                    np.testing.assert_array_equal(credit, terminal)

                for index, span in enumerate((4, 5, 10, 15)):
                    cells = model.program.cells[index * 5:(index + 1) * 5]
                    inputs_from = tuple(range(4)) if index == 0 else (
                        tuple(range(4, 4 + span)) if kind == "accumulating" else
                        tuple(range(4 + (index - 1) * 5, 4 + index * 5))
                    )
                    self.assertTrue(all(cell.sources == inputs_from for cell in cells))
                    self.assertTrue(all(cell.train_mixer and cell.train_activation for cell in cells))
                if kind != "accumulating":
                    disabled = trainer.forward(inputs, disabled_shortcuts=(1,))
                    self.assertTrue(np.any(frozen.banks[1].outputs))
                    self.assertFalse(np.any(disabled.banks[1].outputs))
                    if kind == "xor":
                        self.assertFalse(np.any(frozen.banks[1].branch_outputs))
                        self.assertTrue(np.any(frozen.banks[1].d0))

    def test_residual_backward_matches_joint_scalar_forcing(self):
        inputs = _all_words(4)
        terminal = np.random.default_rng(112).integers(-10, 11, (len(inputs), 5)).astype(np.float32) / 8
        for kind in ("xor", "count_additive"):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(4, (5, 5), 3, 20, receiving_init="random",
                                                      connectivity=kind)
                trainer = ArrayTrainer(model, backward="additive")
                frozen = trainer.forward(inputs)
                self.assertEqual(frozen.packed(), forward(model.program, pack_columns(inputs), len(inputs)))
                expected = _scalar_backward(frozen.banks[0].outputs, trainer.banks[1], terminal, kind)
                np.testing.assert_array_equal(trainer.backward_credit(frozen, terminal)[0], expected)
                disabled = trainer.forward(inputs, disabled_shortcuts=(1,)).banks[1].outputs
                bank = trainer.banks[1]
                zero_skip = [[_scalar_output(row, mixer, table, receiver, kind, shortcut=False)
                              for receiver, (mixer, table) in enumerate(zip(bank.mixer, bank.activation, strict=True))]
                             for row in frozen.banks[0].outputs]
                np.testing.assert_array_equal(disabled, zero_skip)

    def test_repeated_source_cancellation_and_two_count_steps(self):
        inputs = _all_words(1)
        prior = trace_bank(inputs, [[[0, 1]]], [[0, 1]])
        for kind, mixer, table, expected in (
            ("xor", [[[0, 1]]], [[0, 1]], 0),
            ("count_additive", [[[1, 0]]], [[0, 1, 0]], 0),
            ("count_additive", [[[0, 1]]], [[0, 0, 1]], 1),
            ("count_additive", [[[0, 1]]], [[0, 1, 0]], 0),
        ):
            with self.subTest(kind=kind, mixer=mixer, table=table):
                trace = trace_residual(inputs, mixer, table, kind)
                credit = connected_backward((prior, trace), np.ones_like(inputs, dtype=np.float32),
                                            accumulating=False)
                np.testing.assert_array_equal(credit[0], expected)

    def test_accumulating_backward_merges_shorter_and_longer_local_routes(self):
        inputs = _all_words(4)
        widths = (3, 5, 4, 6)
        model = build_programmable_classifier(4, widths, 3, 24, receiving_init="random",
                                              connectivity="accumulating")
        trainer = ArrayTrainer(model, backward="additive")
        frozen = trainer.forward(inputs)
        terminal = np.random.default_rng(118).integers(-6, 7, (len(inputs), widths[-1])).astype(np.float32) / 8
        expected = [np.zeros((len(inputs), width), dtype=np.float32) for width in widths[:-1]] + [terminal]
        offsets = np.cumsum((0, *widths))
        for child in reversed(range(1, len(widths))):
            local = _scalar_backward(frozen.banks[child].inputs, trainer.banks[child], expected[child], "sequential")
            for parent in range(child):
                expected[parent] += local[:, offsets[parent]:offsets[parent + 1]]
        sole_route = _scalar_backward(frozen.banks[1].inputs, trainer.banks[1], expected[1], "sequential")
        self.assertTrue(np.any(expected[0] != sole_route))
        for actual, target in zip(trainer.backward_credit(frozen, terminal), expected, strict=True):
            np.testing.assert_array_equal(actual, target)

    def test_global_evidence_follows_residual_mixer_and_receiving_mutations(self):
        inputs = _all_words(4)
        labels = np.arange(len(inputs)) % 3
        for kind in ("xor", "count_additive"):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(4, (4, 4), 3, 20, receiving_init="random",
                                                      connectivity=kind)
                trainer = ArrayTrainer(model, backward="additive", policy="statistical", eta=1)
                bank = trainer.banks[1]
                update = trainer.step((inputs, labels))
                words, fitting = update.forward.banks[1].inputs, update.fitting[1]
                mixer_moments, receiving_moments = update.evidence[1]
                for actual, values, is_mixer in ((mixer_moments, bank.mixer, True),
                                                 (receiving_moments, bank.activation, False)):
                    first = np.zeros_like(values, dtype=np.float64)
                    second = first.copy()
                    for row, credit in zip(words, fitting, strict=True):
                        addresses = range(len(row)) if is_mixer else (None,)
                        for receiver, (mixer, table) in enumerate(zip(bank.mixer, bank.activation, strict=True)):
                            for source in addresses:
                                count = sum(int(mixer[index, bit]) for index, bit in enumerate(row))
                                if kind == "count_additive":
                                    count += int(row[receiver])
                                entry = (source, row[source]) if is_mixer else count
                                mutated = (mixer if is_mixer else table).copy()
                                output = []
                                for bit in (0, 1):
                                    mutated[entry] = bit
                                    output.append(_scalar_output(row, mutated if is_mixer else mixer,
                                                                 table if is_mixer else mutated, receiver, kind))
                                wish = credit[receiver] * (output[1] - output[0])
                                first[receiver][entry] += wish
                                second[receiver][entry] += wish**2
                    exponent = actual.exponent.astype(np.int32)
                    np.testing.assert_allclose(np.ldexp(actual.signed, exponent), first, rtol=2e-6, atol=1e-7)
                    np.testing.assert_allclose(np.ldexp(actual.squared, 2 * exponent), second, rtol=2e-6, atol=1e-7)

    def test_connected_checkpoint_restores_counts_and_learning(self):
        inputs = _all_words(4)
        labels = np.arange(len(inputs)) % 3
        settings = dict(objective="count", backward="additive", policy="statistical", eta=1, threshold=2)
        with TemporaryDirectory() as directory:
            path = Path(directory, "checkpoint.npz")
            for kind in ("accumulating", "xor", "count_additive"):
                with self.subTest(kind=kind):
                    model = build_programmable_classifier(4, (6,) * 4, 3, 39, initialization="identity",
                                                          connectivity=kind)
                    trainer = ArrayTrainer(model, **settings)
                    trainer.step((inputs, labels))
                    save_checkpoint(path, trainer, settings, {}, {}, ())
                    checkpoint = load_checkpoint(path)
                    restored = ArrayTrainer(checkpoint.model, state=checkpoint.state,
                                            optimizer_state=checkpoint.adaptation, **settings)
                    self.assertEqual(checkpoint.model.connectivity, kind)
                    previous = trainer.forward(inputs).packed()
                    self.assertEqual(previous, restored.forward(inputs).packed())
                    self.assertEqual(previous, forward(checkpoint.model.program, pack_columns(inputs), len(inputs)))
                    trainer.step((inputs, labels))
                    restored.step((inputs, labels))
                    self.assertEqual(trainer.snapshot(), restored.snapshot())
                    self.assertEqual(trainer.adaptation.to_payload(), restored.adaptation.to_payload())

    def test_closest_threshold_matches_all_possible_binary_steps(self):
        rng = np.random.default_rng(5)
        counts = rng.integers(0, 5, (13, 3))
        activation = rng.integers(0, 2, (3, 6))
        closest, metrics = closest_threshold(counts, activation)
        self.assertTrue(np.all(np.count_nonzero(np.diff(closest, axis=1), axis=1) <= 1))
        errors = 0
        for channel, row in enumerate(activation):
            addresses = counts[:, channel]
            target = row[addresses]
            candidates = [(addresses >= split) == increasing
                          for split in range(len(row) + 1) for increasing in (True, False)]
            best = min(np.count_nonzero(candidate != target) for candidate in candidates)
            self.assertEqual(np.count_nonzero(closest[channel, addresses] != target), best)
            errors += best
        self.assertEqual(metrics["probe_disagreement"], errors / counts.size)

    def test_restorations_and_graph_probes_are_read_only(self):
        inputs = _all_words(4)
        labels = np.arange(len(inputs)) % 3
        fitting = inputs[:8], labels[:8]
        independent = ((inputs[8:12], labels[8:12]),)
        validation = ((inputs[12:], labels[12:]),)
        for kind in ("accumulating", "xor", "count_additive"):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(4, (5,) * 4, 3, 24, initialization="identity",
                                                      connectivity=kind)
                trainer = ArrayTrainer(model, backward="additive", policy="statistical", threshold=2, eta=1)
                trainer.step(fitting)
                before = trainer.snapshot(), trainer.adaptation.to_payload()
                probe = probe_graph(trainer, fitting)
                for objective in ("raw", "count"):
                    self.assertEqual(len(probe["credit"][objective]["banks"]), 4)
                diagnostics = restorations(trainer, model, fitting, independent, validation)
                self.assertEqual([row["bank"] for row in diagnostics["restored_banks"]], [1, 2, 3, 4])
                self.assertEqual(len(diagnostics["closest_thresholds"]), 4)
                self.assertEqual(len(diagnostics["fixed_shortcuts"]), 0 if kind == "accumulating" else 3)
                self.assertEqual(diagnostics["fitted"]["separate_training"]["examples"], 4)
                self.assertEqual(diagnostics["fitted"]["validation"]["examples"], 4)
                for width, represented in zip((4, 5, 10, 15), diagnostics["structure"]["banks"], strict=True):
                    fan_in = width if kind == "accumulating" else min(width, 5)
                    self.assertEqual(represented["mixer_address_visits"]["available_entries"], 2 * fan_in * 5)
                self.assertEqual(before, (trainer.snapshot(), trainer.adaptation.to_payload()))
