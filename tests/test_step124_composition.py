"""Independent checks of persistent state and reversible coupling."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("connected composition checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step124_composition import probe_composition, readout_ablations
from lcl.adaptation import mixer_moments, receiving_moments
from lcl.architecture import build_programmable_classifier, model_from_payload, model_to_payload
from lcl.behavior import dense_backward
from lcl.connectivity import invert_coupling, trace_coupling
from lcl.dense import DenseReceiver
from lcl.kernels import pack_columns
from lcl.learner import ArrayTrainer
from lcl.program import forward


def _words(width):
    return ((np.arange(2**width)[:, None] >> np.arange(width)) & 1).astype(np.uint8)


def _correction(inputs, mixer, table):
    votes = np.where(inputs[:, None, :], mixer[None, :, :, 1], mixer[None, :, :, 0])
    counts = votes.sum(axis=-1, dtype=np.intp)
    return table[np.arange(len(table)), counts].astype(np.int8)


def _scalar_class_scores(model, rows, forced_signals, value):
    program = model.program
    result = []
    for inputs, forcing in zip(rows, forced_signals, strict=True):
        signals = inputs.tolist()
        for index, cell in enumerate(program.cells, program.n_inputs):
            if index == forcing:
                bit = value
            elif isinstance(cell, DenseReceiver):
                count = sum((cell.mixer >> (2 * i + signals[source])) & 1 for i, source in enumerate(cell.sources))
                bit = (cell.activation >> count) & 1
                if cell.shortcut_kind == "xor":
                    bit ^= signals[cell.shortcut]
            else:
                bit = (cell.table >> signals[cell.sources[0]]) & 1
            signals.append(bit)
        votes = np.asarray([signals[i] for i in program.outputs])
        result.append(votes.reshape(model.classes, -1).sum(axis=1))
    return np.asarray(result)


def _scalar_wishes(model, trainer, frozen, terminal):
    """Compute local differences by executing the receiver rather than its derivative."""
    n_inputs = model.program.n_inputs
    wishes = np.zeros((len(terminal), sum(model.hidden_widths)), dtype=np.float32)
    wishes[:, np.asarray(model.readout_sources) - n_inputs] = terminal
    start = wishes.shape[1]
    for trace, bank in reversed(tuple(zip(frozen.banks[1:], trainer.banks[1:], strict=True))):
        width = trace.outputs.shape[1]
        start -= width
        outgoing = wishes[:, start:start + width]
        cells = model.program.cells[start:start + width]
        for index, source in enumerate(cells[0].sources):
            zero, one = trace.inputs.copy(), trace.inputs.copy()
            zero[:, index], one[:, index] = 0, 1
            a, b = (_correction(values, bank.mixer, bank.activation) for values in (zero, one))
            if cells[0].shortcut is not None:
                skip = trace.outputs ^ trace.branch_outputs
                a, b = a ^ skip, b ^ skip
            wishes[:, source - n_inputs] += (outgoing * (b - a)).sum(axis=1)
        for index, cell in enumerate(cells):
            if cell.shortcut is not None:
                correction = _correction(trace.inputs, bank.mixer, bank.activation)
                wishes[:, cell.shortcut - n_inputs] += outgoing[:, index] * ((correction[:, index] ^ 1) - correction[:, index])
    return tuple(np.split(wishes, np.cumsum(model.hidden_widths)[:-1], axis=1))


class Step124CompositionTests(unittest.TestCase):
    def test_persistent_packed_forward_and_complete_readout_wiring(self):
        model = build_programmable_classifier(7, (2, 3, 4, 2), 3, 42, connectivity="persistent")
        trainer = ArrayTrainer(model, backward="additive")
        inputs = _words(7)
        frozen = trainer.forward(inputs)
        self.assertEqual(model.votes_per_class, 11)
        self.assertEqual(model.readout_sources, tuple(range(7, 18)))
        self.assertEqual([bank.inputs.shape[1] for bank in frozen.banks], [7, 2, 5, 9])
        for i, state in enumerate(frozen.states()):
            np.testing.assert_array_equal(state, np.concatenate([bank.outputs for bank in frozen.banks[:i + 1]], axis=1))
        np.testing.assert_array_equal(frozen.head.features, frozen.states()[-1])
        self.assertEqual(frozen.packed(), forward(model.program, pack_columns(inputs), len(inputs)))
        self.assertEqual(model_from_payload(model_to_payload(model)), model)

    def test_identity_coupling_matches_shallow_seed_and_has_trainable_correction(self):
        shallow = build_programmable_classifier(7, (8,), 3, 44)
        model = build_programmable_classifier(7, (8, 4, 4, 4), 3, 44, initialization="identity",
                                              connectivity="coupling")
        simple = ArrayTrainer(shallow)
        trainer = ArrayTrainer(model, backward="additive", objective="count", policy="statistical", threshold=2)
        inputs = _words(7)
        a, b = simple.forward(inputs), trainer.forward(inputs)
        np.testing.assert_array_equal(a.head.tables, b.head.tables)
        np.testing.assert_array_equal(a.head.scores, b.head.scores)
        for state in b.states():
            np.testing.assert_array_equal(state, a.banks[0].outputs)
        for cell in model.program.cells[8:20]:
            self.assertNotIn(cell.shortcut, cell.sources)
            self.assertTrue(cell.train_activation and cell.train_mixer)
        report = probe_composition(trainer, (inputs, np.arange(len(inputs)) % 3))
        for item in report["composition_banks"][1:]:
            self.assertTrue(item["inverse_roundtrip"])
            self.assertEqual(item["correction_ones"], 0)
            self.assertGreater(item["parameter_opportunities"]["mixer"]["observed"], 0)
            self.assertGreater(item["parameter_opportunities"]["receiving"]["observed"], 0)

    def test_random_coupling_preserves_all_states_and_has_exact_local_credit(self):
        inputs = _words(6)
        a, b = np.split(inputs, 2, axis=1)
        rng = np.random.default_rng(41)
        mixer = rng.integers(0, 2, (3, 3, 2), dtype=np.uint8)
        table = rng.integers(0, 2, (3, 4), dtype=np.uint8)
        outgoing = rng.integers(-4, 5, (len(inputs), 3)).astype(np.float32)
        trace = trace_coupling(a, b, mixer, table)
        correction = _correction(a, mixer, table)
        np.testing.assert_array_equal(trace.outputs, b ^ correction)
        stacked = np.concatenate((a, trace.outputs), axis=1)
        self.assertEqual(len(np.unique(stacked, axis=0)), len(inputs))
        np.testing.assert_array_equal(invert_coupling(stacked, mixer, table), inputs)
        left = np.concatenate((a ^ _correction(b, mixer, table), b), axis=1)
        np.testing.assert_array_equal(invert_coupling(left, mixer, table, update_left=True), inputs)
        estimated, _ = dense_backward(trace, outgoing, sensitive_counts=False)
        for source in range(a.shape[1]):
            low, high = a.copy(), a.copy()
            low[:, source], high[:, source] = 0, 1
            actual = (_correction(high, mixer, table) ^ b).astype(np.int8) - (_correction(low, mixer, table) ^ b)
            np.testing.assert_array_equal(estimated[:, source], (outgoing * actual).sum(axis=1))
        np.testing.assert_array_equal(trace.joint_source_sensitivity, 1 - 2 * correction)
        current_count = trace.counts[:, 0]
        for address in range(table.shape[1]):
            lo, hi = table.copy(), table.copy()
            lo[0, address], hi[0, address] = 0, 1
            changed = ((_correction(a, mixer, hi) ^ b).astype(np.int8) - (_correction(a, mixer, lo) ^ b))[:, 0]
            np.testing.assert_array_equal(changed, (current_count == address) * trace.receiving_direction[:, 0])
        mutable_bit = mixer[0, 0, 0]
        mutated = mixer.copy()
        mutated[0, 0, 0] ^= 1
        changed = ((_correction(a, mutated, table) ^ b).astype(np.int8) - (_correction(a, mixer, table) ^ b))[:, 0]
        expected = trace.d0[:, 0] if mutable_bit == 0 else -trace.d1[:, 0]
        np.testing.assert_array_equal(changed, expected * (a[:, 0] == 0))

    def test_reverse_merges_and_sampled_force_match_independent_oracles(self):
        inputs = _words(4)
        for kind, widths in (("persistent", (4, 3, 2, 2)), ("coupling", (6, 3, 3, 3))):
            with self.subTest(kind=kind):
                model = build_programmable_classifier(4, widths, 3, 12, connectivity=kind, receiving_init="random")
                trainer = ArrayTrainer(model, backward="additive")
                frozen = trainer.forward(inputs)
                terminal = np.arange(len(inputs) * model.votes_per_class, dtype=np.float32)
                terminal = terminal.reshape(len(inputs), -1) % 7 - 3
                actual = trainer.backward_credit(frozen, terminal)
                reference = _scalar_wishes(model, trainer, frozen, terminal)
                for current, expected in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(current, expected)
                for bank, width in enumerate(widths):
                    columns = np.arange(len(inputs)) % width
                    forced_signals = model.program.n_inputs + sum(widths[:bank]) + columns
                    for value in (0, 1):
                        got = trainer.forward(inputs, forced_feature=(bank, columns, value)).head.scores
                        expected = _scalar_class_scores(model, inputs, forced_signals, value)
                        np.testing.assert_array_equal(got, expected)

    def test_graph_checkpoint_and_frozen_diagnostics_preserve_all_state(self):
        inputs = _words(6)
        labels = np.arange(len(inputs)) % 3
        settings = dict(objective="count", backward="additive", policy="statistical", eta=.4, threshold=2)
        for kind, widths in (("persistent", (6, 6, 6, 6)), ("coupling", (8, 4, 4, 4))):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                model = build_programmable_classifier(6, widths, 3, 39, connectivity=kind)
                trainer = ArrayTrainer(model, **settings)
                update = trainer.step((inputs, labels))
                for bank, (trace, fitting, initial) in enumerate(zip(update.forward.banks, update.fitting,
                                                                       ArrayTrainer(model).banks, strict=True)):
                    a, b = update.evidence[bank]
                    np.testing.assert_array_equal(a.signed, mixer_moments(trace, fitting).signed)
                    receiving = fitting if bank == 0 or kind != "coupling" else fitting * trace.receiving_direction
                    direct = receiving_moments(trace, receiving, initial.activation.shape[1])
                    np.testing.assert_array_equal(b.squared, direct.squared)
                before = trainer.snapshot(), trainer.adaptation.to_payload()
                probe_composition(trainer, (inputs, labels))
                ablated = readout_ablations(trainer, model, ((inputs[:32], labels[:32]),), ((inputs[32:], labels[32:]),))
                self.assertEqual(sum(row["direct_readout_features"] for row in ablated), model.votes_per_class)
                self.assertEqual(before, (trainer.snapshot(), trainer.adaptation.to_payload()))
                path = Path(directory, "checkpoint.npz")
                save_checkpoint(path, trainer, settings, {}, {}, ())
                loaded = load_checkpoint(path)
                restored = ArrayTrainer(loaded.model, state=loaded.state, optimizer_state=loaded.adaptation, **settings)
                np.testing.assert_array_equal(trainer.forward(inputs).head.scores, restored.forward(inputs).head.scores)
                trainer.step((inputs, labels))
                restored.step((inputs, labels))
                self.assertEqual(trainer.snapshot(), restored.snapshot())
                self.assertEqual(trainer.adaptation.to_payload(), restored.adaptation.to_payload())


if __name__ == "__main__":
    unittest.main()
