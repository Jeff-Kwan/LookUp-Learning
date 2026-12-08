"""Dense architecture composition, frozen training, and persistence checks."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lrp.architecture import architecture_summary, build_network, load_model, model_from_payload, model_to_payload, save_model
from lrp.bitvectors import pack
from lrp.dense import DenseReceiver, masked_hamming
from lrp.dense_architecture import build_dense_classifier
from lrp.optimization import initialize_state
from lrp.program import Cell, Xor, forward
from lrp.training import evaluate, train_batch


def _columns(rows):
    return tuple(pack(column) for column in zip(*rows, strict=True))


def _scalar_trace(model, row, *, hamming=False):
    signals = list(row)
    for cell in model.program.cells:
        if isinstance(cell, DenseReceiver):
            if hamming:
                value = masked_hamming(cell, pack(signals))
            else:
                votes = sum(
                    (cell.mixer >> (2 * slot + signals[source])) & 1
                    for slot, source in enumerate(cell.sources)
                )
                value = (cell.activation >> votes) & 1
        elif isinstance(cell, Cell):
            address = sum(signals[source] << slot for slot, source in enumerate(cell.sources))
            value = (cell.table >> address) & 1
        elif isinstance(cell, Xor):
            value = sum(signals[source] for source in cell.sources) % 2
        else:
            raise AssertionError(f"unexpected test node {cell!r}")
        signals.append(value)
    return tuple(signals)


class DenseArchitectureTests(unittest.TestCase):
    def test_sequential_accumulating_and_residual_match_independent_trace(self):
        rows = tuple(product((0, 1), repeat=5))
        inputs = _columns(rows)
        for composition, counts, layer_names, final_slots in (
            ("sequential", (5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4),
             ("dense_1", "dense_2", "dense_3", "output"), set(range(13, 17))),
            ("accumulating", (5, 5, 5, 5, 9, 9, 9, 9, 13, 13, 13, 13),
             ("dense_1", "dense_2", "dense_3", "output"), set(range(13, 17))),
            ("residual", (5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4),
             ("dense_1", "dense_2", "residual_2", "dense_3", "residual_3", "output"), set(range(21, 25))),
        ):
            for dense_head in (False, True):
                with self.subTest(composition=composition, dense_head=dense_head):
                    model = build_dense_classifier(5, (4, 4, 4), 2, 5, 921, activation="random",
                                                   composition=composition, dense_head=dense_head)
                    program = model.program
                    body_cells = program.cells[:-10]
                    self.assertEqual(tuple(len(c.sources) for c in body_cells if isinstance(c, DenseReceiver)), counts)
                    self.assertEqual(model.layer_names, layer_names)
                    for head in program.cells[-10:]:
                        self.assertTrue(set(head.sources) <= final_slots)
                        self.assertEqual(isinstance(head, DenseReceiver), dense_head)
                    if composition == "residual":
                        self.assertEqual(tuple(c.sources for c in body_cells[8:12]), tuple(zip(range(5, 9), range(9, 13))))
                        self.assertEqual(tuple(c.sources for c in body_cells[16:20]), tuple(zip(range(13, 17), range(17, 21))))
                        self.assertTrue(all(isinstance(body_cells[i], Xor) for i in (*range(8, 12), *range(16, 20))))
                    direct = forward(program, inputs, len(rows))
                    self.assertEqual(direct, _columns([_scalar_trace(model, row) for row in rows]))
                    self.assertEqual(direct, _columns([_scalar_trace(model, row, hamming=True) for row in rows]))

    def test_paired_family_switches_keep_stored_parameters_and_forward_state(self):
        rows = tuple(product((0, 1), repeat=5))
        labels = tuple((r[0] + r[1] + r[-1]) % 2 for r in rows)
        inputs = _columns(rows)
        base_parameters = expected = None
        for family in ("threshold", "parity", "random"):
            for train_mixer, train_activation in ((True, True), (True, False), (False, True), (False, False)):
                model = build_dense_classifier(
                    5, (4,), 2, 8, 42, activation=family, train_mixer=train_mixer,
                    train_activation=train_activation,
                )
                body = model.program.cells[:4]
                frozen = tuple((cell.mixer, cell.activation) for cell in body)
                trace = forward(model.program, inputs, len(labels))
                if train_mixer and train_activation:
                    base_parameters = frozen
                    expected = trace
                else:
                    self.assertEqual(frozen, base_parameters)
                    self.assertEqual(trace, expected)
                accounting = architecture_summary(model)
                dense_adjustable = 4 * (10 * train_mixer + 6 * train_activation)
                head_adjustable = 16 * 8
                self.assertEqual(accounting["optimizer_state_entries"], dense_adjustable + head_adjustable)
                self.assertEqual(accounting["stored_executable_bits"], 4 * 16 + head_adjustable)
                self.assertEqual(accounting["frozen_executable_bits"], 4 * 16 - dense_adjustable)
                self.assertEqual(accounting["dense_potential_dependencies"], 20)
                self.assertEqual(accounting["dense_nonconstant_connections"], sum(
                    code in (1, 2) for cell in body for code in cell.mixer_codes
                ))
                state = initialize_state(model.program, model.program.trainable_signals)
                update = train_batch(model, state, inputs, labels, threshold=1, margin=1)
                final_body = update.state.program.cells[:4]
                if not train_mixer:
                    self.assertEqual([c.mixer for c in body], [c.mixer for c in final_body])
                if not train_activation:
                    self.assertEqual([c.activation for c in body], [c.activation for c in final_body])
                self.assertNotEqual(update.state.program.cells[4:], model.program.cells[4:])
                self.assertEqual(state.program, model.program)

    def test_executable_v5_roundtrip_keeps_flags_and_reads_legacy_v1(self):
        model = build_dense_classifier(6, (4, 4), 2, 3, 133, activation="parity",
                                       composition="residual", train_mixer=False, train_activation=True,
                                       dense_head=True)
        rows = tuple(product((0, 1), repeat=6))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "dense.json"
            save_model(model, path)
            payload = json.loads(path.read_text())
            self.assertEqual(payload["format"], "lrp-classifier-v5")
            self.assertNotIn("pressures", payload)
            loaded = load_model(path)
        self.assertEqual(loaded, model)
        self.assertEqual(forward(loaded.program, _columns(rows), len(rows)),
                         _columns([_scalar_trace(model, row) for row in rows]))
        self.assertEqual(payload["cells"][0][4:], [False, True])
        self.assertTrue(all(row[4:] == [True, True] for row in payload["cells"][-6:]))
        with self.assertRaisesRegex(ValueError, "unsupported cell kind"):
            model_from_payload({**payload, "format": "lrp-classifier-v4"})

        legacy = build_network(6, (4, 4), 2, 3, 133, arity=3)
        legacy_payload = model_to_payload(legacy)
        self.assertEqual(legacy_payload["format"], "lrp-classifier-v1")
        self.assertEqual(model_from_payload(legacy_payload), legacy)

    def test_omitting_external_wishes_leaves_updates_exact_and_validation_read_only(self):
        rows = tuple(product((0, 1), repeat=6))
        columns = _columns(rows)
        labels = tuple((r[0] + r[1] + r[-1]) % 2 for r in rows)
        for composition in ("sequential", "accumulating", "residual"):
            model = build_dense_classifier(6, (4, 4), 2, 7, 201, activation="random", composition=composition)
            for mode in ("consensus", "signed-normalized"):
                with self.subTest(composition=composition, mode=mode):
                    previous = initialize_state(model.program, model.program.trainable_signals)
                    for step in range(3):
                        eager = train_batch(model, previous, columns, labels, threshold=4, margin=2,
                                            credit_merge=mode, propagate_inputs=True)
                        omitted = train_batch(model, previous, columns, labels, threshold=4, margin=2,
                                              credit_merge=mode, propagate_inputs=False)
                        self.assertEqual(omitted.trace, eager.trace)
                        self.assertEqual(omitted.evidence, eager.evidence)
                        self.assertEqual(omitted.state, eager.state)
                        self.assertEqual(omitted.preferences[6:], eager.preferences[6:])
                        self.assertEqual(omitted.preferences[:6], ((0, 0),) * 6)
                        baseline = eager.state.fingerprint()
                        evaluate(replace(model, program=eager.state.program), ((columns, labels),), margin=2)
                        self.assertEqual(eager.state.fingerprint(), baseline)
                        previous = eager.state


if __name__ == "__main__":
    unittest.main()
