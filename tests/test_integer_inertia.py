from random import Random
import unittest

from lrp import Cell, Program, batch_mask, fit_lut, forward
from lrp.optimization import accept_update, entry_evidence, initialize_state, propose_update


def evidence(*values):
    return (values + (0,) * (8 - len(values)),)


class IntegerInertiaTests(unittest.TestCase):
    def setUp(self):
        self.program = Program(1, (Cell(0, (0, 0, 0)),), (1,))
        self.trainable = (1,)
        self.initial = initialize_state(self.program, self.trainable)

    def test_threshold_one_matches_original_fitter_on_frozen_traces(self):
        rng = Random(50521)
        for size in (1, 8, 73):
            mask = batch_mask(size)
            for _ in range(12):
                program = Program(
                    3,
                    (
                        Cell(rng.randrange(256), (0, 1, 2)),
                        Cell(rng.randrange(256), (3, 0, 0)),
                        Cell(rng.randrange(256), (4, 3, 2)),
                        Cell(0xE8, (3, 4, 5)),
                    ),
                    (6,),
                )
                trainable = (5, 3, 4)
                trace = forward(program, tuple(rng.getrandbits(size) for _ in range(3)), size)
                ones = [rng.getrandbits(size) for _ in trace]
                preference = tuple((rng.getrandbits(size) & ~one, one) for one in ones)
                weights = entry_evidence(program, trace, preference, trainable, size)
                original = initialize_state(program, trainable)
                proposed = propose_update(original, trainable, weights, 1)
                for index in trainable:
                    cell = program.cells[index - 3]
                    expected, _ = fit_lut(
                        *(trace[src] for src in cell.sources), *preference[index], cell.table, mask
                    )
                    self.assertEqual(proposed.program.cells[index - 3].table, expected)
                self.assertEqual(proposed.pressures, original.pressures)
                self.assertEqual(proposed.program.cells[3], program.cells[3])

    def test_opposing_evidence_flips_only_at_threshold_and_resets(self):
        state = self.initial
        for steps in (1, 2):
            state = propose_update(state, self.trainable, evidence(1), 3)
            self.assertIs(state.program, self.program)
            self.assertEqual(state.pressures, evidence(steps))
        state = propose_update(state, self.trainable, evidence(1), 3)
        self.assertEqual(state.program.cells[0].table, 1)
        self.assertEqual(state.pressures, evidence(0))
        state = propose_update(state, self.trainable, evidence(-3), 3)
        self.assertEqual(state, self.initial)

    def test_support_reduces_pressure_and_absence_preserves_pressure(self):
        state = propose_update(self.initial, self.trainable, evidence(2, 1), 4)
        state = propose_update(state, self.trainable, evidence(-1, 0), 4)
        self.assertEqual(state.pressures, evidence(1, 1))
        state = propose_update(state, self.trainable, evidence(-9, 0), 4)
        self.assertEqual(state.pressures, evidence(0, 1))
        self.assertIs(state.program, self.program)

    def test_transactional_rejection_and_unconditional_commit(self):
        first = propose_update(self.initial, self.trainable, evidence(2, 2), 4)
        self.assertIs(first.program, self.initial.program)
        self.assertEqual(accept_update(self.initial, first, 6, 6), (first, True))
        candidate = propose_update(first, self.trainable, evidence(2, 1), 4)
        self.assertEqual(candidate.program.cells[0].table, 1)
        self.assertEqual(candidate.pressures, evidence(0, 3))
        self.assertEqual(accept_update(first, candidate, 6, 7), (first, False))
        self.assertEqual(accept_update(first, candidate, 6, 7, unconditional=True), (candidate, True))
        self.assertEqual(first.pressures, evidence(2, 2))

    def test_fingerprint_distinguishes_pressure_only_updates_and_recognizes_cycle(self):
        state = self.initial
        visited = {state.fingerprint()}
        for index, sign in enumerate((1, 1, -1, -1), 1):
            updated = propose_update(state, self.trainable, evidence(sign), 2)
            self.assertEqual(updated.fingerprint() in visited, index == 4)
            if index in (1, 3):
                self.assertIs(updated.program, state.program)
                self.assertEqual(forward(updated.program, (0,), 1), forward(state.program, (0,), 1))
            visited.add(updated.fingerprint())
            state = updated
        self.assertEqual(state, self.initial)

    def test_validation_rejects_invalid_evidence_or_indices(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            initialize_state(self.program, (1, 1))
        with self.assertRaisesRegex(ValueError, "cell output"):
            initialize_state(self.program, (0,))
        with self.assertRaisesRegex(ValueError, "threshold"):
            propose_update(self.initial, self.trainable, evidence(1), 0)
        with self.assertRaisesRegex(ValueError, "eight"):
            propose_update(self.initial, self.trainable, ((1,),), 1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            entry_evidence(self.program, (0, 0), ((0, 0), (1, 1)), self.trainable, 1)
