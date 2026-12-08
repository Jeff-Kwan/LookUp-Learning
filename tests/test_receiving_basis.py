"""Independent Boolean basis, evidence, and continuation fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("receiving basis tests require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from experiments.step123_diagnostics import _adaptation_fingerprint
from experiments.step124_basis_diagnostics import _matched_evidence, interaction_fixtures, probe_basis_update
from lcl.architecture import build_programmable_classifier
from lcl.receiving_basis import BASIS_NAMES, BasisTrainer, receiving_basis


def _masks(name, size):
    """Scalar predicate evaluation, independent of the array transforms."""
    result = np.zeros((size, size), dtype=np.bool_)
    if name == "hierarchical":
        result[0, :] = True
        pending = [(0, size)]
        while pending:
            start, stop = pending.pop()
            if stop - start > 1:
                middle = (start + stop) // 2
                for address in range(middle, stop):
                    result[middle, address] = True
                pending.extend(((start, middle), (middle, stop)))
    else:
        for k in range(size):
            for address in range(size):
                if name == "point":
                    result[k, address] = address == k
                elif name == "threshold":
                    result[k, address] = address >= k
                else:
                    result[k, address] = (address & k) == k
    return result


def _values(moments):
    exponent = moments.exponent.astype(np.int32)
    return (np.ldexp(moments.signed.astype(np.float64), exponent),
            np.ldexp(moments.squared.astype(np.float64), 2 * exponent))


def _trainer(model, basis, *, snapshot=None, adaptation=None, commitment="fixed"):
    return BasisTrainer(model, state=snapshot, optimizer_state=adaptation, basis=basis, threshold=2,
                        policy="statistical", backward="fanout", objective="count", eta=1, seed=124,
                        commitment=commitment)


class ReceivingBasisTests(unittest.TestCase):
    def test_inverse_matches_independent_triangular_oracle_on_odd_domains(self):
        rng = np.random.default_rng(124)
        for size in (1, 2, 3, 5, 8, 17, 32, 53, 785):
            table = rng.integers(0, 2, (2, size), dtype=np.bool_)
            for name in BASIS_NAMES:
                with self.subTest(size=size, basis=name):
                    basis = receiving_basis(name, size)
                    masks = _masks(name, size)
                    # Triangular with unit diagonal, so sequential substitution
                    # determines all coefficients uniquely on this domain.
                    np.testing.assert_array_equal(np.diag(masks), True)
                    self.assertFalse(np.tril(masks, -1).any())
                    expected = table.copy()
                    for address in range(size):
                        expected[:, address] ^= np.logical_xor.reduce(
                            expected[:, :address] & masks[:address, address], axis=1, initial=False,
                        )
                    coefficients = basis.encode(table)
                    np.testing.assert_array_equal(coefficients, expected)
                    np.testing.assert_array_equal(basis.decode(coefficients), table)

    def test_coefficients_toggle_exact_predicate_and_match_scalar_moments(self):
        rng = np.random.default_rng(863)
        size, width = 11, 3
        counts = rng.integers(0, size, (47, width), dtype=np.int16)
        wishes = rng.integers(-4, 5, (47, width)).astype(np.float32) / 8
        table = rng.integers(0, 2, (width, size), dtype=np.bool_)
        for name in BASIS_NAMES:
            with self.subTest(basis=name):
                basis = receiving_basis(name, size)
                masks = _masks(name, size)
                coefficients = basis.encode(table)
                raw_first = np.zeros((width, size))
                raw_second = np.zeros((width, size))
                for coefficient in range(size):
                    proposal = coefficients.copy()
                    proposal[:, coefficient] ^= True
                    candidate = basis.decode(proposal)
                    np.testing.assert_array_equal(table ^ candidate, np.broadcast_to(masks[coefficient], table.shape))
                    for i, (row, q) in enumerate(zip(counts, wishes, strict=True)):
                        for receiver in range(width):
                            s = row[receiver]
                            e = (int(candidate[receiver, s]) - int(table[receiver, s])) * float(q[receiver])
                            raw_first[receiver, coefficient] += e
                            raw_second[receiver, coefficient] += e * e
                actual_first, actual_second = _values(basis.opposing_moments(counts, wishes, table))
                np.testing.assert_array_equal(actual_first, raw_first)
                np.testing.assert_array_equal(actual_second, raw_second)

    def test_robust_scales_keep_tiny_evidence_for_predicates_not_touching_large_evidence(self):
        counts = np.array([[3], [8]], dtype=np.intp)
        weights = np.array([[2.0**90], [2.0**-145]], dtype=np.float32)
        table = np.zeros((1, 11), dtype=np.bool_)
        for name in BASIS_NAMES:
            with self.subTest(basis=name), np.errstate(all="raise"):
                moments = receiving_basis(name, 11).opposing_moments(counts, weights, table)
                self.assertEqual(moments.broad_groups, 1)
                first, second = _values(moments)
                expected = _masks(name, 11)[:, 8] & ~_masks(name, 11)[:, 3]
                self.assertTrue(expected[8])
                np.testing.assert_array_equal(first[0, expected], float(weights[1, 0]))
                np.testing.assert_array_equal(second[0, expected], float(weights[1, 0]) ** 2)
                np.testing.assert_array_equal(moments.support()[0, expected], 1.0)

    def test_overlap_and_shared_history_fixtures(self):
        report = interaction_fixtures()
        self.assertEqual(report["interactions"]["beneficial"], {"isolated": [16, 16], "joint": 64, "closed_form": 64})
        self.assertEqual(report["interactions"]["destructive"], {"isolated": [16, 16], "joint": -32, "closed_form": -32})
        self.assertTrue(report["identical_predicates"]["individually_supported_H2"])
        self.assertFalse(report["identical_predicates"]["joint_toggles_occupied_address"])
        self.assertEqual(report["shared_history"]["frozen_first"], [8, 8, 8, 8])
        self.assertEqual(report["shared_history"]["coefficient_first_after_one_independent_reset"], [0, 8, 8, 8])
        self.assertEqual(report["shared_history"]["reconstructed_first_after_executable_change"], [-8, -8, -8, -8])

    def test_matched_executables_and_immutable_intervention_replays(self):
        rng = np.random.default_rng(186)
        model = build_programmable_classifier(19, (13,), 3, 124)
        batch = (rng.integers(0, 2, (64, 19), dtype=np.bool_), rng.integers(0, 3, 64))
        point = _matched_evidence(_trainer(model, "point"), batch)
        for name in BASIS_NAMES:
            with self.subTest(basis=name):
                trainer = _trainer(model, name)
                evidence = _matched_evidence(trainer, batch)
                self.assertEqual(evidence["matched_fingerprints"], point["matched_fingerprints"])
                before = tuple(trainer.banks), trainer.head_bits
                update = trainer.step(batch)
                saved = trainer.snapshot(), _adaptation_fingerprint(trainer)
                report = probe_basis_update(trainer, before, update, batch, batch, objective="count")
                self.assertEqual((trainer.snapshot(), _adaptation_fingerprint(trainer)), saved)
                bank = report["receiving_predicate_replay"]["bank0.receiving"]
                self.assertEqual(bank["update_batch"]["changed_lut_entries"],
                                 update.entries["bank0.receiving"].metrics["decoded_lut_changes"])
                self.assertEqual(bank["committed_coefficients"], int(update.entries["bank0.receiving"].accepted.sum()))

    def test_npz_round_trip_continues_coefficients_moments_and_rng_bitwise(self):
        rng = np.random.default_rng(193)
        model = build_programmable_classifier(19, (13,), 3, 124)
        batches = [(rng.integers(0, 2, (64, 19), dtype=np.bool_), rng.integers(0, 3, 64)) for _ in range(5)]
        for name in BASIS_NAMES[1:]:
            with self.subTest(basis=name), TemporaryDirectory() as work:
                live = _trainer(model, name, commitment="evidence")
                for batch in batches[:3]:
                    live.step(batch)
                configuration = {"policy": "statistical", "threshold": 2, "basis": name}
                file = Path(work) / "test.npz"
                save_checkpoint(file, live, configuration, {}, {}, ())
                saved = load_checkpoint(file, configuration=configuration)
                replay = _trainer(saved.model, saved.configuration["basis"], snapshot=saved.state,
                                  adaptation=saved.adaptation, commitment="evidence")
                for batch in batches[3:]:
                    expected, actual = live.step(batch), replay.step(batch)
                    for key in expected.entries:
                        np.testing.assert_array_equal(actual.entries[key].accepted, expected.entries[key].accepted)
                    self.assertEqual(live.snapshot(), replay.snapshot())
                    self.assertEqual(_adaptation_fingerprint(live), _adaptation_fingerprint(replay))


if __name__ == "__main__":
    unittest.main()
