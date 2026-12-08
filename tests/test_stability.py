"""Check controlled statistical proposals, observation counts, and restart."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("stability checks require NumPy") from None

from experiments.step122_checkpoint import load_checkpoint, save_checkpoint
from lcl.adaptation import _ZERO, ScaledMoments, receiving_moments
from lcl.architecture import build_programmable_classifier
from lcl.learner import ArrayTrainer
from lcl.stability import StabilityTrainer, count_decision


class _SingleHeadEdit(StabilityTrainer):
    """Keep the actual forward path and supply one known supported head edit."""

    def __init__(self, *args, classes, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_classes = classes
        self.head_bits[:] = False

    def _global_evidence(self, frozen, fitting, direct, timing, **kwargs):
        families, evidence = super()._global_evidence(frozen, fitting, direct, timing, **kwargs)
        forced = {}
        for name, (bits, observations) in families.items():
            signed = np.zeros_like(observations.signed)
            squared = np.zeros_like(observations.squared)
            exponent = np.full_like(observations.exponent, _ZERO)
            if name == "head":
                address = int(frozen.head.features[0, 0])
                for cls in self.test_classes:
                    row = cls * self.model.votes_per_class
                    signed[row, address] = 4
                    squared[row, address] = 4
                    exponent[row, address] = 0
            forced[name] = bits, ScaledMoments(signed, squared, exponent)
        return forced, evidence


class StabilityTests(unittest.TestCase):
    def test_loss_comparison_matches_rational_oracle(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            before = rng.integers(0, 129, size=(3, 10))
            after = rng.integers(0, 129, size=(3, 10))
            labels = rng.integers(0, 10, size=3)
            old, new = Fraction(1), Fraction(1)
            for a, b, y in zip(before, after, labels, strict=True):
                old *= Fraction(int(a[y]) + 1, int(a.sum()) + len(a))
                new *= Fraction(int(b[y]) + 1, int(b.sum()) + len(b))
            _, sign = count_decision(before, after, labels)
            self.assertEqual(sign, (new > old) - (new < old))
        before = np.array([[1, 2], [3, 1]])
        self.assertEqual(count_decision(before, before[::-1], np.array([0, 0])), (0.0, 0))
        extreme = np.array([[128, 0], [0, 128]])
        self.assertEqual(count_decision(extreme, extreme[::-1], np.array([0, 0])), (0.0, 0))

    def test_provisional_acceptance_rejection_and_tie_preserve_correct_state(self):
        model = build_programmable_classifier(4, (4,), 2, 9)
        batch = np.zeros((4, 4), dtype=bool), np.zeros(4, dtype=np.intp)
        for classes, accepted, tie in (((0,), True, False), ((1,), False, False), ((0, 1), False, True)):
            with self.subTest(classes=classes):
                trainer = _SingleHeadEdit(model, mode="acceptance", classes=classes, threshold=2)
                before = trainer.snapshot()
                update = trainer.step(batch)
                fit = update.entries["head"]
                self.assertEqual(update.collective["accepted_proposal"], accepted)
                self.assertEqual(update.collective["objective_tie"], tie)
                self.assertEqual(update.collective["proposed"], len(classes))
                self.assertEqual(update.collective["rejected"], 0 if accepted else len(classes))
                self.assertEqual(float(fit.moments.signed.sum()), 0 if accepted else 4 * len(classes))
                self.assertEqual(float(fit.moments.squared.sum()), 0 if accepted else 4 * len(classes))
                np.testing.assert_array_equal(fit.support[fit.eligible], np.full(len(classes), 2))
                if accepted:
                    self.assertGreater(update.collective["fit_gain"], 0)
                    self.assertNotEqual(trainer.snapshot(), before)
                else:
                    self.assertEqual(trainer.snapshot(), before)
                    trainer.step(batch)
                    self.assertEqual(float(trainer.adaptation.states["head"].signed.sum()), 8 * len(classes))

    def test_staggered_policies_observe_every_family_and_keep_deferred_moments(self):
        model = build_programmable_classifier(6, (8, 8), 3, 46, initialization="identity")
        rng = np.random.default_rng(4)
        batch = rng.integers(0, 2, (24, 6), dtype=np.uint8), rng.integers(0, 3, 24)
        for mode in ("alternating", "synchronous_half"):
            with self.subTest(mode=mode):
                learner = StabilityTrainer(model, mode=mode, backward="fanout", threshold=.25)
                for number in range(2):
                    update = learner.step(batch)
                    self.assertEqual(set(update.entries), {"bank0.mixer", "bank0.receiving",
                                                          "bank1.mixer", "bank1.receiving", "head"})
                    denied = ["receiving" if number == 0 else "mixer"] if mode == "alternating" else (
                        [] if number == 0 else ["mixer", "receiving"]
                    )
                    for name, fit in update.entries.items():
                        if name.rsplit(".", 1)[-1] in denied:
                            self.assertFalse(fit.accepted.any(), name)
                            self.assertGreater(fit.metrics["nonzero_evidence"], 0, name)
                            self.assertEqual(fit.metrics["deferred"], fit.metrics["eligible"])
                            self.assertTrue(np.any(fit.moments.squared > 0))
                        else:
                            np.testing.assert_array_equal(fit.accepted, fit.eligible)

    def test_second_substep_observes_reexecuted_counts_once(self):
        model = build_programmable_classifier(6, (8, 4, 4), 3, 9, initialization="identity",
                                              connectivity="coupling")
        rng = np.random.default_rng(32)
        inputs = rng.integers(0, 2, (23, 6), dtype=np.uint8)
        labels = rng.integers(0, 3, len(inputs))
        batch = inputs, labels
        learner = StabilityTrainer(model, mode="substeps", backward="additive", threshold=.25)
        original = learner.forward(inputs)
        update = learner.step(batch)
        mix, other = update.transitions
        self.assertTrue(any(fit.accepted.any() for fit in mix.entries.values()))
        self.assertTrue(all(name.endswith(".mixer") for name in mix.entries))
        self.assertTrue(all(name.endswith(".receiving") or name == "head" for name in other.entries))
        self.assertIs(mix.after, other.before)
        self.assertEqual(set(mix.entries) | set(other.entries), learner.adaptation.states.keys())
        self.assertFalse(set(mix.entries) & set(other.entries))
        # Obtain the second wishes independently from the midpoint executable.
        oracle = ArrayTrainer(model, policy="statistical", objective="count", backward="additive", threshold=.25,
                              eta=1)
        refreshed = oracle.forward(inputs, banks=mix.after[0], head_bits=mix.after[1])
        self.assertTrue(any(np.any(a.counts != b.counts) for a, b in zip(original.banks, refreshed.banks, strict=True)))
        wishes = oracle.backward_credit(refreshed, oracle.head.backward(
            refreshed.head, oracle.head.direct(refreshed.head, labels, "count")
        ))
        for index, (trace, q, bank) in enumerate(zip(refreshed.banks, wishes, mix.after[0], strict=True)):
            name = f"bank{index}.receiving"
            direction = getattr(trace, "receiving_direction", None)
            q = q if direction is None else q * direction
            expected = receiving_moments(trace, q, bank.activation.shape[1])
            actual = update.evidence[index][1]
            for field in ("signed", "squared", "exponent"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            # An initially empty history receives precisely the second trace.
            retained = expected.squared.copy()
            retained[other.entries[name].accepted] = 0
            np.testing.assert_array_equal(learner.adaptation.states[name].squared, retained)

    def test_failing_second_substep_leaves_executable_and_moments_unchanged(self):
        model = build_programmable_classifier(6, (8, 4, 4), 3, 9, initialization="identity",
                                              connectivity="coupling")
        learner = StabilityTrainer(model, mode="substeps", backward="additive", threshold=.25)
        rng = np.random.default_rng(32)
        batch = rng.integers(0, 2, (23, 6), dtype=np.uint8), rng.integers(0, 3, 23)
        learner.step(batch)
        before = learner.snapshot(), learner.adaptation.to_payload()
        first_trace = learner._learning_trace(batch)
        with patch.object(learner, "_learning_trace", side_effect=(first_trace, RuntimeError("second trace"))):
            with self.assertRaisesRegex(RuntimeError, "second trace"):
                learner.step(batch)
        self.assertEqual((learner.snapshot(), learner.adaptation.to_payload()), before)

    def test_checkpoint_preserves_next_masks_and_clock_for_all_controls(self):
        model = build_programmable_classifier(5, (6, 6), 3, 42, initialization="identity")
        rng = np.random.default_rng(1337)
        batches = [(rng.integers(0, 2, (13, 5), dtype=np.uint8), rng.integers(0, 3, 13)) for _ in range(2)]
        for mode in ("acceptance", "frozen", "alternating", "synchronous_half", "substeps"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                kwargs = {"mode": mode, "backward": "fanout", "threshold": 2}
                trainer = StabilityTrainer(model, completed_updates=5, **kwargs)
                trainer.step(batches[0])
                checkpoint = Path(directory, "control.npz")
                save_checkpoint(checkpoint, trainer, {"policy": "statistical", "threshold": 2}, {}, {}, ())
                saved = load_checkpoint(checkpoint)
                resumed = StabilityTrainer(saved.model, state=saved.state, optimizer_state=saved.adaptation, **kwargs)
                live, restarted = (current.step(batches[1]) for current in (trainer, resumed))
                self.assertEqual(live.collective, restarted.collective)
                for name in live.entries:
                    np.testing.assert_array_equal(live.entries[name].accepted, restarted.entries[name].accepted)
                self.assertEqual(trainer.snapshot(), resumed.snapshot())
                self.assertEqual(trainer.adaptation.to_payload(), resumed.adaptation.to_payload())
                self.assertEqual(resumed.adaptation.updates, 7)
                if mode == "frozen":
                    self.assertEqual(resumed.snapshot()[0], model)


if __name__ == "__main__":
    unittest.main()
