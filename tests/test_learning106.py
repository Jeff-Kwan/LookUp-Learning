"""Frozen-update and continuation tests for the complete array learner."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("array learning requires NumPy") from error

from experiments.step106_equivalence import verify_update
from experiments.step106_metrics import Turnover, evaluate, observe, snapshot
from experiments.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from lrp.dense_architecture import build_dense_classifier
from lrp.kernels106 import activation_evidence, mixer_evidence, trace_bank
from lrp.learning106 import ArrayTrainer, prepare_batch
from lrp.optimization import OptimizerState
from lrp.optimizer106 import fit_dense
from lrp.training import train_batch


def _non_timing(metrics):
    return {key: _non_timing(value) if isinstance(value, dict) else value
            for key, value in metrics.items() if not key.endswith("_seconds")}


class ArrayLearningIntegrationTests(unittest.TestCase):
    def setUp(self):
        rng = Random(106)
        self.batches = tuple(
            (tuple(rng.getrandbits(size) for _ in range(7)), bytes(rng.randrange(3) for _ in range(size)))
            for size in (41, 26, 7, 23, 54, 19)
        )

    def _pressured_start(self, model, threshold, fixed):
        rng = Random(72)
        rng_threshold = threshold * 16
        program = model.program
        rows = (
            tuple(rng.randrange(rng_threshold - 10, rng_threshold) for _ in range(program.cells[offset].adjustable_bits))
            for offset in (i - program.n_inputs for i in program.trainable_signals)
        )
        pressures = tuple(values if fixed else tuple(value / 16 for value in values) for values in rows)
        return OptimizerState(program, pressures)

    def test_q16_matches_packed_over_several_frozen_traces(self):
        configurations = (
            ((5,), "full", "independent", False),
            ((5,), "bounded", "top-one", True),
            ((5, 4), "full", "top-one", True),
            ((5, 4), "bounded", "greedy", True),
        )
        for widths, backward, allocation, conditional in configurations:
            name = f"{allocation}-conditional" if conditional else allocation
            with self.subTest(widths=widths, backward=backward, instruction=name):
                model = build_dense_classifier(7, widths, 3, 32, 106)
                packed_state = self._pressured_start(model, threshold=3, fixed=True)
                trainer = ArrayTrainer(model, state=packed_state, fixed=True, backward=backward,
                                       allocation=allocation, conditional=conditional, threshold=3)
                mixer_edits = activation_edits = 0
                for batch in self.batches[:3]:
                    array = trainer.step(prepare_batch(batch))
                    packed = train_batch(
                        model, packed_state, *batch, threshold=3, margin=32, objective="cross_entropy",
                        credit_merge=f"{backward}-normalized", instruction_update=name,
                        propagate_inputs=False,
                    )
                    checks = verify_update(trainer, array, packed)
                    self.assertTrue(all(checks.values()), checks)
                    mixer_edits += sum(proposal.metrics["mixer"]["committed"] for proposal in array.dense_results)
                    activation_edits += sum(proposal.metrics["activation"]["committed"] for proposal in array.dense_results)
                    packed_state = packed.state
                self.assertGreater(mixer_edits, 0)
                self.assertGreater(activation_edits, 0)

    def test_serialized_q16_and_float64_pressure_resume_exactly(self):
        model = build_dense_classifier(7, (5, 4), 3, 32, 106)
        data = {"split_seed": 42, "order_seeds": [4201, 4202], "train_order_sha256": ["first", "second"]}
        for fixed, policy in ((True, "original"), (False, "residual")):
            with self.subTest(fixed=fixed, policy=policy), TemporaryDirectory() as directory:
                config = {
                    "threshold": 3, "credit_merge": "bounded-normalized",
                    "representation": "q16" if fixed else "float64", "pressure_policy": policy,
                }
                options = dict(fixed=fixed, backward="bounded", allocation="top-one", conditional=True,
                               pressure_policy=policy, threshold=3)
                first = self._pressured_start(model, threshold=3, fixed=fixed)
                uninterrupted = ArrayTrainer(model, state=first, **options)
                turnover = Turnover(uninterrupted)
                for batch in self.batches[:3]:
                    turnover.record(uninterrupted.step(prepare_batch(batch), audit=True))
                executable, memorized = uninterrupted.snapshot()
                self.assertGreater(sum(sum(row) for row in memorized.pressures), 0)
                self.assertTrue(any(mask.strip("0") for mask in turnover.history()["ever_deferred"][0] if mask))
                history = [{"updates": 3, "flip_history": turnover.history()}]
                target = Path(directory) / "checkpoint.json.gz"
                save_training_checkpoint(target, executable, memorized, configuration=config, dataset=data, history=history)
                stored = load_training_checkpoint(target, configuration=config, dataset=data)

                self.assertEqual(stored.completed_epochs, 1)
                self.assertEqual(stored.history, tuple(history))
                self.assertEqual(stored.model, executable)
                self.assertEqual(stored.state, memorized)
                self.assertTrue(all(type(value) is (int if fixed else float)
                                    for row in stored.state.pressures for value in row))

                continued = ArrayTrainer(stored.model, state=stored.state, **options)
                expected_turnover = Turnover(uninterrupted, turnover.history())
                resumed_turnover = Turnover(continued, stored.history[0]["flip_history"])
                for batch in self.batches[3:]:
                    ready = prepare_batch(batch)
                    expected = uninterrupted.step(ready, audit=True)
                    actual = continued.step(ready, audit=True)
                    self.assertEqual(expected.forward.packed(), actual.forward.packed())
                    for e, a in zip(expected.fitting, actual.fitting, strict=True):
                        np.testing.assert_array_equal(e, a)
                    self.assertEqual(uninterrupted.snapshot(), continued.snapshot())
                    self.assertEqual(_non_timing(expected_turnover.record(expected)),
                                     _non_timing(resumed_turnover.record(actual)))
                self.assertEqual(expected_turnover.history(), resumed_turnover.history())

    def test_second_bank_proposal_uses_old_upstream_bits(self):
        model = build_dense_classifier(7, (5, 4), 3, 32, 106)
        start = self._pressured_start(model, threshold=3, fixed=True)
        trainer = ArrayTrainer(model, state=start, fixed=True, allocation="top-one", conditional=True, threshold=3)
        batch = prepare_batch(self.batches[0])
        prior_banks = trainer.banks
        old_trace = trainer.forward(batch[0])
        update = trainer.step(batch, audit=True)
        live_trace = trainer.forward(batch[0])
        self.assertFalse(np.array_equal(old_trace.banks[1].inputs, live_trace.banks[1].inputs))

        bank = prior_banks[1]
        rho = update.fitting[1]

        def isolated(frozen):
            mac = mixer_evidence(frozen.inputs, frozen.u0, frozen.u1, frozen.d0, frozen.d1, rho)
            act = activation_evidence(frozen.counts, rho, bank.activation.shape[1])
            return fit_dense(
                frozen.inputs, frozen.counts, bank.mixer, bank.activation, rho, mac, act,
                bank.mixer_pressure, bank.activation_pressure, threshold=trainer.threshold,
                allocation="top-one", conditional=True, audit=True,
            )

        frozen = old_trace.banks[1]
        expected = isolated(frozen)
        eager = isolated(trace_bank(live_trace.banks[1].inputs, bank.mixer, bank.activation))
        self.assertFalse(np.array_equal(expected.mixer_evidence, eager.mixer_evidence))
        actual = update.dense_results[1]
        for field in ("mixer", "activation", "mixer_pressure", "activation_pressure",
                      "mixer_evidence", "activation_evidence"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)
        np.testing.assert_array_equal(update.forward.banks[1].inputs, old_trace.banks[0].outputs)
        self.assertNotEqual(trainer.snapshot()[1], start)

    def test_sampling_and_observers_leave_learning_state_untouched(self):
        model = build_dense_classifier(7, (5, 4), 3, 32, 106)
        start = self._pressured_start(model, threshold=3, fixed=False)
        options = dict(state=start, fixed=False, allocation="greedy", conditional=True, threshold=3)
        sampled, unobserved = ArrayTrainer(model, **options), ArrayTrainer(model, **options)
        ready = prepare_batch(self.batches[0])
        old = (sampled.banks, sampled.head_bits)
        frozen_trace = sampled.forward(ready[0]).packed()
        proposal = sampled.step(ready, audit=True)
        unobserved.step(ready)
        after = sampled.snapshot()
        self.assertEqual(after, unobserved.snapshot())
        observation = observe(sampled, old, proposal, ready)
        self.assertEqual(observation, observe(sampled, old, proposal, ready))
        self.assertEqual(len(observation["mixer_audit"]), len(sampled.banks))
        metrics = evaluate(sampled, (ready,))
        self.assertAlmostEqual(observation["after_loss"], metrics["mean_cross_entropy"] * len(ready[1]))
        self.assertEqual(snapshot(sampled, ready, old[0])["examples"], len(ready[1]))
        self.assertEqual(after, sampled.snapshot())
        self.assertEqual(frozen_trace, sampled.forward(ready[0], banks=old[0], head_bits=old[1]).packed())
