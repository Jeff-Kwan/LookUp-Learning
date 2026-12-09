"""Exact reachability, neutral refactoring, and fresh-history continuation."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from lcl.architecture import build_programmable_classifier
    from experiments.step122_checkpoint import load_checkpoint
    from experiments.step126_geometry import Interventions, flip_model, packed_scores
    from experiments.step126_learning import trainer_for
    from experiments.step126_tasks import Task, tasks
    from experiments.step127_refactor import (
        _budgets, _continue, _elementary, _neutral_candidates, capacity, reachable_addresses,
    )


@unittest.skipUnless(np is not None, "NumPy is required for exact refactoring")
class RefactoringTests(unittest.TestCase):
    def fixture(self):
        inputs = np.array(((0, 0), (0, 1), (1, 0), (1, 1)), dtype=np.uint8)
        targets = inputs[:, 0].astype(np.intp)
        generic = build_programmable_classifier(2, (8,), 2, 127)
        hidden, output = generic.program.cells[:8], generic.program.cells[8:]
        hidden = [replace(cell, mixer=0, activation=0) for cell in hidden]
        output = [replace(cell, table={0: 1, 8: 2}.get(i, 0)) for i, cell in enumerate(output)]
        model = replace(generic, program=replace(generic.program, cells=tuple(hidden + output)))
        return model, Task("neutral-fixture", inputs, targets, "one-bit conditional repair")

    def test_every_per_pattern_address_matches_enumeration(self):
        model = build_programmable_classifier(3, (8,), 2, 21)
        inputs = (np.arange(8)[:, None] >> np.arange(3)) & 1
        target = (inputs.sum(axis=1) >= 2).astype(np.intp)
        assay = Interventions(trainer_for(model), inputs, target)
        initial = assay.trace.banks[0].counts
        reached = np.eye(4, dtype=bool)[initial]
        for radius in (1, 2):
            for unit in range(8):
                for edits in combinations(range(6), radius):
                    candidate = flip_model(model, [("bank0.mixer", 6 * unit + p) for p in edits])
                    new_counts = trainer_for(candidate).forward(inputs).banks[0].counts[:, unit]
                    reached[np.arange(len(inputs)), unit, new_counts] = True
            np.testing.assert_array_equal(reached, reachable_addresses(initial, 3, radius))
        measured = capacity(assay, target)["receiver_records"]
        for row in measured:
            self.assertAlmostEqual(row["count_variance"], row["variance_from_correlated_input"])

    def test_neutral_receiving_address_exposes_a_strict_repair(self):
        model, task = self.fixture()
        original = Interventions(trainer_for(model), task.inputs, task.targets)
        latent = ("bank0.receiving", 1)
        forward = ("bank0.mixer", 1)
        self.assertEqual(original.loss_jacobian[:, original.index[forward]].sum(), 0.0)
        alternate = flip_model(model, [latent])
        hidden, counts = packed_scores(alternate, task.inputs)
        np.testing.assert_array_equal(original.hidden, hidden)
        np.testing.assert_array_equal(original.scores, counts)
        changed = Interventions(trainer_for(alternate), task.inputs, task.targets)
        self.assertGreater(-changed.loss_jacobian[:, changed.index[forward]].sum(), .5)
        baseline, records = _neutral_candidates(original)
        self.assertEqual(baseline, [0., 0., 0.])
        predicted = next(record for record in records if record["key"] == latent)
        np.testing.assert_allclose(predicted["gain_at_tv_budgets"], _budgets(*_elementary(changed)))
        self.assertEqual(predicted["nearest_mixer_radius"], 1)
        self.assertNotEqual(model, alternate)

    def test_resume_keeps_normal_learner_and_history(self):
        task = tasks()["teacher"]
        source = task.teacher
        with TemporaryDirectory() as folder:
            first = Path(folder) / "first"
            second = Path(folder) / "second"
            first.mkdir()
            second.mkdir()
            _continue("resume", source, task, 2, first, seed=42)
            resumed = _continue("resume", source, task, 4, first, seed=42, resume=True)
            continuous = _continue("continuous", source, task, 4, second, seed=42)
            self.assertEqual(load_checkpoint(resumed["checkpoint"]).model, load_checkpoint(continuous["checkpoint"]).model)
            for warm, cold in zip(resumed["history"], continuous["history"], strict=True):
                for key in ("executable_sha256", "optimizer_sha256", "committed_mask_sha256", "full_domain"):
                    self.assertEqual(warm[key], cold[key])
