"""Verify exact module and behavioral identities against packed computation."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from experiments.step126_geometry import Interventions, flip_model, packed_scores, probability
    from experiments.step126_learning import trainer_for
    from experiments.step126_tasks import initial_model, tasks
    from experiments.step127_behavior import (
        behavioral_wish,
        hard_numerators,
        module_displacements,
        module_votes,
        proposal_diagnostics,
        soft_direction,
    )


@unittest.skipUnless(np is not None, "NumPy is required for exact module assays")
class ModuleBehaviorTests(unittest.TestCase):
    def test_actual_mixer_receiving_and_output_edits_compose_exactly(self):
        task = tasks()["teacher"]
        model = initial_model(task, 8, 42)
        geometry = Interventions(trainer_for(model), task.inputs, task.targets)
        hidden, scores = packed_scores(model, task.inputs)
        np.testing.assert_array_equal(module_votes(hidden, geometry.executable[1]).sum(axis=1), scores)
        keys = (("bank0.mixer", 0), ("bank0.mixer", 4), ("bank0.receiving", 3), ("head", 0),
                ("bank0.mixer", 24), ("head", 21), ("bank0.receiving", 28))
        modules, deltas = module_displacements(geometry, keys)
        revised = flip_model(model, keys)
        _, actual = packed_scores(revised, task.inputs)
        np.testing.assert_array_equal(scores + deltas.sum(axis=1), actual)
        for unit, independent in zip(modules, deltas.transpose(1, 0, 2), strict=True):
            local = [key for key in keys if geometry.units[geometry.index[key]] == unit]
            _, counterfactual = packed_scores(flip_model(model, local), task.inputs)
            np.testing.assert_array_equal(scores + independent, counterfactual)
        report = proposal_diagnostics(geometry, keys, verify=True)
        self.assertAlmostEqual(report["joint_gain"] - report["elementary_gain_sum"],
                               report["cross_module_gain_residual"] + report["internal_gain_residual"], places=13)

    def test_integer_hard_compatibility_and_examplewise_composition(self):
        # Enumerate arbitrary before/after Boolean votes for three distinct modules.
        votes = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).reshape(4096, 2, 3, 2)
        before, after = votes[:, 0], votes[:, 1]
        delta = after - before
        scores = before.sum(axis=1)
        labels = np.arange(len(scores)) % 2
        individual = hard_numerators(scores, labels, delta)
        joint = hard_numerators(scores, labels, delta.sum(axis=1))
        np.testing.assert_array_equal(individual.sum(axis=1), joint)
        p = probability(scores)[np.arange(len(scores)), labels]
        q = probability(after.sum(axis=1))[np.arange(len(scores)), labels]
        np.testing.assert_array_equal(np.sign(joint), np.sign(q - p))
        nonharmful = np.all(individual >= 0, axis=1)
        self.assertGreater(int(nonharmful.sum()), 100)
        self.assertTrue(np.all(joint[nonharmful] >= 0))

    def test_soft_no_crossing_inequalities_and_beneficial_overshoot(self):
        values = np.arange(9)
        scores = np.array([(a, b) for a in values for b in values])
        old = np.tile(scores, (len(scores), 1))
        new = np.repeat(scores, len(scores), axis=0)
        p, revised = probability(old)[:, 1], probability(new)[:, 1]
        for target in (.2, .37, .8):
            targets = np.full(len(old), target)
            toward, not_crossing = soft_direction(old, targets, new - old)
            before = -target * np.log(p) - (1 - target) * np.log1p(-p)
            after = -target * np.log(revised) - (1 - target) * np.log1p(-revised)
            simple = (revised >= np.minimum(p, targets) - 1e-12) & (
                revised <= np.maximum(p, targets) + 1e-12)
            np.testing.assert_array_equal(simple, toward & not_crossing)
            self.assertTrue(np.all(after[simple] <= before[simple] + 1e-12))
            skips_target = ((revised - targets) * (p - targets)) < 0
            self.assertTrue(np.any(skips_target & (after < before - 1e-12)))

    def test_behavioral_wish_is_invariant_under_own_reimplementation(self):
        for task_name in ("teacher", "triangle"):
            task = tasks()[task_name]
            model = initial_model(task, 8, 42)
            geometry = Interventions(trainer_for(model), task.inputs, task.targets)
            unit = int(np.flatnonzero(np.any(geometry.coefficients != 0, axis=0))[0])
            entries = geometry.fan_in + 1
            keys = tuple(("bank0.receiving", unit * entries + address) for address in range(entries))
            replacement = flip_model(model, keys)
            revised = Interventions(trainer_for(replacement), task.inputs, task.targets)
            q = behavioral_wish(geometry)
            after_q = behavioral_wish(revised)
            np.testing.assert_allclose(q[:, unit], after_q[:, unit], atol=1e-12, rtol=0)
            behavior_displacement = revised.hidden[:, unit].astype(np.int64) - geometry.hidden[:, unit]
            self.assertTrue(np.any(behavior_displacement))
            np.testing.assert_allclose(q[:, unit] * behavior_displacement,
                                       geometry.loss - revised.loss, atol=1e-12, rtol=0)
            self.assertTrue(np.any(np.abs(q - after_q) > 1e-12))

    def test_exact_singleton_equivalence_can_fail_after_a_context_edit(self):
        task = tasks()["teacher"]
        model = initial_model(task, 8, 42)
        first, second, context = (("bank0.mixer", index) for index in (49, 50, 48))
        plain = [packed_scores(flip_model(model, (key,)), task.inputs)[1] for key in (first, second)]
        np.testing.assert_array_equal(*plain)
        conditional = [packed_scores(flip_model(model, (context, key)), task.inputs)[1] for key in (first, second)]
        self.assertEqual(int(np.any(conditional[0] != conditional[1], axis=1).sum()), 8)


if __name__ == "__main__":
    unittest.main()
