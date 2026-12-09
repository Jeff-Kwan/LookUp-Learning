import unittest
from dataclasses import replace

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is required for exact landscape tests")
class LandscapeTests(unittest.TestCase):
    def test_inactive_single_edits_enable_a_complementary_pair(self):
        from experiments.step126_landscape import enumerate_subcube
        from experiments.step126_tasks import tasks

        task = tasks()["majority"]
        model = task.teacher
        cells = list(model.program.cells)
        cells[0] = replace(cells[0], mixer=0, activation=1 << 2)
        model = replace(model, program=replace(model.program, cells=tuple(cells)))
        region = (task.inputs[:, :2] == 0).all(axis=1)
        labels = region.astype(np.intp)
        edits = [("bank0.mixer", (0, 0, 0)), ("bank0.mixer", (0, 1, 0))]
        result = enumerate_subcube(model, task.inputs, labels, edits, learning_mask=0, repair_region=region)
        unchanged, left, right, joint = result["rows"]
        self.assertEqual(unchanged["accuracy"], .75)
        self.assertEqual(left["gain"], 0)
        self.assertEqual(right["gain"], 0)
        self.assertGreater(joint["gain"], 0)
        self.assertEqual(joint["accuracy"], 1)
        self.assertEqual(joint["repair"]["preservation_displacement"], 0)
        self.assertFalse(result["graph"]["subcube_global_accessible_strict"])
        self.assertTrue(result["graph"]["subcube_global_accessible_nondecreasing_gain"])
        self.assertEqual(result["graph"]["minimum_barrier_to_subcube_global"], 0)
        self.assertAlmostEqual(joint["second_order_gain"], joint["gain"], places=14)
        self.assertAlmostEqual(result["expansion"]["multilinear_expectation"]["absolute_difference"], 0, places=14)
        self.assertEqual(result["expansion"]["certified_improving_uniform"], 0)

    def test_every_vertex_matches_independent_packed_execution_with_soft_targets(self):
        from experiments.step126_geometry import flip_model, packed_scores
        from experiments.step126_landscape import enumerate_subcube, evaluate_masks
        from experiments.step126_tasks import initial_model, tasks

        task = tasks()["triangle"]
        model = initial_model(task, 8, 42)
        edits = [("bank0.mixer", 0), ("bank0.mixer", 2), ("bank0.receiving", 22),
                 ("bank0.receiving", 1), ("head", 0), ("head", 7)]
        values = evaluate_masks(model, task.inputs, task.targets, edits, range(1 << len(edits)))
        proof = enumerate_subcube(model, task.inputs, task.targets, edits)["expansion"]
        self.assertEqual(len(proof["pair_faces_exhaustive"]), 15)
        for mask in range(1 << len(edits)):
            keys = [edit for k, edit in enumerate(edits) if mask & (1 << k)]
            hidden, scores = packed_scores(flip_model(model, keys), task.inputs)
            independently_normalized = (scores + 1) / (scores.sum(axis=1, keepdims=True) + model.classes)
            independent_loss = -(task.targets * np.log(independently_normalized)).sum(axis=1)
            np.testing.assert_array_equal(values.hidden[mask], hidden)
            np.testing.assert_array_equal(values.scores[mask], scores)
            np.testing.assert_allclose(values.loss[mask], independent_loss, atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
