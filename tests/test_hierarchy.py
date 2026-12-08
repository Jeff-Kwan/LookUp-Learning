import unittest

from lrp.architecture import Model
from lrp.hierarchy import hierarchy_probe
from lrp.program import Cell, Program, Xor


class HierarchyProbeTests(unittest.TestCase):
    def test_sensitive_reuse_excludes_dead_consumers_but_can_cancel_downstream(self):
        program = Program(
            1,
            (Cell(2, (0,)), Cell(2, (1,)), Cell(2, (1,)), Cell(2, (1,)), Xor((2, 3)), Cell(0, (0,))),
            (5, 6),
        )
        model = Model(program, 2, 1, (1, 3))
        result = hierarchy_probe(model, (0b1010,), (0, 0, 0, 0))
        first, second = result["stages"].values()
        self.assertEqual(first["active_consumer_histogram"], {2: 1})
        self.assertEqual(first["path_sensitive_consumer_histogram"], {2: 1})
        self.assertEqual(first["varying_path_sensitive_reused_hidden"], 1)
        self.assertEqual(first["hidden_with_multiple_sensitive_consumers_on_same_row"], 1)
        self.assertEqual(second["structurally_active_hidden"], 2)
        self.assertEqual(second["path_sensitive_hidden"], 2)

        common, active_one, active_two, dead = result["interventions"]
        self.assertEqual(common["examples_with_sensitive_path"], 4)
        self.assertEqual(common["examples_with_multiple_path_sensitive_consumers"], 4)
        self.assertEqual(common["examples_with_changed_output_votes"], 0)
        self.assertEqual(common["examples_with_changed_margin_loss"], 0)
        self.assertEqual(active_one["examples_with_changed_output_votes"], 4)
        self.assertEqual(active_two["examples_with_changed_margin_loss"], 4)
        self.assertEqual(dead["active_consumers"], 0)
        self.assertEqual(dead["path_sensitive_consumers"], 0)
        self.assertEqual(dead["examples_with_changed_output_votes"], 0)
