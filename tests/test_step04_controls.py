import unittest

from experiments.step04_tasks import study_tasks, teacher_witness
from experiments.step04_controls import body_connectivity, ensemble_row
from lrp import forward
from lrp.dag_credit import consensus_credit
from lrp.learning import replace_tables
from lrp.overparameterization import expand_program


class Step04ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = study_tasks()

    def test_cross_labels_can_leave_parity_copies_disconnected(self):
        teacher = self.tasks["parity9_free"].topology
        architecture = expand_program(teacher, 9, "interconnected", "tree", routing_seed=4041)
        measures = body_connectivity(architecture)
        self.assertGreater(measures["cross_replica_label_edges"], 0)
        self.assertEqual(measures["component_size_histogram"], {4: 9})
        self.assertEqual(measures["structurally_active_trainable"], 36)

    def test_population_credit_decomposes_across_independent_replicas(self):
        task = self.tasks["shared_partial"]
        k = 3
        wide = expand_program(task.topology, k, "independent", "population", routing_seed=4041)
        narrow = expand_program(task.topology, 1, "independent", "tree", routing_seed=4041)
        program = wide.initialize(1244)
        trace = forward(program, task.inputs, task.size)
        targets, observed = wide.supervision(trace, task.targets, task.size, task.observed)
        wide_credit = consensus_credit(program, trace, targets, task.size, observed)
        for replica in range(k):
            tables = {
                narrow_signal: program.cells[wide_signals[replica] - program.n_inputs].table
                for (narrow_signal,), wide_signals in zip(narrow.role_signals, wide.role_signals, strict=True)
            }
            member = replace_tables(narrow.template, tables)
            member_trace = forward(member, task.inputs, task.size)
            member_credit = consensus_credit(member, member_trace, task.targets, task.size, task.observed)
            for (narrow_signal,), wide_signals in zip(narrow.role_signals, wide.role_signals, strict=True):
                self.assertEqual(member_credit[narrow_signal], wide_credit[wide_signals[replica]])

    def test_ensemble_of_embedding_members_scores_zero(self):
        task = self.tasks["shared_partial"]
        architecture = expand_program(task.topology, 3, "independent", "tree", routing_seed=4041)
        tables = tuple(cell.table for cell in teacher_witness(task).cells)
        result = ensemble_row(task, architecture, [5, 6, 7], [tables, tables, tables])
        self.assertEqual(result["training_errors"], 0)
        self.assertEqual(result["heldout_errors"], 0)
