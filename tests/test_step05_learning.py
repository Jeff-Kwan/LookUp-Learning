from dataclasses import replace
import unittest
from unittest.mock import patch

from experiments.step03_tasks import Task
from experiments.step05_learning import RECORD_FIELDS, train
from experiments.step05_tasks import study_tasks
from lrp import Cell, Program
from lrp.learning import replace_tables
from lrp.optimization import OptimizerState
from lrp.overparameterization import expand_program


def one_lut_task(label=1, inputs=0, size=1):
    topology = Program(1, (Cell(0, (0, 0, 0)),), (1,))
    return Task("test", "X", topology, (inputs,), (label,), size, (1 << size) - 1, 0, "free", {})


class NativeLearningRunnerTests(unittest.TestCase):
    def test_quiet_pressure_changes_persist_until_the_scheduled_flip(self):
        task = one_lut_task()
        architecture = expand_program(task.topology, 1, aggregation="flat")
        result = train(task, architecture, threshold=5, max_updates=8, cpu_budgets=(0.001,),
                       cpu_guard=1, initial_program=architecture.template, snapshots=True)
        self.assertEqual(result["stop_reason"], "exact_objective")
        self.assertEqual(result["updates_to_decoded_zero"], 5)
        self.assertEqual(result["metrics"]["quiet_pressure_updates"], 4)
        self.assertEqual(result["metrics"]["repeated_executable_different_state"], 4)
        self.assertEqual(result["checkpoint_update_budget"]["best_decoded"]["logical"], 0)
        self.assertEqual(result["snapshots"]["final"]["pressures"], ((0,) * 8,))

    def test_rejection_restores_pressures_but_unconditional_visits_worse_state(self):
        task = one_lut_task(label=1, inputs=2, size=2)
        architecture = expand_program(task.topology, 1, aggregation="flat")
        # Row 0 uses entry 0 and row 1 uses entry 7. The first
        # candidate spoils row 1 and commits pressure only when accepted.
        initial = architecture.template
        bad = OptimizerState(replace_tables(initial, {1: 128}), ((0, 2, 0, 0, 0, 0, 0, 0),))
        exact = OptimizerState(replace_tables(initial, {1: 1}), ((0,) * 8,))

        def propose(task, arch, state, score, margin, threshold, work, cut):
            return (exact if state.pressures == bad.pressures else bad), ((0,) * 8,)

        with patch("experiments.step05_learning.propose_global", side_effect=propose):
            guarded = train(task, architecture, threshold=3, initial_program=initial, snapshots=True)
            unguarded = train(task, architecture, threshold=3, policy="unconditional",
                              initial_program=initial, snapshots=True)
        self.assertEqual(guarded["stop_reason"], "nonzero_fixed_point")
        self.assertEqual(guarded["snapshots"]["final"]["pressures"], ((0,) * 8,))
        self.assertEqual(unguarded["metrics"]["temporary_worsening"], 1)
        self.assertEqual(unguarded["metrics"]["new_decoded_best_after_worsening"], 1)
        self.assertEqual(unguarded["updates_to_decoded_zero"], 2)

    def test_unconditional_checks_complete_state_cycle_and_keeps_earliest_best(self):
        task = one_lut_task(label=1, inputs=2, size=2)
        architecture = expand_program(task.topology, 1, aggregation="flat")
        # Transition through the same executable with pressure, then to a
        # worse executable, then return to the complete starting state.
        first = OptimizerState(architecture.template, ((0, 1, 0, 0, 0, 0, 0, 0),))
        second = OptimizerState(replace_tables(architecture.template, {1: 128}), ((0,) * 8,))
        initial = OptimizerState(architecture.template, ((0,) * 8,))
        order = {initial.fingerprint(): first, first.fingerprint(): second, second.fingerprint(): initial}
        with patch("experiments.step05_learning.propose_global",
                   side_effect=lambda t, a, state, s, m, h, w, c: (order[state.fingerprint()], ((0,) * 8,))):
            result = train(task, architecture, policy="unconditional", initial_program=initial.program,
                           max_updates=8, cpu_budgets=(.001,), cpu_guard=1, snapshots=True)
        self.assertEqual(result["cycle_length"], 3)
        self.assertEqual(result["stop_reason"], "nonzero_cycle")
        self.assertEqual(result["metrics"]["repeated_executable_different_state"], 2)
        self.assertEqual(result["checkpoint_update_budget"]["best_decoded"]["tables"], (0,))
        self.assertEqual(result["checkpoints_updates"][8]["current"]["logical"], 1)

    def test_holdout_label_changes_leave_all_optimizer_trajectories_unchanged(self):
        task = study_tasks()["shared_partial"]
        changed = replace(task, targets=tuple(label ^ task.held_out for label in task.targets))
        arch = expand_program(task.topology, 3, "interconnected", "flat", routing_seed=42)
        for objective in ("hard", "minimal", "population"):
            for policy in ("monotonic", "unconditional"):
                def deterministic(rows):
                    clock = RECORD_FIELDS.index("cpu_seconds")
                    return tuple(record[:clock] + record[clock + 1:] for record in rows)
                kwargs = dict(objective=objective, policy=policy, threshold=12, seed=520,
                              max_updates=6, cpu_budgets=(1e-8,), cpu_guard=1, snapshots=True)
                first = train(task, arch, **kwargs)
                second = train(changed, arch, **kwargs)
                self.assertEqual(deterministic(first["records"]), deterministic(second["records"]))
                self.assertEqual(first["snapshots"], second["snapshots"])
                self.assertEqual(first["stop_reason"], second["stop_reason"])
                self.assertIsNone(first["checkpoints_cpu"]["1e-08"])

    def test_decoded_exact_does_not_terminate_nonzero_margin(self):
        task = one_lut_task()
        architecture = expand_program(task.topology, 3, aggregation="flat")
        initial = replace_tables(architecture.template, {1: 1, 2: 1})
        result = train(task, architecture, objective="population", threshold=3,
                       initial_program=initial, cpu_budgets=(.001,), cpu_guard=1)
        self.assertEqual(result["updates_to_decoded_zero"], 0)
        self.assertEqual(result["initial"]["objective"], 1)
        self.assertEqual(result["updates_to_objective_zero"], 3)

    def test_concurrent_decoded_gain_is_distinct_from_later_recovery(self):
        topology = Program(2, (Cell(0, (0, 1, 1)),), (2,))
        task = Task("tradeoff", "X", topology, (10, 12), (7,), 4, 7, 8, "free", {})
        architecture = expand_program(topology, 3, aggregation="flat")
        # Correct vote counts change from [1, 3, 3] to [2, 2, 2].
        # Decoded loss improves, though population loss rises on the same step.
        initial = replace_tables(architecture.template, {2: 67, 3: 66, 4: 66})
        candidate = replace_tables(initial, {2: 67, 3: 67, 4: 0})
        with patch("experiments.step05_learning.propose_global",
                   return_value=(OptimizerState(candidate, ((0,) * 8,) * 3), ((0,) * 8,) * 3)):
            result = train(task, architecture, objective="population", policy="unconditional",
                           initial_program=initial, max_updates=3, cpu_budgets=(.001,), cpu_guard=1)
        self.assertEqual(result["metrics"]["temporary_worsening"], 1)
        self.assertEqual(result["metrics"].get("new_decoded_best_after_worsening", 0), 0)
        self.assertEqual(result["terminal"]["best_objective"]["logical"], 1)
        self.assertEqual(result["terminal"]["best_decoded"]["logical"], 0)

    def test_initial_override_protects_fixed_aggregation(self):
        task = one_lut_task()
        architecture = expand_program(task.topology, 3, aggregation="tree")
        invalid = replace_tables(architecture.template, {architecture.template.outputs[0]: 0})
        with self.assertRaisesRegex(ValueError, "fixed infrastructure"):
            train(task, architecture, initial_program=invalid)


if __name__ == "__main__":
    unittest.main()
