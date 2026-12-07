from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from lrp.architecture import architecture_summary, build_network, load_model, save_model
from lrp.mixing import build_direct_dense, build_hidden_dense
from lrp.objectives import classification_scores, predict_classes
from lrp.program import Cell, Threshold, forward


class MixingTests(unittest.TestCase):
    def test_direct_partitions_cover_each_pixel_once_with_real_tail_arity(self):
        for arity in range(1, 7):
            with self.subTest(arity=arity):
                model = build_direct_dense(13, 3, arity, 84)
                full_groups, remainder = divmod(13, arity)
                expected_arities = [arity] * full_groups + ([remainder] if remainder else [])
                for population in model.populations:
                    cells = [model.program.cells[signal - 13] for signal in population]
                    self.assertEqual([len(cell.sources) for cell in cells], expected_arities)
                    self.assertEqual(sorted(source for cell in cells for source in cell.sources), list(range(13)))
                summary = architecture_summary(model)
                self.assertEqual(summary["parameter_bits"], 3 * sum(1 << k for k in expected_arities))
                self.assertEqual(summary["class_receptive_fields"], [13] * 3)
                self.assertEqual(summary["dense_blocks"][0]["input_coverage_per_unit"]["min"], 13)
                self.assertEqual(summary["disconnected_inputs"], [])
                self.assertEqual(model, build_direct_dense(13, 3, arity, 84))

    def test_sparse_arity_keeps_balanced_routes_and_allows_fixed_head(self):
        for arity in (3, 4, 5, 6):
            with self.subTest(arity=arity):
                model = build_network(29, (7, 13), 3, 4, 15, arity=arity, head_arity=3)
                summary = architecture_summary(model)
                self.assertEqual(summary["parameter_bits"], 20 * (1 << arity) + 12 * 8)
                usage = Counter(dict.fromkeys(range(29), 0))
                for cell in model.program.cells[:7]:
                    self.assertEqual(len(set(cell.sources)), arity)
                    usage.update(cell.sources)
                self.assertLessEqual(max(usage.values()) - min(usage.values()), 1)

        historical = architecture_summary(build_network(784, (512, 512), 10, 128, 42))
        self.assertLessEqual(historical["vote_receptive_fields"]["max"], 27)
        self.assertEqual(historical["parameter_bits"], 18_432)
        self.assertEqual(historical["routing_bits_fixed_width"], 82_944)

    def test_hidden_counts_and_paths_survive_composition(self):
        model = build_hidden_dense(
            17, (5, 3), 2, 4, 4, arity=(3, 2), thresholds=(4, 4),
            placement=("central", "midpoint"),
        )
        summary = architecture_summary(model)
        self.assertEqual(model.layer_widths, (30, 20, 30, 12, 8))
        self.assertEqual(model.layer_names[-1], "output")
        self.assertEqual(summary["trainable_luts"], 68)
        self.assertEqual(summary["fixed_aggregate_groups"], 8)
        self.assertEqual(summary["fixed_thresholds"], 32)
        self.assertEqual(summary["parameter_bits"], 404)
        self.assertEqual(summary["class_receptive_fields"], [17, 17])
        self.assertEqual(summary["vote_receptive_fields"], {"min": 17, "median": 17.0, "mean": 17.0, "max": 17})
        self.assertEqual([block["encoded_dimensions"] for block in summary["dense_blocks"]], [20, 12])
        self.assertEqual([block["input_dimensions"] for block in summary["dense_blocks"]], [17, 20])

        rng = Random(81)
        trace = forward(model.program, tuple(rng.getrandbits(33) for _ in range(17)), 33)
        thresholds = {}
        for output, cell in enumerate(model.program.cells, 17):
            if isinstance(cell, Threshold):
                thresholds.setdefault(cell.sources, []).append((cell.threshold, trace[output]))
        for outputs in thresholds.values():
            cuts = [cut for cut, _ in outputs]
            self.assertEqual(cuts, sorted(set(cuts)))
            for (_, lower), (_, higher) in zip(outputs, outputs[1:]):
                self.assertEqual(higher & ~lower, 0)

    def test_threshold_placement_and_resolution_leave_first_contributions_paired(self):
        models = [
            build_hidden_dense(47, (5,), 3, 6, 9, arity=2, thresholds=count, placement=placement)
            for count, placement in ((1, "midpoint"), (4, "midpoint"), (4, "central"), (8, "central"))
        ]
        paired = models[0].program.cells[:120]
        self.assertTrue(all(isinstance(cell, Cell) for cell in paired))
        self.assertTrue(all(model.program.cells[:120] == paired for model in models))
        nominal, central = (model.program.cells[120:124] for model in models[1:3])
        self.assertEqual(tuple(cell.sources for cell in nominal), tuple(cell.sources for cell in central))
        self.assertLess(central[-1].threshold - central[0].threshold, nominal[-1].threshold - nominal[0].threshold)
        with self.assertRaisesRegex(ValueError, "threshold count"):
            build_hidden_dense(7, (2,), 3, 6, 9, thresholds=8)

    def test_mixed_model_roundtrip_preserves_all_scores(self):
        model = build_hidden_dense(29, (8, 4), 3, 6, 18, arity=(2, 3), thresholds=(4, 4))
        rng = Random(75)
        inputs = tuple(rng.getrandbits(37) for _ in range(29))
        expected = classification_scores(model, forward(model.program, inputs, 37), 37)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(model, path)
            model_after_load = load_model(path)
        trainable = model.program.trainable_signals
        self.assertEqual(model, model_after_load)
        self.assertEqual(trainable, model_after_load.program.trainable_signals)
        scores = classification_scores(model_after_load, forward(model_after_load.program, inputs, 37), 37)
        self.assertEqual(expected, scores)
        self.assertEqual(predict_classes(expected), predict_classes(scores))
