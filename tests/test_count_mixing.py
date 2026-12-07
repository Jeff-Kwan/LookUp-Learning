"""Reference checks for dense count communication and cancellation diagnostics."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from lrp.architecture import load_model, save_model
from lrp.bitvectors import batch_mask, pack
from lrp.credit import consensus_credit
from lrp.encoding_diagnostics import encoding_metrics, encoding_update_metrics
from lrp.mixing import build_hidden_dense
from lrp.program import Cell, CountBit, Program, Threshold, Xor, forward, replace_tables


class CountMixingTests(unittest.TestCase):
    def test_dimension_matched_controls_pair_contributions_and_head_exactly(self):
        parameters = (13, (4,), 3, 5, 19)
        threshold = build_hidden_dense(*parameters, arity=3, thresholds=3, placement="central")
        binary = build_hidden_dense(*parameters, arity=3, encoding="binary")
        gray = build_hidden_dense(*parameters, arity=3, encoding="gray")
        parity = build_hidden_dense(*parameters, arity=3, encoding="xor")
        single = build_hidden_dense(*parameters, arity=3)
        for model in (threshold, binary, gray, parity, single):
            self.assertEqual(model.program.cells[:20], binary.program.cells[:20])
            self.assertTrue(all(isinstance(node, Cell) for node in model.program.cells[:20]))
        for model in (threshold, binary, gray):
            self.assertEqual(model.layer_widths, (20, 12, 15))
            self.assertEqual(model.program.cells[-15:], binary.program.cells[-15:])
        self.assertEqual(parity.layer_widths, (20, 4, 15))
        self.assertEqual(parity.program.cells[-15:], single.program.cells[-15:])
        with self.assertRaisesRegex(ValueError, "encoding must be"):
            build_hidden_dense(*parameters, encoding="unknown")

    def test_packed_encoding_and_slot_coverage_match_scalar_interventions(self):
        arity = 4
        size = 1 << arity
        full = batch_mask(size)
        sources = tuple(range(arity))
        inputs = tuple(pack((row >> bit) & 1 for row in range(size)) for bit in sources)
        encoders = (
            (tuple(CountBit(sources, bit, "binary") for bit in range(3)), lambda x: x),
            (tuple(CountBit(sources, bit, "gray") for bit in range(3)), lambda x: x ^ (x >> 1)),
            ((Xor(sources),), lambda x: x & 1),
            ((Threshold(sources, 2),), lambda x: int(x >= 2)),
        )
        for nodes, reference in encoders:
            with self.subTest(nodes=nodes):
                output_signals = tuple(range(arity, arity + len(nodes)))
                program = Program(arity, nodes, output_signals)
                cache = {}
                trace = forward(program, inputs, size, aggregation_cache=cache)
                preferences = consensus_credit(
                    program, trace, (full,) + (0,) * (len(nodes) - 1), size,
                    (full,) + (0,) * (len(nodes) - 1), aggregation_cache=cache,
                )
                metrics = encoding_metrics(nodes, output_signals, trace, cache, preferences, full, size)
                toward_any = toward_low = all_changed = 0
                for row in range(size):
                    count = row.bit_count()
                    observed = sum(((trace[signal] >> row) & 1) << bit
                                   for bit, signal in enumerate(output_signals))
                    self.assertEqual(observed, reference(count))
                    for vote in sources:
                        other = count - ((row >> vote) & 1)
                        difference = reference(other) ^ reference(other + 1)
                        toward_any += difference != 0
                        toward_low += bool(difference & 1)
                        all_changed += difference.bit_count()
                positions = arity * size
                self.assertEqual(metrics["distinct_count_vectors"], 5)
                self.assertEqual(metrics["distinct_embeddings"], len({reference(i) for i in range(5)}))
                self.assertEqual(metrics["fraction_sensitive_for_any_coordinate"], toward_any / positions)
                self.assertEqual(metrics["fraction_receiving_any_encoding_credit"], toward_low / positions)
                self.assertEqual(metrics["fraction_with_post_consensus_credit"], toward_low / positions)
                self.assertEqual(metrics["fraction_sensitive_per_coordinate"], all_changed / (positions * len(nodes)))
                self.assertEqual(metrics["adjacent_hamming_max"], max(
                    (reference(count) ^ reference(count + 1)).bit_count() for count in range(arity)
                ))

    def test_composed_counts_roundtrip_executable_and_keep_fixed_nodes_untrainable(self):
        model = build_hidden_dense(29, (6, 3), 3, 6, 72, arity=(2, 3), encoding=("binary", "gray"))
        rng = Random(78)
        inputs = tuple(rng.getrandbits(35) for _ in range(29))
        expected = forward(model.program, inputs, 35)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "count.json"
            save_model(model, path)
            restored = load_model(path)
        self.assertEqual(model, restored)
        self.assertEqual(expected, forward(restored.program, inputs, 35))
        for index, node in enumerate(model.program.cells, 29):
            self.assertEqual(isinstance(node, Cell), index in model.program.trainable_signals)

    def test_simultaneous_xor_cancellation_is_distinct_from_count_cancellation(self):
        model = build_hidden_dense(6, (1,), 2, 2, 68, arity=2, encoding="xor")
        program = replace_tables(model.program, {6: 0, 7: 0, 8: 0})
        changed = replace_tables(program, {6: 15, 7: 15})
        inputs = (0b001, 0b101, 0b011, 0b100, 0b000, 0b111)
        before = forward(program, inputs, 3)
        after = forward(changed, inputs, 3)
        metrics = encoding_update_metrics(model, before, after, 3)["mix_1_xor"]
        self.assertEqual(metrics["vote_change_positions"], 3)
        self.assertEqual(metrics["vote_changes_without_count_change"], 0)
        self.assertEqual(metrics["vote_changes_without_encoding_change"], 3)
        self.assertEqual(metrics["count_changes_without_encoding_change"], 3)
