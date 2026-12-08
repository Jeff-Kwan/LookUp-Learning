"""Step 10 epoch ordering, pressure continuation, and dense turnover checks."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.epoch_data import prepare_epochs
from experiments.mnist import prepare
from experiments.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from lrp.architecture import Model, build_network
from lrp.dense import DenseReceiver
from lrp.mnist import Images, MNIST, PIXELS_PER_IMAGE
from lrp.optimization import initialize_state
from lrp.program import Program, replace_tables
from lrp.training import _dense_batch_counts, evaluate, train_one_epoch
from tests.test_training import no_timing


def _unpack_small_indices(batches):
    return [
        sum(((packed >> row) & 1) << bit for bit, packed in enumerate(batch.inputs[:4]))
        for batch in batches
        for row in range(len(batch.labels))
    ]


class TrainingCheckpointTests(unittest.TestCase):
    def test_epoch_one_matches_legacy_order_and_later_orders_keep_membership(self):
        pixels = bytes(
            255 if index < 4 and row & (1 << index) else 0
            for row in range(16)
            for index in range(PIXELS_PER_IMAGE)
        )
        dataset = MNIST(Images(pixels, bytes(row % 10 for row in range(16))), None)
        train, validation = tuple(range(13)), (13, 14, 15)
        args = dict(batch_size=3, split_seed=42, order_seed=4201, train_limit=7, validation_limit=2)
        with patch("experiments.epoch_data.load_mnist", return_value=dataset) as load, patch(
            "experiments.epoch_data.stratified_split", return_value=(train, validation),
        ) as split:
            legacy = prepare(Path("data"), **args)
            packed = prepare_epochs(Path("data"), epochs=5, **args)
        self.assertEqual(legacy.train, packed.train[0])
        self.assertEqual(legacy.validation, packed.validation)
        self.assertEqual([call.kwargs["include_test"] for call in load.call_args_list], [False, False])
        self.assertEqual([call.kwargs["seed"] for call in split.call_args_list], [42, 42])

        first = list(train)
        Random(4201).shuffle(first)
        first = first[:7]
        self.assertEqual(_unpack_small_indices(packed.train[0]), first)
        for index, epoch in enumerate(packed.train[1:], start=1):
            expected = sorted(first)
            Random(4201 + index).shuffle(expected)
            self.assertEqual(_unpack_small_indices(epoch), expected)
            self.assertEqual([len(batch.labels) for batch in epoch], [3, 3, 1])
        self.assertEqual(_unpack_small_indices(packed.validation), [13, 14])
        self.assertEqual(len(set(packed.metadata["train_order_sha256"])), 5)

    def test_separate_resumed_epoch_preserves_pressure_and_full_trajectory(self):
        base = build_network(3, (), 2, 1, 11)
        trainable = base.program.trainable_signals
        model = replace(base, program=replace_tables(base.program, dict.fromkeys(trainable, 0)))
        batch = (((0, 0, 0), bytes((1,))),)
        config = {"threshold": 2, "credit_merge": "consensus", "widths": ()}
        first_data = {
            "split_seed": 42, "train_examples": 1, "validation_examples": 1,
            "order_seeds": [4201], "train_order_sha256": ["first"],
        }
        extended_data = first_data | {
            "order_seeds": [4201, 4202], "train_order_sha256": ["first", "second"], "data_cpu_seconds": 10,
        }

        def observe(_model, old, update, _batch, index):
            return {"update": index, "positive_vote_old_pressure": old.pressures[1][0]}

        common = dict(threshold=2, return_state=True, curve_train_batches=batch, observe_update=observe)
        first_model, first_metrics, first_state = train_one_epoch(model, batch, batch, **common)
        self.assertEqual(first_model, model)
        self.assertEqual(first_state.pressures[1][0], 1)
        self.assertEqual(initialize_state(model.program, trainable).pressures[1][0], 0)
        continuous_model, continuous_metrics, continuous_state = train_one_epoch(
            first_model, batch, batch, initial_state=first_state, flip_history=first_metrics["flip_history"], **common,
        )
        untouched_trace = evaluate(first_model, batch)
        self.assertEqual(first_state.pressures[1][0], 1)
        self.assertEqual(
            no_timing(untouched_trace), no_timing(first_metrics["checkpoints"][-1]["training_probe"]),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "resume.json.gz"
            save_training_checkpoint(
                path, first_model, first_state, configuration=config, dataset=first_data, history=[first_metrics],
            )
            loaded = load_training_checkpoint(path, configuration=config, dataset=extended_data)
            self.assertEqual(loaded.completed_epochs, 1)
            self.assertEqual(loaded.state, first_state)
            resumed_model, resumed_metrics, resumed_state = train_one_epoch(
                loaded.model, batch, batch, initial_state=loaded.state,
                flip_history=loaded.history[-1]["flip_history"], **common,
            )
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_training_checkpoint(path, configuration=config | {"threshold": 3})
            different_order = extended_data | {"train_order_sha256": ["different", "second"]}
            with self.assertRaisesRegex(ValueError, "dataset"):
                load_training_checkpoint(path, dataset=different_order)

        self.assertEqual(continuous_model, resumed_model)
        self.assertEqual(continuous_state, resumed_state)
        self.assertEqual(no_timing(continuous_metrics), no_timing(resumed_metrics))
        self.assertEqual(resumed_metrics["batches"][0]["observations"]["positive_vote_old_pressure"], 1)
        whole_model, _, whole_state = train_one_epoch(model, batch + batch, batch, threshold=2, return_state=True)
        self.assertEqual(whole_model, resumed_model)
        self.assertEqual(whole_state, resumed_state)

    def test_dense_normalized_resume_fits_activation_and_keeps_mixer_frozen(self):
        fixed = DenseReceiver((0,), 0, 0, train_mixer=False)
        model = Model(Program(1, (fixed, fixed), (1, 2)), 2, 1)
        batch = (((0,), bytes((1,))),)
        common = dict(threshold=2, credit_merge="signed-normalized", return_state=True, propagate_inputs=False)
        first_model, first_metrics, first_state = train_one_epoch(model, batch, batch, **common)
        self.assertEqual(first_model.program, model.program)
        self.assertEqual(first_state.pressures[1], (16, 0))
        self.assertEqual(first_metrics["batches"][0]["dense_families"]["activation"]["visited_addresses"], 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dense.json.gz"
            config = {"threshold": 2, "credit_merge": "signed-normalized"}
            save_training_checkpoint(path, first_model, first_state, configuration=config, dataset={}, history=[first_metrics])
            saved = load_training_checkpoint(path)
            resumed_model, resumed_metrics, resumed_state = train_one_epoch(
                saved.model, batch, batch, initial_state=saved.state,
                flip_history=saved.history[-1]["flip_history"], **common,
            )
        uninterrupted_model, _, uninterrupted_state = train_one_epoch(model, batch + batch, batch, **common)
        self.assertEqual(uninterrupted_model, resumed_model)
        self.assertEqual(uninterrupted_state, resumed_state)
        self.assertEqual(resumed_state.pressures[1], (0, 0))
        self.assertEqual(resumed_model.program.cells[1].activation, 1)
        self.assertTrue(all(receiver.mixer == 0 for receiver in resumed_model.program.cells))
        families = resumed_metrics["batches"][0]["dense_families"]
        self.assertEqual(families["mixer"]["adjustable_entries"], 0)
        self.assertEqual(families["activation"]["first_modifications"], 1)

    def test_encoded_pressure_validation_and_atomic_replacement(self):
        model = build_network(3, (), 2, 1, 11)
        initial = initialize_state(model.program, model.program.trainable_signals)
        positive = ((511, *initial.pressures[0][1:]), initial.pressures[1])
        config = {"threshold": 32, "credit_merge": "signed-normalized"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "resume.json.gz"
            state = replace(initial, pressures=positive)
            save_training_checkpoint(path, model, state, configuration=config, dataset={}, history=[])
            self.assertEqual(load_training_checkpoint(path).state, state)
            original = path.read_bytes()
            invalid = replace(state, pressures=((512, *positive[0][1:]), positive[1]))
            with self.assertRaisesRegex(ValueError, "threshold"):
                save_training_checkpoint(path, model, invalid, configuration=config, dataset={}, history=[])
            with self.assertRaises(TypeError):
                save_training_checkpoint(
                    path, model, state, configuration=config, dataset={"unexpected": object()}, history=[],
                )
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_dense_turnover_carries_compact_family_order_and_first_flips(self):
        before = DenseReceiver((0, 1), 0b1000, 0b100, train_mixer=False)
        after = before.with_table(0b101)
        metrics = {"mixer": Counter(), "activation": Counter()}
        _dense_batch_counts(before, after, (1, 0, -3), (0, 2, 0), 0b001, 0, 0, metrics)
        self.assertEqual(metrics["mixer"]["stored_entries"], 4)
        self.assertEqual(metrics["mixer"]["adjustable_entries"], 0)
        self.assertEqual(metrics["mixer"]["active_connections"], 1)
        self.assertEqual(metrics["activation"]["stored_entries"], 3)
        self.assertEqual(metrics["activation"]["first_modifications"], 1)
        self.assertEqual(metrics["activation"]["absolute_evidence_sum"], 4)
        self.assertEqual(metrics["activation"]["pressure_sum"], 2)
        _dense_batch_counts(after, before, (-1, 0, 1), (0, 0, 2), 0b001, 0b001, 0b001, metrics)
        self.assertEqual(metrics["activation"]["flipped_entries"], 2)
        self.assertEqual(metrics["activation"]["first_modifications"], 1)
        self.assertEqual(metrics["activation"]["consecutive_reversals"], 1)
