"""Replay the consensus and integer-inertia path captured at step05-research."""

import hashlib
import json
from pathlib import Path
import unittest

from lrp import Cell, Program, forward
from lrp.architecture import Model
from lrp.credit import consensus_credit
from lrp.objectives import classification_credit, classification_scores
from lrp.optimization import entry_evidence, initialize_state, propose_update


class HistoricalReplayTests(unittest.TestCase):
    def test_step05_robust_trajectory_preserves_tables_and_pressure(self):
        fixture = json.loads(Path(__file__).with_name("step05_replay.json").read_text())
        cells = tuple(Cell(table, tuple(route)) for table, route in zip(fixture["tables"], fixture["routes"], strict=True))
        populations = fixture["populations"]
        outputs = tuple(signal for population in populations for signal in population)
        program = Program(fixture["n_inputs"], cells, outputs)
        model = Model(program, len(populations), len(populations[0]))
        trainable = tuple(range(program.n_inputs, program.n_inputs + len(cells)))
        state = initialize_state(program, trainable)
        labels = fixture["labels"]
        size, observed, margin = len(labels), fixture["observed"], fixture["margin"]

        for step, expected in enumerate(fixture["expected"]):
            with self.subTest(step=step):
                trace = forward(state.program, fixture["inputs"], size)
                scores = classification_scores(model, trace, size)
                loss = sum(
                    max(0, margin - (score if label == class_id else model.votes_per_class - score))
                    for class_id, column in enumerate(scores)
                    for row, (score, label) in enumerate(zip(column, labels, strict=True))
                    if observed & (1 << row)
                )
                payload = [tuple(cell.table for cell in state.program.cells), state.pressures]
                digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
                self.assertEqual((loss, digest), (expected["loss"], expected["state_sha256"]))
                if step + 1 == len(fixture["expected"]):
                    break
                targets, masks = classification_credit(
                    model, trace, labels, size, objective="one_vs_all",
                    margin=margin, observation_mask=observed, scores=scores,
                )
                preferences = consensus_credit(state.program, trace, targets, size, masks)
                votes = entry_evidence(state.program, trace, preferences, trainable, size)
                state = propose_update(state, trainable, votes, fixture["threshold"])
