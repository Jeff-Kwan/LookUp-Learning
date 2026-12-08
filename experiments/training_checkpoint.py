"""Atomic training state, including optional example-level receiving moments."""

from dataclasses import dataclass
import gzip
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from lcl.architecture import Model, model_from_payload, model_to_payload
from lcl.inertia import OptimizerState
from lcl.learner import INERTIA_THRESHOLD
from lcl.statistical import StatisticalState


_FORMAT = "lcl-training-raw-count-ce-v1"


@dataclass(frozen=True)
class TrainingCheckpoint:
    model: Model
    state: OptimizerState
    configuration: dict
    dataset: dict
    history: tuple[dict, ...]
    activation_states: tuple[StatisticalState, ...] | None

    @property
    def completed_epochs(self):
        return len(self.history)


def _validate_pressure(model, state):
    if model.program != state.program:
        raise ValueError("optimizer pressure must describe the saved executable")
    program = model.program
    expected = [program.cells[s - program.n_inputs].adjustable_bits for s in program.trainable_signals]
    if len(state.pressures) != len(expected) or any(
        len(row) != length or any(type(value) is not float or not isfinite(value)
                                  or not 0 <= value < INERTIA_THRESHOLD for value in row)
        for row, length in zip(state.pressures, expected)
    ):
        raise ValueError("pressure has an invalid shape or value")


def _validate_moments(model, configuration, states):
    enabled = configuration.get("statistical_receiving", False)
    if type(enabled) is not bool or enabled != (states is not None):
        raise ValueError("checkpoint receiving evidence does not match the configured policy")
    if states is None:
        return
    cursor = 0
    if len(states) != len(model.hidden_widths):
        raise ValueError("one receiving moment array pair is required per bank")
    for state, width in zip(states, model.hidden_widths, strict=True):
        receiver = model.program.cells[cursor]
        if not receiver.train_activation or state.signed.shape != (width, len(receiver.sources) + 1):
            raise ValueError("receiving moment shape does not match its editable bank")
        cursor += width


def _data_identity(dataset, epochs):
    identity = {
        key: value for key, value in dataset.items()
        if key not in ("data_cpu_seconds", "data_wall_seconds", "train_order_sha256", "order_seeds")
    }
    for key in ("order_seeds", "train_order_sha256"):
        if key in dataset:
            if len(dataset[key]) < epochs:
                raise ValueError("checkpoint history exceeds its data schedule")
            identity[key] = dataset[key][:epochs]
    return identity


def save_training_checkpoint(path, model, state, *, configuration, dataset, history, activation_states=None):
    """Save a complete epoch using an atomic replacement of the previous checkpoint."""
    _validate_pressure(model, state)
    _validate_moments(model, configuration, activation_states)
    history = tuple(history)
    _data_identity(dataset, len(history))
    payload = {
        "format": _FORMAT,
        "model": model_to_payload(model),
        "pressure": state.pressures,
        "activation_states": [state.to_payload() for state in activation_states] if activation_states else None,
        "configuration": configuration,
        "dataset": dataset,
        "history": history,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".training-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_checkpoint(path, *, configuration=None, dataset=None):
    """Restore LCL with raw-count losses, rejecting historical optimizer units."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("format") != _FORMAT:
        raise ValueError("Unsupported training checkpoint format. Use the corresponding historical tag.")

    saved_config = payload["configuration"]
    saved_data = payload["dataset"]
    history = tuple(payload["history"])
    if configuration is not None and configuration != saved_config:
        raise ValueError("checkpoint configuration differs from the requested run")
    identity = _data_identity(saved_data, len(history))
    if dataset is not None and identity != _data_identity(dataset, len(history)):
        raise ValueError("checkpoint dataset or completed epoch orders differ from the requested run")

    model = model_from_payload(payload["model"])
    state = OptimizerState(model.program, tuple(tuple(row) for row in payload["pressure"]))
    _validate_pressure(model, state)
    encoded = payload["activation_states"]
    states = None if encoded is None else tuple(StatisticalState.from_payload(row) for row in encoded)
    _validate_moments(model, saved_config, states)
    return TrainingCheckpoint(model, state, saved_config, saved_data, history, states)
