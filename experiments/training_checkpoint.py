"""Atomic, self-contained checkpoints for continuing deterministic MNIST runs."""

from dataclasses import dataclass
import gzip
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from lrp.architecture import Model
from lrp.graded_credit import AGREEMENT_SCALE
from lrp.optimization import OptimizerState

_FORMAT = "lrp-training-checkpoint-v1"
_FLOAT_FORMAT = "lrp-training-checkpoint-float64-v1"
_FLOAT32_FORMAT = "lrp-training-checkpoint-float32-v1"


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Executable, optimizer memory, and reports from complete epochs."""

    model: Model
    state: OptimizerState
    configuration: dict
    dataset: dict
    history: tuple[dict, ...]

    @property
    def completed_epochs(self) -> int:
        return len(self.history)


def _expected_threshold(configuration):
    threshold = configuration["threshold"]
    if type(threshold) is not int or threshold < 1:
        raise ValueError("checkpoint threshold must be a positive integer")
    if (configuration.get("representation") not in ("float32", "float64")
            and configuration.get("credit_merge", "consensus").endswith("-normalized")):
        threshold *= AGREEMENT_SCALE
    return threshold


def _validate_state(model, state, configuration):
    if state.program != model.program:
        raise ValueError("optimizer state and executable do not match")
    program = model.program
    adjustable = tuple(
        program.cells[index - program.n_inputs].adjustable_bits for index in program.trainable_signals
    )
    threshold = _expected_threshold(configuration)
    pressure_type = float if configuration.get("representation") in ("float32", "float64") else int
    if len(state.pressures) != len(adjustable) or any(
        len(row) != count or any(
            type(value) is not pressure_type or not 0 <= value < threshold or (
                pressure_type is float and not isfinite(value)
            )
            for value in row
        )
        for row, count in zip(state.pressures, adjustable)
    ):
        raise ValueError("checkpoint pressures must match the adjustable entries and encoded threshold")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _format(configuration):
    return {"float32": _FLOAT32_FORMAT, "float64": _FLOAT_FORMAT}.get(configuration.get("representation"), _FORMAT)


def _data_identity(dataset, completed_epochs):
    identity = {
        name: value for name, value in dataset.items()
        if name not in ("data_cpu_seconds", "data_wall_seconds", "order_seeds", "train_order_sha256")
    }
    for key in ("order_seeds", "train_order_sha256"):
        if key in dataset:
            if len(dataset[key]) < completed_epochs:
                raise ValueError("checkpoint history exceeds its packed data schedule")
            identity[key] = dataset[key][:completed_epochs]
    return identity


def save_training_checkpoint(path, model, state, *, configuration, dataset, history):
    """Write executable and pressure together, replacing any prior complete checkpoint."""
    from lrp.architecture import model_to_payload

    _validate_state(model, state, configuration)
    history = tuple(history)
    _data_identity(dataset, len(history))
    payload = {
        "format": _format(configuration),
        "model": model_to_payload(model),
        "pressures": state.pressures,
        "configuration": configuration,
        "dataset": dataset,
        "completed_epochs": len(history),
        "history": history,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".training-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(payload, stream, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_checkpoint(path, *, configuration=None, dataset=None) -> TrainingCheckpoint:
    """Restore with optional configuration and completed-data identity checks."""
    from lrp.architecture import model_from_payload

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    saved_config = payload["configuration"]
    if payload["format"] != _format(saved_config):
        raise ValueError("unsupported training checkpoint format")
    saved_data = payload["dataset"]
    history = tuple(payload["history"])
    completed_epochs = len(history)
    if payload["completed_epochs"] != completed_epochs:
        raise ValueError("checkpoint history and completed epoch count do not match")
    if configuration is not None and _canonical(saved_config) != _canonical(configuration):
        raise ValueError("checkpoint configuration does not match the requested run")
    completed_data = _data_identity(saved_data, completed_epochs)
    if dataset is not None and _canonical(completed_data) != _canonical(_data_identity(dataset, completed_epochs)):
        raise ValueError("checkpoint dataset or completed epoch orders do not match the requested run")
    model = model_from_payload(payload["model"])
    state = OptimizerState(model.program, tuple(tuple(row) for row in payload["pressures"]))
    _validate_state(model, state, saved_config)
    return TrainingCheckpoint(model, state, saved_config, saved_data, history)
