"""Atomic Step 12.2 checkpoints with lossless arrays and stochastic state."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lcl.architecture import model_from_payload, model_to_payload
from lcl.inertia import OptimizerState

from .training_checkpoint import _data_identity

_FORMAT = "lcl-step122-v1"


@dataclass(frozen=True)
class Checkpoint:
    model: object
    state: OptimizerState
    adaptation: dict | None
    configuration: dict
    dataset: dict
    initial: dict
    history: tuple


def _extract_arrays(value, arrays):
    if isinstance(value, np.ndarray):
        name = f"array_{len(arrays)}"
        arrays[name] = value
        return {"$array": name}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {name: _extract_arrays(item, arrays) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_extract_arrays(item, arrays) for item in value]
    return value


def _restore_arrays(value, archive):
    if isinstance(value, dict):
        if set(value) == {"$array"}:
            return archive[value["$array"]]
        return {key: _restore_arrays(item, archive) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_arrays(item, archive) for item in value]
    return value


def save_checkpoint(path, trainer, configuration, dataset, initial, history):
    model, pressure = trainer.snapshot()
    adapter = trainer.adaptation
    arrays = {"pressure": np.fromiter((v for row in pressure.pressures for v in row), dtype=np.float32)}
    meta = {
        "format": _FORMAT,
        "model": model_to_payload(model),
        "configuration": configuration,
        "dataset": dataset,
        "initial": initial,
        "history": history,
        "adaptation": _extract_arrays(adapter.to_payload(arrays=True), arrays) if adapter is not None else None,
    }
    arrays["metadata"] = np.frombuffer(json.dumps(meta, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".training-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, *, configuration=None, dataset=None):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        if meta["format"] != _FORMAT:
            raise ValueError("unsupported Step 12.2 checkpoint format")
        saved_config = meta["configuration"]
        saved_data = meta["dataset"]
        history = tuple(meta["history"])
        if configuration is not None and configuration != saved_config:
            raise ValueError("checkpoint configuration differs from the requested run")
        if dataset is not None and _data_identity(saved_data, len(history)) != _data_identity(dataset, len(history)):
            raise ValueError("checkpoint dataset or completed orders differ from the requested run")
        model = model_from_payload(meta["model"])
        adapter = _restore_arrays(meta["adaptation"], archive)
        if (adapter is None) != (saved_config["policy"] == "greedy"):
            raise ValueError("checkpoint adaptation state differs from the requested policy")
        pressure = archive["pressure"]
        program = model.program
        sizes = [program.cells[i - program.n_inputs].adjustable_bits for i in program.trainable_signals]
        if (pressure.dtype != np.float32 or pressure.shape != (sum(sizes),) or not np.isfinite(pressure).all()
                or np.any(pressure < 0) or np.any(pressure >= saved_config["threshold"])):
            raise ValueError("checkpoint contains invalid ordinary pressure")
        cuts = np.cumsum(sizes[:-1], dtype=np.intp)
        rows = tuple(tuple(row.tolist()) for row in np.split(pressure, cuts))
    return Checkpoint(model, OptimizerState(model.program, rows), adapter, saved_config, saved_data,
                      meta["initial"], history)
