"""Read-only finite interventions for the one-bank point-basis LCL model."""

from dataclasses import dataclass, replace

import numpy as np

from lcl.kernels import pack_columns, unpack_columns
from lcl.program import forward, select_outputs

from .step122_diagnostics import _apply, _edit


_MIXER, _RECEIVING, _HEAD = "bank0.mixer", "bank0.receiving", "head"
_FAMILIES = (_MIXER, _RECEIVING, _HEAD)
_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Outcome:
    hidden: np.ndarray
    scores: np.ndarray
    probabilities: np.ndarray
    loss: np.ndarray


def probability(scores):
    masses = scores.astype(np.float64) + 1
    return masses / masses.sum(axis=-1, keepdims=True)


def total_variation(before, after):
    return .5 * np.abs(after - before).sum(axis=-1)


def probabilities_after(scores, score_delta):
    """Exact integer numerator for the probability displacement of valid scores."""
    baseline = np.asarray(scores, dtype=np.int64)
    step = np.asarray(score_delta, dtype=np.int64)
    masses = baseline + 1
    old_total = masses.sum(axis=-1, keepdims=True)
    move = step.sum(axis=-1, keepdims=True)
    return (old_total * step - masses * move) / (old_total * (old_total + move))


class Interventions:
    """Exact all-entry Jacobians and local pair algebra on a fixed example array.

    Axes are example, parameter, then functional component. The hidden map is
    sparse by construction: hidden_delta stores only each parameter's receiver
    coordinate and units supplies that coordinate. Head edits have zero hidden
    values. Use apply for a complete independent before-and-after execution.
    """

    def __init__(self, trainer, inputs, targets):
        model = trainer.model
        if (model.connectivity != "sequential" or len(model.hidden_widths) != 1
                or getattr(trainer, "basis", "point") != "point"):
            raise ValueError("Exact geometry requires one ordinary bank and point receiving tables.")
        self.trainer = trainer
        self.inputs = np.asarray(inputs)
        self.executable = tuple(trainer.banks), trainer.head_bits
        self.trace = _apply(trainer, self.inputs, self.executable)
        self.scores = self.trace.head.scores
        self.hidden = self.trace.banks[0].outputs
        self.probabilities = probability(self.scores)
        labels = np.asarray(targets)
        if labels.shape == (len(self.inputs),) and labels.dtype.kind in "iu":
            if np.any((labels < 0) | (labels >= model.classes)):
                raise ValueError("Label outside the class range.")
            labels = np.eye(model.classes, dtype=np.float64)[labels]
        if (labels.shape != self.scores.shape or not np.isfinite(labels).all()
                or np.any(labels < 0) or not np.allclose(labels.sum(axis=1), 1, rtol=0, atol=1e-7)):
            raise ValueError("Each example needs a valid class probability distribution.")
        self.targets = labels.astype(np.float64, copy=False)
        self.loss = self.losses(self.scores)
        self.width = model.hidden_widths[0]
        self.nclasses = model.classes
        self.fan_in = self.inputs.shape[1]
        bank = self.executable[0][0]
        self.coefficients = self.executable[1].reshape(model.classes, self.width, 2).astype(np.int8)
        self.coefficients = self.coefficients[:, :, 1] - self.coefficients[:, :, 0]
        parts = (
            (_MIXER, bank.mixer, bank.mixer_pressure is not None),
            (_RECEIVING, bank.activation, bank.activation_pressure is not None),
            (_HEAD, self.executable[1], True),
        )
        locations, units, families = [], [], {}
        self.bits = {}
        for family, bits, enabled in parts:
            start = len(locations)
            if enabled:
                self.bits[family] = bits
                locations.extend((family, i) for i in range(bits.size))
                if family == _HEAD:
                    units.extend(np.arange(bits.size) // 2 % self.width)
                else:
                    units.extend(np.arange(bits.size) // (bits.size // self.width))
            families[family] = slice(start, len(locations))
        self.parameters = tuple(locations)
        self.index = {p: i for i, p in enumerate(self.parameters)}
        self.units = np.asarray(units, dtype=np.intp)
        self.family_slices = families
        self.hidden_delta, self.score_jacobian = self._elementary()
        self.probability_jacobian = probabilities_after(self.scores[:, None, :], self.score_jacobian)
        self.loss_jacobian = self.loss_changes(self.score_jacobian)

    def losses(self, scores):
        """FP64 CE from exact integer scores, with examples on the first axis."""
        axes = (len(self.inputs), *([1] * (scores.ndim - 2)), self.targets.shape[1])
        labels = self.targets.reshape(axes)
        return -(labels * np.log(probability(scores))).sum(axis=-1)

    def loss_changes(self, score_delta):
        """CE differences using stable log ratios with exact integer deltas."""
        shape = (len(self.inputs), *([1] * (score_delta.ndim - 2)), self.targets.shape[1])
        masses = (self.scores + 1).reshape(shape)
        target = self.targets.reshape(shape)
        shifted_total = score_delta.sum(axis=-1)
        old_total = masses.sum(axis=-1)
        return target.sum(axis=-1) * np.log1p(shifted_total / old_total) - (
            target * np.log1p(score_delta / masses)
        ).sum(axis=-1)

    def _elementary(self):
        deltas = np.zeros((len(self.inputs), len(self.parameters)), dtype=np.int8)
        score = np.zeros((*deltas.shape, self.nclasses), dtype=np.int8)
        counts = self.trace.banks[0].counts
        bank = self.executable[0][0]
        mixers = self.family_slices[_MIXER]
        if mixers.stop != mixers.start:
            # A count increment is active only at the addressed entry currently
            # equal to zero. An addressed one instead permits a decrement.
            address = (self.inputs[:, None, :, None] == np.arange(2)[None, None, None, :])
            count_delta = address * (1 - 2 * bank.mixer.astype(np.int8))
            next_count = counts[:, :, None, None] + count_delta
            hidden_after = bank.activation[np.arange(self.width)[None, :, None, None], next_count]
            deltas[:, mixers] = (hidden_after.astype(np.int8) - self.hidden[:, :, None, None]).reshape(
                len(self.inputs), -1)
        receiving = self.family_slices[_RECEIVING]
        if receiving.stop != receiving.start:
            active = counts[:, :, None] == np.arange(self.fan_in + 1)[None, None, :]
            deltas[:, receiving] = (active * (1 - 2 * bank.activation.astype(np.int8))).reshape(len(self.inputs), -1)
        body = slice(0, receiving.stop)
        score[:, body, :] = deltas[:, body, None] * self.coefficients[:, self.units[body]].T[None, :, :]
        head = self.family_slices[_HEAD]
        head_bits = self.executable[1].reshape(self.nclasses, self.width, 2)
        addressed = self.hidden[:, None, :, None] == np.arange(2)[None, None, None, :]
        signed = (addressed * (1 - 2 * head_bits.astype(np.int8))).reshape(len(self.inputs), -1)
        relatives = np.arange(head.stop - head.start)
        score[:, head.start + relatives, relatives // (2 * self.width)] = signed
        return deltas, score

    def masks(self, keys):
        masks = {}
        for family, flat_index in keys:
            if (family, flat_index) not in self.index:
                raise KeyError((family, flat_index))
            if family not in masks:
                masks[family] = np.zeros_like(self.bits[family], dtype=np.bool_)
            if masks[family].flat[flat_index]:
                raise ValueError("A modification set cannot contain duplicate parameter entries.")
            masks[family].flat[flat_index] = True
        return masks

    def apply(self, keys):
        """Complete forward execution of a modification set without publishing it."""
        candidate = _apply(self.trainer, self.inputs, _edit(self.executable, self.masks(keys)))
        scores = candidate.head.scores
        return Outcome(candidate.banks[0].outputs, scores, probability(scores), self.losses(scores))

    def pair(self, left, right):
        """Return score, loss and hidden mixed finite differences for two bits."""
        p, r = self.index[left], self.index[right]
        if p == r:
            raise ValueError("Mixed differences require distinct bits.")
        score_curvature = np.zeros_like(self.scores, dtype=np.int8)
        hidden_curvature = np.zeros_like(self.hidden, dtype=np.int8)
        if self.units[p] == self.units[r]:
            unit = self.units[p]
            left_family, right_family = left[0], right[0]
            if left_family != _HEAD and right_family != _HEAD:
                base = self.trace.banks[0].counts[:, unit]
                bank = self.executable[0][0]
                revised = base.copy()
                for family, entry in (left, right):
                    if family == _MIXER:
                        _, x, b = np.unravel_index(entry, bank.mixer.shape)
                        direction = 1 - 2 * int(bank.mixer.flat[entry])
                        revised += (self.inputs[:, x] == b) * direction
                joint_hidden = bank.activation[unit, revised].astype(np.int8)
                for family, entry in (left, right):
                    if family == _RECEIVING:
                        joint_hidden ^= (revised == entry % (self.fan_in + 1))
                difference = joint_hidden - self.hidden[:, unit] - self.hidden_delta[:, p] - self.hidden_delta[:, r]
                hidden_curvature[:, unit] = difference
                score_curvature = difference[:, None] * self.coefficients[:, unit]
            elif left_family != right_family:
                head_index, body = (left[1], r) if left_family == _HEAD else (right[1], p)
                c, address = head_index // (2 * self.width), head_index % 2
                direction = 1 - 2 * int(self.executable[1].flat[head_index])
                old_visit = self.hidden[:, unit] == address
                new_visit = self.hidden[:, unit] + self.hidden_delta[:, body] == address
                score_curvature[:, c] = direction * (new_visit.astype(np.int8) - old_visit)
        joint = self.score_jacobian[:, p] + self.score_jacobian[:, r] + score_curvature
        loss = self.loss_changes(joint) - self.loss_jacobian[:, p] - self.loss_jacobian[:, r]
        return score_curvature, loss, hidden_curvature

    def summary(self):
        """Summarize the observed geometry of all adjustable entries."""
        move = .5 * np.abs(self.probability_jacobian).sum(axis=-1)
        gains = -self.loss_jacobian.mean(axis=0)
        hidden_spectrum = np.concatenate([
            np.linalg.svd(self.hidden_delta[:, self.units == unit], compute_uv=False)
            for unit in range(self.width)
        ])
        variants = {
            "hidden": _geometry(self.hidden_delta, hidden_spectrum=hidden_spectrum, units=self.units),
            "scores": _geometry(self.score_jacobian),
            "probability": _geometry(self.probability_jacobian),
            "loss": _geometry(self.loss_jacobian),
        }
        effects = {}
        for family, subset in {**self.family_slices, "all": slice(None)}.items():
            if not len(gains[subset]):
                continue
            effects[family] = {
                "entries": len(gains[subset]),
                "loss_gains": _distribution(gains[subset]),
                "beneficial": int((gains[subset] > _TOLERANCE).sum()),
                "harmful": int((gains[subset] < -_TOLERANCE).sum()),
                "neutral": int((np.abs(gains[subset]) <= _TOLERANCE).sum()),
                "predictively_inactive": int((move[:, subset].max(axis=0) <= _TOLERANCE).sum()),
                "per_edit_mean_tv": _distribution(move[:, subset].mean(axis=0)),
                "per_example_tv": _distribution(move[:, subset]),
                "per_example_absolute_loss_displacement": _distribution(np.abs(self.loss_jacobian[:, subset])),
                "per_edit_mean_hidden_change": _distribution(np.abs(self.hidden_delta[:, subset]).mean(axis=0)),
                "per_edit_mean_score_l1": _distribution(np.abs(self.score_jacobian[:, subset]).sum(axis=-1).mean(axis=0)),
            }
        return {
            "examples": len(self.inputs),
            "parameters": len(self.parameters),
            "total_evidence_with_pseudocount": _distribution(self.scores.sum(axis=1) + self.nclasses),
            "target_cross_entropy": float(self.loss.mean()),
            "effects": effects,
            "jacobians": variants,
        }


def _distribution(values):
    values = np.asarray(values)
    return {
        "min": float(values.min()),
        "p10": float(np.quantile(values, .1)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, .9)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _cosine_summary(matrix, columns, units=None, *, seed=126):
    """Sample signed column associations and retain undefined-pair coverage."""
    if len(columns) < 2:
        return {"pairs": 0, "defined_pairs": 0, "signed": None, "absolute": None,
                "pearson_defined_pairs": 0, "pearson_signed": None}
    rng = np.random.default_rng(seed)
    pairs = min(4096, len(columns) * (len(columns) - 1) // 2)
    if len(columns) <= 91:
        a, b = np.triu_indices(len(columns), k=1)
    else:
        a = rng.integers(len(columns), size=pairs)
        b = rng.integers(len(columns) - 1, size=pairs)
        b += b >= a
    left, right = columns[a], columns[b]
    norms = np.linalg.norm(matrix, axis=0)
    valid = (norms[left] > _TOLERANCE) & (norms[right] > _TOLERANCE)
    if not valid.any():
        return {"pairs": pairs, "defined_pairs": 0, "signed": None, "absolute": None,
                "pearson_defined_pairs": 0, "pearson_signed": None}
    left, right = left[valid], right[valid]
    dots = np.einsum("ij,ij->j", matrix[:, left], matrix[:, right])
    rows = len(matrix)
    if units is not None:
        dots[units[left] != units[right]] = 0
        rows *= len(set(units))
    cosine = np.clip(dots / (norms[left] * norms[right]), -1, 1)
    sums = matrix.sum(axis=0)
    variances = np.square(norms) - np.square(sums) / rows
    centered = (variances[left] > _TOLERANCE) & (variances[right] > _TOLERANCE)
    covariance = dots[centered] - sums[left[centered]] * sums[right[centered]] / rows
    pearson = covariance / np.sqrt(variances[left[centered]] * variances[right[centered]])
    return {
        "pairs": pairs,
        "defined_pairs": int(valid.sum()),
        "signed": _distribution(cosine),
        "absolute": _distribution(np.abs(cosine)),
        "same_direction_fraction": float((cosine >= 1 - _TOLERANCE).mean()),
        "opposite_direction_fraction": float((cosine <= -1 + _TOLERANCE).mean()),
        "pearson_defined_pairs": int(centered.sum()),
        "pearson_signed": _distribution(np.clip(pearson, -1, 1)) if centered.any() else None,
    }


def _geometry(jacobian, *, hidden_spectrum=None, units=None):
    instances, parameters = jacobian.shape[:2]
    flat = jacobian.reshape(instances, parameters, -1).transpose(0, 2, 1).reshape(-1, parameters).astype(np.float64)
    active = np.flatnonzero(np.abs(flat).max(axis=0) > _TOLERANCE)
    if hidden_spectrum is None:
        singular = np.linalg.svd(flat, compute_uv=False)
    else:
        singular = np.sort(hidden_spectrum)[::-1]
    maximum = singular.max(initial=0)
    rows = flat.shape[0] if units is None else flat.shape[0] * len(set(units))
    tolerance = maximum * max(rows, parameters)
    nonzero = singular[singular > tolerance * np.finfo(np.float64).eps]
    direction_mass = nonzero**2
    weight = direction_mass / direction_mass.sum() if len(nonzero) else direction_mass
    result = {"rank": len(nonzero), "energy_entropy_rank": float(np.exp(-np.sum(weight * np.log(weight)))) if len(weight) else 0.0}
    return {
        "functional_components_per_example": rows // instances,
        "nonzero_columns": len(active),
        "zero_columns": parameters - len(active),
        "all_columns": {**result, "normalizer": float(np.sqrt(instances * parameters)),
                        "nonzero_singular_values": (nonzero / np.sqrt(instances * parameters)).tolist(),
                        "cosine": _cosine_summary(flat, np.arange(parameters), units)},
        "active_columns": {**result, "normalizer": float(np.sqrt(instances * len(active))),
                           "nonzero_singular_values": (nonzero / np.sqrt(instances * len(active))).tolist()
                           if len(active) else [], "cosine": _cosine_summary(flat, active, units)},
    }


def duplicate_model(model, factor):
    """Replicate each receiver and all of its votes with independent editable bits."""
    if (len(model.hidden_widths) != 1 or model.connectivity != "sequential"
            or type(factor) is not int or factor < 1):
        raise ValueError("Use a positive integer replication of a one-bank program.")
    width, = model.hidden_widths
    n_inputs = model.program.n_inputs
    cells = model.program.cells
    hidden = tuple(cell for cell in cells[:width] for _ in range(factor))
    output = tuple(
        replace(cells[width + c * width + i], sources=(n_inputs + i * factor + copy,))
        for c in range(model.classes) for i in range(width) for copy in range(factor)
    )
    start = n_inputs + len(hidden)
    program = replace(model.program, cells=hidden + output, outputs=tuple(range(start, start + len(output))))
    return replace(model, program=program, hidden_widths=(width * factor,))


def flip_model(model, keys):
    """Flip flattened editable bit coordinates directly in the packed program."""
    if len(model.hidden_widths) != 1 or model.connectivity != "sequential":
        raise ValueError("Only one-bank point-table coordinates are supported.")
    width, = model.hidden_widths
    cells = list(model.program.cells)
    mixer_bits = cells[0].mixer_bits
    receiving_bits = cells[0].activation_bits
    formats = {_MIXER: (0, width, mixer_bits, "mixer"),
               _RECEIVING: (0, width, receiving_bits, "activation"),
               _HEAD: (width, model.classes * width, 2, "table")}
    seen = set()
    for family, index in keys:
        start, size, bits, field = formats[family]
        if not 0 <= index < size * bits or (family, index) in seen:
            raise ValueError("A modification set needs distinct valid bit coordinates.")
        seen.add((family, index))
        unit, address = divmod(index, bits)
        cell = cells[start + unit]
        if (family == _MIXER and not cell.train_mixer) or (family == _RECEIVING and not cell.train_activation):
            raise ValueError("Cannot modify a fixed parameter family.")
        cells[start + unit] = replace(cell, **{field: getattr(cell, field) ^ (1 << address)})
    return replace(model, program=replace(model.program, cells=tuple(cells)))


def packed_scores(model, inputs):
    """Independent complete-program reference using the exact packed executor."""
    inputs = np.asarray(inputs)
    trace = forward(model.program, pack_columns(inputs), len(inputs))
    hidden = unpack_columns(trace[model.program.n_inputs:model.program.n_inputs + model.votes_per_class], len(inputs))
    votes = unpack_columns(select_outputs(model.program, trace), len(inputs))
    scores = votes.reshape(len(inputs), model.classes, model.votes_per_class).sum(axis=-1, dtype=np.int64)
    return hidden, scores
