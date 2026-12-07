"""Integer Hamming loss for one or more packed outputs."""

from collections.abc import Sequence

from .bitvectors import _validate_signal, batch_mask


def _observed_bits(observation_mask: int | None, full_mask: int) -> int:
    if observation_mask is None:
        return full_mask
    _validate_signal(observation_mask, full_mask, "observation_mask")
    return observation_mask


def hamming_loss(
    prediction: int, target: int, batch_size: int, observation_mask: int | None = None
) -> int:
    """Count mismatched bits among the observed examples."""
    return total_hamming_loss((prediction,), (target,), batch_size, observation_mask)


def total_hamming_loss(
    predictions: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: int | None = None,
) -> int:
    """Sum Hamming losses across equally many prediction and target signals."""
    full_mask = batch_mask(batch_size)
    observed = _observed_bits(observation_mask, full_mask)
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same number of outputs")
    loss = 0
    for prediction, target in zip(predictions, targets, strict=True):
        _validate_signal(prediction, full_mask, "prediction")
        _validate_signal(target, full_mask, "target")
        loss += ((prediction ^ target) & observed).bit_count()
    return loss
