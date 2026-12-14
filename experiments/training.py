"""Shared command-line settings, evaluation, and telemetry for training runners."""

import numpy as np

from .epoch_data import BATCH


READINESS_QUANTILES = (0, .05, .25, .5, .75, .95, 1)


def projection_names(blocks):
    return ["embedding", *(f"residual_{i}_{j}" for i in range(1, blocks + 1) for j in (1, 2)), "head"]


def parse_training_args(parser):
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    return args


def _classification_metrics(scores, targets):
    true = scores[np.arange(len(targets)), targets]
    differences = scores - true[:, None]
    differences[np.arange(len(targets)), targets] = np.iinfo(differences.dtype).min
    margin = -differences.max(axis=1)
    ce = np.log1p((scores.sum(axis=1) + scores.shape[1] - (true + 1)) / (true + 1))
    predicted = scores.argmax(axis=1)
    return {"accuracy": float(np.mean(predicted == targets)), "ce": float(np.mean(ce)),
            "margin": float(np.mean(margin)), "mean_score_mass": float(np.mean(scores.sum(axis=1))),
            "ties": int((margin == 0).sum()), "max_logit_span": int(np.ptp(scores, axis=1).max(initial=0)),
            "p_true_at_least_0999": float(np.mean(ce <= -np.log(.999)))}


def evaluate(network, inputs, targets):
    scores = np.concatenate([network.forward(inputs[start:start + BATCH]).scores
                             for start in range(0, len(inputs), BATCH)])
    return _classification_metrics(scores, targets)


def bit_telemetry(learner, telemetry, steps):
    for stats, state in zip(telemetry.values(), learner.readiness, strict=True):
        readiness, frequency = {}, {}
        for family, values in zip(("outgoing", "receiving"), state, strict=True):
            if values is None:
                continue
            key = "outgoing_flips" if family == "outgoing" else "receiver_flips"
            readiness[family] = dict(
                quantiles=np.quantile(values, READINESS_QUANTILES).tolist(),
                fraction_negative=float(np.mean(values < 0)), fraction_zero=float(np.mean(values == 0)),
            )
            frequency[family] = stats[key] / (steps * values.size)
        stats["readiness"] = readiness
        stats["flip_frequency"] = frequency
