"""Frozen comparisons of full path and bounded graded credit on paired traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from platform import python_version, system
from random import Random
from statistics import median
from time import process_time

from lrp.architecture import load_model
from lrp.bitvectors import batch_mask
from lrp.composition import build_composition
from lrp.credit import _local_sensitivities, _positions
from lrp.credit105 import MODES, PropagationMetrics, propagate_graded
from lrp.dense_architecture import build_dense_classifier
from lrp.graded_credit import AGREEMENT_SCALE, weight_at
from lrp.interventions import _graph_context, _sample_signals, _score_signs, _summarize
from lrp.objectives import classification_scores
from lrp.objectives105 import direct_supervision, pack_direct_weights
from lrp.program import Cell, Program, forward

from .epoch_data import prepare_epochs
from .mnist import write_report


def _losses_at_48_digits(scores, labels):
    """Independent, high-precision scaled CE reference over complete score rows."""
    scale = Decimal(32)
    losses = []
    for row, label in zip(zip(*scores, strict=True), labels, strict=True):
        maximum = max(row)
        shifted = tuple(Decimal(score - maximum) / scale for score in row)
        denominator = sum(value.exp() for value in shifted)
        losses.append(maximum - row[label] + scale * denominator.ln())
    return losses


def _direct_at_48_digits(model, trace, labels, scores):
    """Evaluate the two finite alternatives independently at each class/row."""
    scale = Decimal(32)
    q_scale = Decimal(AGREEMENT_SCALE)
    up = (1 / scale).exp() - 1
    down = (-1 / scale).exp() - 1
    cases = []
    for row, label in zip(zip(*scores, strict=True), labels, strict=True):
        maximum = max(row)
        probabilities = [Decimal(score - maximum) / scale for score in row]
        exponents = [value.exp() for value in probabilities]
        normalizer = sum(exponents)
        row_cases = []
        for index, numerator in enumerate(exponents):
            truth = int(index == label)
            # An additive change of a single exponential accounts for the changed
            # class normalization. This reference stays in Decimal throughout.
            zero_loss_difference = truth - scale * ((normalizer + up * numerator) / normalizer).ln()
            one_loss_difference = truth + scale * ((normalizer + down * numerator) / normalizer).ln()
            row_cases.append((q_scale * zero_loss_difference, q_scale * one_loss_difference))
        cases.append(row_cases)
    return [
        [cases[row][k][(trace[signal] >> row) & 1] for row in range(len(labels))]
        for k, signals in enumerate(model.populations)
        for signal in signals
    ]


def _scalar(
    program, sensitivities, weights, observed, size, *, mode, round_weights, precise=False,
):
    """Independent row arithmetic using frozen local sensitivity masks.

    The packed local derivatives are held fixed to isolate the numerical effect
    of rounding. Separate unit tests build local derivatives with scalar node
    reevaluation.
    """
    zero = Decimal(0) if precise else 0
    values = [[zero] * size for _ in range(program.n_inputs + len(program.cells))]
    mass = [[0] * size for _ in values]
    for index, output in enumerate(program.outputs):
        for row in _positions(observed[index]):
            values[output][row] += weights[index][row]
            mass[output][row] += 1
    result = [None] * len(values)
    for index in range(len(values) - 1, -1, -1):
        incoming = values[index]
        denominator = mass[index]
        if round_weights:
            projected = [
                (1 if value > 0 else -1) * ((abs(value) * 2 + m) // (2 * m)) if m and value else 0
                for value, m in zip(incoming, denominator, strict=True)
            ]
        else:
            projected = [value / m if m else zero for value, m in zip(incoming, denominator, strict=True)]
        result[index] = projected
        transmitted = projected if mode == "bounded" else incoming
        for source, negative, positive in sensitivities.get(index, ()):
            for mask, direction in ((negative, -1), (positive, 1)):
                target, target_mass = values[source], mass[source]
                if mode == "bounded":
                    for row in _positions(mask):
                        target[row] += direction * transmitted[row]
                        target_mass[row] += 1
                else:
                    for row in _positions(mask):
                        target[row] += direction * transmitted[row]
                        target_mass[row] += denominator[row]
    return result


def _reference_sensitivities(program, trace, full, cache, first_source):
    return {
        signal: tuple(entries)
        for signal, cell in enumerate(program.cells, program.n_inputs)
        if (entries := [
            (source, neg, pos)
            for source, neg, pos in _local_sensitivities(cell, trace, trace[signal], full, cache, first_source)
            if source >= first_source and (neg or pos)
        ])
    }


def _widths(metrics):
    return {
        name: getattr(metrics, name)
        for name in (
            "peak_numerator_planes", "peak_mass_planes", "peak_transmitted_magnitude_planes",
            "peak_numerator_magnitude", "peak_mass", "peak_frontier_planes", "returned_weight_planes",
            "sensitive_consumer_positions", "informative_consumer_positions", "cancelled_consumer_positions",
            "unsupported_consumer_positions", "supported_zero_consumer_positions",
            "conflicting_merge_positions", "cancelling_merge_positions", "rounded_to_zero_positions",
        )
    }


def _measure(program, trace, weights, observed, size, cache, mode, repeats, first_source):
    kwargs = {"aggregation_cache": cache, "mode": mode, "propagate_inputs": not first_source}
    durations = []
    for _ in range(repeats):
        started = process_time()
        result = propagate_graded(program, trace, weights, observed, size, **kwargs)
        durations.append(process_time() - started)
    metrics = PropagationMetrics()
    measured = propagate_graded(program, trace, weights, observed, size, metrics=metrics, **kwargs)
    if measured != result:
        raise AssertionError("instrumentation changed propagated weights")
    return result, {
        "backward_cpu_seconds_median": median(durations),
        "instrumented_local_sensitivity_cpu_seconds": metrics.sensitivity_cpu_seconds,
        "instrumented_accumulation_cpu_seconds": metrics.accumulation_cpu_seconds,
        "instrumented_normalization_cpu_seconds": metrics.normalization_cpu_seconds,
        "peak_frontier_batch_payload_bytes": metrics.peak_frontier_planes * ((size + 7) // 8),
        "returned_batch_payload_bytes": metrics.returned_weight_planes * ((size + 7) // 8),
        **_widths(metrics),
    }


def _synthetic_cases(repeats):
    rng = Random(105)
    cases = []
    for fanout, depth in ((2, 1), (2, 12), (4, 1), (4, 12), (4, 40), (32, 1), (128, 1), (512, 1)):
        size = 512
        if depth == 1:
            cells = (Cell(2, (0,)),) * fanout
            n_inputs = 1
        else:
            n_inputs = fanout
            previous = tuple(range(n_inputs))
            built = []
            for _ in range(depth):
                built.extend(Cell((1 << (1 << fanout)) - 2, previous) for _ in range(fanout))
                previous = tuple(range(len(built), len(built) + fanout))
            cells = tuple(built)
        outputs = tuple(range(n_inputs + len(cells) - fanout, n_inputs + len(cells)))
        program = Program(n_inputs, cells, outputs)
        trace = forward(program, (0,) * n_inputs, size)
        weights = tuple(pack_direct_weights([rng.randrange(-16, 17) for _ in range(size)]) for _ in outputs)
        observed = (batch_mask(size),) * len(outputs)
        methods = {}
        for mode in MODES:
            result, metrics = _measure(program, trace, weights, observed, size, {}, mode, repeats, 0)
            means = [
                sum(sum(abs(weight_at(result.weights[signal], row)) for row in range(size)) for signal in signals)
                / (size * len(signals) * AGREEMENT_SCALE)
                for signals in (range(n_inputs), outputs)
            ]
            methods[mode] = metrics | {
                "mean_input_magnitude": means[0], "mean_terminal_supervision_magnitude": means[1],
            }
        cases.append({"fanout": fanout, "depth": depth, "batch_size": size, "methods": methods})
    return cases


def _interventions(model, inputs, labels, sampled):
    size = len(labels)
    full = batch_mask(size)
    grouped = {}
    for signal in sampled:
        traces = [forward(model.program, inputs, size, overrides={signal: forced}) for forced in (0, full)]
        zero, one = [_losses_at_48_digits(classification_scores(model, trace, size), labels)
                     for trace in traces]
        negative = positive = 0
        # Mathematically identical expressions can differ at the final Decimal
        # digits after separately evaluating two equivalent classifier states.
        tolerance = Decimal("1e-36")
        for row, delta in enumerate(a - b for a, b in zip(zero, one, strict=True)):
            negative |= (delta < -tolerance) << row
            positive |= (delta > tolerance) << row
        grouped[signal] = negative, positive
    return grouped


def _per_bank(stages, packed, quantized_unrounded, precise, first_source):
    grouped = defaultdict(Counter)
    for stage, fitted, starting_quantized, exact in zip(
        stages[first_source:], packed[first_source:], quantized_unrounded[first_source:],
        precise[first_source:], strict=True,
    ):
        record = grouped[stage]
        for row, (starting, true) in enumerate(zip(starting_quantized, exact, strict=True)):
            value = weight_at(fitted, row)
            record["positions"] += 1
            record["absolute_propagated"] += abs(value)
            record["nonzero_propagated"] += value != 0
            record["absolute_unrounded"] += float(abs(true))
            record["unrounded_nonzero"] += abs(true) > Decimal("1e-36")
            record["absolute_total_quantization_error"] += float(abs(value - true))
            record["absolute_internal_quantization_error"] += float(abs(value - starting))
            record["absolute_transmitted_direct_quantization_error"] += float(abs(starting - true))
    banks = {}
    for stage, values in grouped.items():
        positions = values["positions"]
        banks[stage] = {
            "positions": positions,
            "mean_absolute_propagated": values["absolute_propagated"] / positions / AGREEMENT_SCALE,
            "nonzero_propagated_fraction": values["nonzero_propagated"] / positions,
            "mean_absolute_unrounded": values["absolute_unrounded"] / positions / AGREEMENT_SCALE,
            "unrounded_nonzero_fraction": values["unrounded_nonzero"] / positions,
            "mean_absolute_total_quantization_error":
                values["absolute_total_quantization_error"] / positions / AGREEMENT_SCALE,
            "mean_absolute_internal_quantization_error":
                values["absolute_internal_quantization_error"] / positions / AGREEMENT_SCALE,
            "mean_absolute_transmitted_direct_quantization_error":
                values["absolute_transmitted_direct_quantization_error"] / positions / AGREEMENT_SCALE,
        }
    return banks


def _mnist_case(model, inputs, labels, repeats):
    size = len(labels)
    full = batch_mask(size)
    program = model.program
    cache = {}
    trace = forward(program, inputs, size, aggregation_cache=cache)
    scores = classification_scores(model, trace, size)
    weights, observed = direct_supervision(model, trace, labels, size, scores=scores, objective="cross_entropy")
    encoded = [[weight_at(weight, row) for row in range(size)] for weight in weights]
    truth = _direct_at_48_digits(model, trace, labels, scores)
    fanout, depth, stages = _graph_context(model)
    sampled = _sample_signals(model, fanout, stages, 3, 105)
    effects = _interventions(model, inputs, labels, sampled)
    sensitivities = _reference_sensitivities(program, trace, full, cache, program.n_inputs)
    methods = {}
    for mode in MODES:
        result, metrics = _measure(program, trace, weights, observed, size, cache, mode, repeats, program.n_inputs)
        started = process_time()
        reference = _scalar(program, sensitivities, encoded, observed, size, mode=mode, round_weights=True)
        scalar_seconds = process_time() - started
        for expected, weight in zip(reference, result.weights, strict=True):
            if any(value != weight_at(weight, row) for row, value in enumerate(expected)):
                raise AssertionError(f"packed {mode} propagation differs from the frozen scalar reference")
        quantized_direct = [[Decimal(value) for value in output] for output in encoded]
        quantized_unrounded = _scalar(
            program, sensitivities, quantized_direct, observed, size, mode=mode, round_weights=False, precise=True,
        )
        precise = _scalar(program, sensitivities, truth, observed, size, mode=mode, round_weights=False, precise=True)
        comparisons = Counter()
        samples = []
        for signal in sampled:
            counts = _score_signs(result.preferences[signal], *effects[signal], full)
            comparisons.update(counts)
            samples.append({
                "signal": signal, "stage": stages[signal], "structural_fanout": fanout[signal],
                "depth": depth[signal], **_summarize(counts),
            })
        methods[mode] = metrics | {
            "scalar_accumulation_cpu_seconds": scalar_seconds,
            "exact_scalar_integer_reference": True,
            "receiver_intervened_directions": _summarize(comparisons),
            "receiver_samples": samples,
            "by_stage": _per_bank(stages, result.weights, quantized_unrounded, precise, program.n_inputs),
        }
    return methods


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1:
        parser.error("rows and repeats must be positive")
    result = {
        "python": python_version(), "system": system(),
        "synthetic": _synthetic_cases(args.repeats),
        "timing_protocol": (
            "Median uninstrumented CPU over repeated packed backward calls on the same precomputed trace. "
            "Component times come from a separate instrumented pass. Scalar timing starts from the same "
            "precomputed local sensitivity masks."
        ),
    }
    if not args.synthetic_only:
        batches = prepare_epochs(
            args.data_dir, batch_size=args.rows, split_seed=42, order_seed=4201,
            epochs=1, train_limit=args.rows, validation_limit=1,
        )
        inputs, labels = batches.train[0][0]
        models = {
            "dense_32_initial": (build_dense_classifier(784, (32,), 10, 128, 42), None),
            "dense_32x2_initial": (build_dense_classifier(784, (32, 32), 10, 128, 42), None),
            "sparse_128x4_initial": (build_composition(784, (128,) * 4, 10, 128, 42), None),
        }
        paths = {
            "dense_32_archived": Path("experiments/results/step10-models/epoch1/threshold-full-normalized-42.json"),
            "sparse_128x4_archived": Path("experiments/results/step10-models/epoch5/sparse-deep-normalized-42.json"),
        }
        for name, path in paths.items():
            models[name] = load_model(path), path
        with localcontext() as context:
            context.prec = 48
            result["mnist"] = {
                name: {
                    "model_path": str(path) if path else None,
                    "executable_sha256": sha256(path.read_bytes()).hexdigest() if path else None,
                    "methods": _mnist_case(model, inputs, labels, args.repeats),
                }
                for name, (model, path) in models.items()
            }
        result["dataset"] = batches.metadata
        result["mnist_propagates_to_external_inputs"] = False
        result["decimal_reference_precision"] = 48
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, result)


if __name__ == "__main__":
    main()
