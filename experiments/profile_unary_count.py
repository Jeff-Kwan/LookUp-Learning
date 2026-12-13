"""Read-only synthetic timing of the Unary–Count stages; no model training."""

import argparse
import json
from time import perf_counter

import numpy as np

from lcl import UnaryCount
from lcl.kernels import unary_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--inputs', type=int, default=784)
    parser.add_argument('--outputs', type=int, default=1568)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error('dimensions and repeats must be positive')
    rng = np.random.default_rng(7)
    bits = rng.integers(2, size=(args.outputs, args.inputs, 2), dtype=np.uint8)
    x = rng.integers(2, size=(args.batch, args.inputs), dtype=np.uint8)
    g = rng.normal(size=(args.batch, args.outputs)).astype(np.float32)
    layer = UnaryCount(bits)
    moments = layer.moments(x, g)
    evidence = layer.normalized_evidence(x, moments)
    readiness = np.zeros(bits.shape, dtype=np.float32)

    def packed_forward():
        return unary_counts(x, bits[..., 0], bits[..., 1], integer_only=True)

    np.testing.assert_array_equal(layer.forward(x), packed_forward())

    def time_ms(function):
        function()
        start = perf_counter()
        for _ in range(args.repeats):
            function()
        return round(1000 * (perf_counter() - start) / args.repeats, 3)

    stages = {
        'affine_forward': lambda: layer.forward(x),
        'packed_forward_reference': packed_forward,
        'input_wishes': lambda: layer.backward(g),
        'evidence_moments': lambda: layer.moments(x, g),
        'rms_normalization': lambda: layer.normalized_evidence(x, moments),
        'parameter_transitions': lambda: UnaryCount(bits).apply_evidence(readiness, evidence, threshold=.5),
    }
    print(json.dumps({'shape': vars(args), 'milliseconds': {k: time_ms(v) for k, v in stages.items()}}, indent=2))


if __name__ == '__main__':
    main()
