"""Selected dense learner from the Step 10.7 consolidation."""

from .composition107 import CompositionTrainer, build_composed_classifier
from .dense_architecture import build_dense_classifier
from .learning106 import ArrayTrainer


def build_learner(*, input_bits=784, width=32, depth=1, classes=10, votes_per_class=128, seed=42):
    """Build the standard NumPy learner with ordinary retained pressure.

    The first bank is initialized as a threshold mixer. Subsequent
    equal-width blocks are explicit XORs initialized to zero correction.
    Use `lrp.learning106.prepare_batch` to convert a packed labeled batch.
    """
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    widths = (width,) * depth
    if depth == 1:
        model = build_dense_classifier(input_bits, widths, classes, votes_per_class, seed, train_activation=False)
        trainer = ArrayTrainer
    else:
        model = build_composed_classifier(input_bits, widths, classes, votes_per_class, seed,
                                          composition="residual", initialization="zero-correction")
        trainer = CompositionTrainer
    return trainer(model, fixed=False, precision="float32", backward="bounded",
                   allocation="greedy", pressure_policy="original", threshold=32)
