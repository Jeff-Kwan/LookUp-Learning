"""Run the otherwise matched count-free control with anchored replacement memory."""

import argparse
import os
from functools import partial
from pathlib import Path

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .parallel import run_sweep
from .step11_learning import Condition, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=5)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    condition = Condition(f"count-pending-{args.seed}", "count", "free", seed=args.seed,
                          historical_memory="pending")
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    runner = partial(run, checkpoint_dir=args.checkpoints_dir, resume=args.resume)
    result = run_sweep((condition,), data, 1, args.models_dir, run=runner)
    result["environment"]["thread_limits"] = {key: os.getenv(key) for key in _THREADS}
    write_report(args.output, result)


if __name__ == "__main__":
    main()
