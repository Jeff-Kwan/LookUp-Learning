"""Evaluate flat ensembles of independent, training-selected narrow endpoints."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from lrp.overparameterization import expand_program

from .step04_controls import ensemble_row
from .step05_tasks import study_tasks


def evaluate_ensembles(task_map, groups, routing_seed, factors=(3, 9)):
    """Group starts without replacement and sum member training costs.

    Each member is supplied as (seed, table vector, CPU seconds), with its
    table vector already selected on observed training error alone.
    """
    result = []
    for condition, members in sorted(groups.items(), key=lambda item: str(item[0])):
        task_name, objective, policy, threshold = condition
        task = task_map[task_name]
        ordered = sorted(members, key=lambda member: member[0])
        if len({member[0] for member in ordered}) != len(ordered):
            raise ValueError("ensemble conditions must contain distinct starts")
        for k in factors:
            architecture = expand_program(
                task.topology, k, "independent", "flat", routing_seed=routing_seed
            )
            for offset in range(0, len(ordered) - k + 1, k):
                batch = ordered[offset:offset + k]
                row = ensemble_row(
                    task, architecture,
                    [member[0] for member in batch],
                    [member[1] for member in batch],
                )
                row.update(
                    objective=objective, policy=policy, threshold=threshold,
                    sum_member_training_cpu_seconds=sum(member[2] for member in batch),
                    observed_logical_pairs=task.observed.bit_count() * len(task.targets),
                    heldout_logical_pairs=task.held_out.bit_count() * len(task.targets),
                )
                result.append(row)
    return result


def select_members(archive):
    """Read best decoded table vectors from the fixed update checkpoint."""
    groups = defaultdict(list)
    for row in archive["runs"]:
        if (
            row["replicas"] != 1
            or row["method"] != "consensus"
            or row["schedule"] != "full"
            or row["aggregation"] != "flat"
            or not row["update_endpoint_complete"]
        ):
            continue
        point = row["checkpoint_update_budget"]["best_decoded"]
        if point["tables"] is None:
            raise ValueError("a narrow member is missing its training-selected table vector")
        key = (row["task"], row["objective"], row["policy"], row["threshold"])
        groups[key].append((row["seed"], point["tables"], row["cpu_seconds"]))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning", required=True, type=Path, help="Step 5 capacity archive")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.learning.suffix == ".gz" else open
    with opener(args.learning, "rt", encoding="utf-8") as handle:
        archive = json.load(handle)
    routing_seed = archive["protocol"]["routing_seed"]
    rows = evaluate_ensembles(study_tasks(), select_members(archive), routing_seed)
    if not rows:
        raise ValueError("the archive contains too few completed narrow starts")
    data = {
        "source_archive": args.learning.name,
        "routing_seed": routing_seed,
        "selection": "best decoded training state within the fixed update budget",
        "ensemble_runs": rows,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} flat ensembles to {args.output}")


if __name__ == "__main__":
    main()
