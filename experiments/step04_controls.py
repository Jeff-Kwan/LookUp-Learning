"""Measure replica connectivity and evaluate independently trained ensembles."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import process_time

from lrp import Program, forward
from lrp.dag_credit import consensus_credit
from lrp.learning import replace_tables
from lrp.overparameterization import ReplicaArchitecture, expand_program

from .step03_tasks import Task
from .step04_tasks import PRIMARY_TASKS, STUDY_TASKS, study_tasks, teacher_witness

CAPACITIES = (1, 3, 9, 27, 81)


def body_connectivity(architecture: ReplicaArchitecture) -> dict:
    """Measure replica interactions while excluding fixed readouts and shared inputs."""
    program = architecture.template
    trainable = set(architecture.trainable)
    replica = {
        signal: member for role in architecture.role_signals for member, signal in enumerate(role)
    }
    downstream = Counter()
    body_edges = cross_edges = 0
    for signal in sorted(trainable):
        sources = program.cells[signal - program.n_inputs].sources
        for source in set(sources) & trainable:
            body_edges += 1
            cross_edges += replica[signal] != replica[source]
            downstream[source] += 1

    components = architecture.body_component_sizes
    return {
        "body_edges": body_edges,
        "cross_replica_label_edges": cross_edges,
        "trainable": len(trainable),
        "structurally_active_trainable": len(architecture.active_trainable),
        "fixed": architecture.fixed_count,
        "weak_body_components": len(components),
        "component_size_histogram": dict(sorted(Counter(components).items())),
        "body_fanout_histogram": dict(sorted(Counter(downstream[i] for i in trainable).items())),
    }


def verify_embedding(
    task: Task, architecture: ReplicaArchitecture, *, witness: Program | None = None
) -> dict:
    teacher = architecture.embed(teacher_witness(task) if witness is None else witness)
    trace = forward(teacher, task.inputs, task.size)
    logical = architecture.predict(trace, task.size)
    if logical != task.targets:
        raise RuntimeError(f"teacher embedding changed logical targets for {task.name}")
    for group, target in zip(architecture.populations, task.targets, strict=True):
        if any(trace[signal] != target for signal in group):
            raise RuntimeError(f"teacher embedding changed a replica target for {task.name}")
    structure = body_connectivity(architecture)
    if structure["structurally_active_trainable"] != structure["trainable"]:
        raise RuntimeError(f"replication introduced unused body cells for {task.name}")
    return structure


def connectivity_sweep(task_map, routing_seed):
    rows = []
    for name in STUDY_TASKS:
        task = task_map[name]
        for replicas in CAPACITIES if name in PRIMARY_TASKS else (1, 9):
            for family in ("independent", "interconnected") if replicas > 1 else ("independent",):
                architecture = expand_program(task.topology, replicas, family, "tree", routing_seed=routing_seed)
                rows.append({
                    "task": name, "replicas": replicas, "family": family, "routing_seed": routing_seed,
                    **verify_embedding(task, architecture),
                })
    return rows


def compare_readout_credit(task, routing_seed):
    """Hold the random body fixed while changing only its initial readout."""
    rows = []
    for family in ("independent", "interconnected"):
        for k in CAPACITIES:
            architectures = {
                strategy: expand_program(task.topology, k, family, strategy, routing_seed=routing_seed)
                for strategy in ("tree", "flat")
            }
            for seed in range(20264000, 20264004):
                predictions = {}
                useful_votes = {}
                body_traces = {}
                for name, architecture in architectures.items():
                    program = architecture.initialize(seed)
                    trace = forward(program, task.inputs, task.size)
                    predictions[name] = architecture.predict(trace, task.size)
                    body_traces[name] = tuple(trace[i] for i in architecture.trainable)
                    desired, masks = architecture.supervision(trace, task.targets, task.size, task.observed)
                    credit = consensus_credit(program, trace, desired, task.size, masks)
                    useful_votes[name] = sum(
                        (credit[signal][0] | credit[signal][1]).bit_count()
                        for group in architecture.populations for signal in group
                    )
                if body_traces["tree"] != body_traces["flat"]:
                    raise RuntimeError("readout comparison changed body initialization")
                rows.append({
                    "task": task.name, "family": family, "replicas": k, "seed": seed,
                    "mismatched_decoded_bits": sum(
                        ((tree ^ flat) & task.observed).bit_count()
                        for tree, flat in zip(predictions["tree"], predictions["flat"], strict=True)
                    ),
                    "informative_vote_pairs": useful_votes,
                    "observed_vote_pairs": task.observed.bit_count() * len(task.targets) * k,
                })
    return rows


def ensemble_row(task, architecture, starts, table_vectors):
    """Evaluate an unselected ensemble of complete narrow training runs."""
    tables = {
        signal: table_vectors[replica][role]
        for role, signals in enumerate(architecture.role_signals)
        for replica, signal in enumerate(signals)
    }
    start = process_time()
    program = replace_tables(architecture.template, tables)
    predictions = architecture.predict(forward(program, task.inputs, task.size), task.size)
    cpu = process_time() - start
    return {
        "task": task.name,
        "replicas": architecture.replicas,
        "seeds": starts,
        "training_errors": sum(
            ((value ^ target) & task.observed).bit_count()
            for value, target in zip(predictions, task.targets, strict=True)
        ),
        "heldout_errors": sum(
            ((value ^ target) & task.held_out).bit_count()
            for value, target in zip(predictions, task.targets, strict=True)
        ) if task.held_out else None,
        "aggregation_and_forward_cpu_seconds": cpu,
    }


def narrow_ensembles(task_map, data, routing_seed):
    selections = {}
    for row in data["runs"]:
        if (row["replicas"], row["aggregation"], row["method"], row["schedule"]) != (1, "tree", "consensus", "full"):
            continue
        if "final" in row.get("snapshots", {}):
            selections.setdefault(row["task"], []).append(row)
    result = []
    for name, starts in selections.items():
        task = task_map[name]
        starts.sort(key=lambda row: row["seed"])
        for k in (3, 9):
            architecture = expand_program(task.topology, k, "independent", "tree", routing_seed=routing_seed)
            for first in range(0, len(starts) - k + 1, k):
                members = starts[first:first + k]
                row = ensemble_row(
                    task,
                    architecture,
                    [member["seed"] for member in members],
                    [member["snapshots"]["final"]["tables"] for member in members],
                )
                row["sum_member_training_cpu_seconds"] = sum(member["cpu_seconds"] for member in members)
                result.append(row)
    return result


def unconditional_probe(task_map, routing_seed):
    """Keep the proposal rule fixed while disabling acceptance in a small diagnostic."""
    from random import Random

    from .step04_learning import Work, _depths, _fingerprint, _proposal, _score

    result = []
    for name in ("parity9_free", "shared_reconvergent"):
        task = task_map[name]
        for k in (1, 9, 27):
            family = "independent" if k == 1 else "interconnected"
            architecture = expand_program(task.topology, k, family, "tree", routing_seed=routing_seed)
            for seed in range(20264000, 20264005):
                work = Work()
                rng = Random(seed)
                program = architecture.initialize(seed)
                depths = _depths(program)
                state = _score(task, architecture, program, work)
                scores = [state.logical]
                seen = {_fingerprint(program)}
                stop = "update_limit"
                for _ in range(10):
                    if state.logical == 0:
                        stop = "exact"
                        break
                    proposal = _proposal(
                        task, architecture, state, architecture.trainable,
                        "consensus", rng, depths, work,
                    )
                    candidate = replace_tables(state.program, proposal.tables)
                    state = _score(task, architecture, candidate, work)
                    scores.append(state.logical)
                    if state.logical == 0:
                        stop = "exact"
                        break
                    fingerprint = _fingerprint(candidate)
                    if fingerprint in seen:
                        stop = "repeated_configuration"
                        break
                    seen.add(fingerprint)
                result.append({
                    "task": name, "replicas": k, "family": family, "seed": seed,
                    "scores": scores, "best_error": min(scores), "stop_reason": stop,
                })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning", type=Path, help="Use archived K=1 runs to construct ensembles")
    parser.add_argument("--unconditional", action="store_true", help="Replay a small no-acceptance probe")
    parser.add_argument("--routing-seed", type=int, default=4041)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task_map = study_tasks()
    data = {
        "routing_seed": args.routing_seed,
        "connectivity_and_embeddings": connectivity_sweep(task_map, args.routing_seed),
        "independently_trained_ensembles": [],
        "initial_readout_credit": compare_readout_credit(task_map["shared_reconvergent"], args.routing_seed),
    }
    if args.learning:
        opener = gzip.open if args.learning.suffix == ".gz" else open
        with opener(args.learning, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
        data["independently_trained_ensembles"] = narrow_ensembles(task_map, raw, args.routing_seed)
        if not data["independently_trained_ensembles"]:
            raise ValueError("the learning archive has insufficient narrow snapshots for ensemble controls")
    if args.unconditional:
        data["unconditional_probe"] = unconditional_probe(task_map, args.routing_seed)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
