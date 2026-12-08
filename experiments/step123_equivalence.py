"""Check full-training continuity from the tagged Step 12.2 reference."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from lcl.architecture import model_to_payload

from .io import write_report
from .step122_checkpoint import load_checkpoint


def _same(a, b):
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
                and a.tobytes() == b.tobytes())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _common_schema(value, template, added_fields):
    if isinstance(template, dict):
        added_fields.update(value.keys() - template.keys())
        return {key: _common_schema(value[key], item, added_fields) for key, item in template.items()}
    if isinstance(template, list):
        return [_common_schema(x, y, added_fields) for x, y in zip(value, template, strict=True)]
    return value


def _verified_science(ref, optimized, epochs=5):
    if len(ref) != epochs or len(optimized) != epochs:
        raise AssertionError(f"the comparison requires {epochs} complete epochs")
    counters = ("eligible", "committed", "evidence_resets", "consecutive_reversals", "newly_eligible",
                "still_uncommitted", "commitment_age_sum", "commitment_age_max", "historical_negative",
                "nonzero_evidence", "nonzero_opposing_sum", "positive_evidence", "negative_evidence")
    added_fields, rounding = set(), []

    def compare(key, left, right, position):
        if epochs == 15 and left != right:
            # The historical continuation predates several diagnostic fields.
            if key == "representation":
                right = _common_schema(right, left, added_fields)
            elif key in ("training", "training_probe", "validation"):
                actual, expected = right["count_ce"], left["count_ce"]
                if actual != expected and abs(actual - expected) <= np.spacing(np.float32(expected)):
                    rounding.append({"position": position, "metric": key, "reference": expected,
                                     "optimized": actual})
                    right = {**right, "count_ce": expected}
        if left != right:
            raise AssertionError((*position, key))

    for left, right in zip(ref, optimized, strict=True):
        for key in ("epoch", "examples", "updates", "training", "validation", "representation"):
            compare(key, left[key], right[key], (left["epoch"],))
        for a, b in zip(left["checkpoints"], right["checkpoints"], strict=True):
            for key in ("updates", "examples", "training_probe", "validation"):
                compare(key, a[key], b[key], (left["epoch"], a["updates"]))
        for i, (a, b) in enumerate(zip(left["batches"], right["batches"], strict=True), 1):
            if a.get("functional") != b.get("functional"):
                raise AssertionError((left["epoch"], i, "functional replay"))
            if a["families"].keys() != b["families"].keys():
                raise AssertionError((left["epoch"], i, "family names"))
            for name, row in a["families"].items():
                other = b["families"][name]
                for counter in counters:
                    if row.get(counter) != other.get(counter):
                        raise AssertionError((left["epoch"], i, name, counter, row.get(counter), other.get(counter)))
                if row.get("support_quantiles") != other.get("support_quantiles"):
                    raise AssertionError((left["epoch"], i, name, "sampled support quantiles"))
    return {"additional_representation_fields": sorted(added_fields), "count_ce_rounding": rounding}


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        obj = json.load(stream)
    if len(obj["runs"]) != 1:
        raise ValueError("provide a single-run five-epoch archive")
    return obj, obj["runs"][0]


def _schedule(dataset):
    return {key: value for key, value in dataset.items() if not key.endswith("_seconds")}


def verify(reference, optimized, epochs=5):
    old, a = _read(reference)
    new, b = _read(optimized)
    if a["configuration"] != b["configuration"]:
        raise AssertionError("configurations differ")
    da, db = old["datasets"]["128"], new["datasets"]["128"]
    if _schedule(da) != _schedule(db):
        raise AssertionError("replay data schedules differ")
    ha, hb = a["history"], b["history"]
    history_comparison = _verified_science(ha, hb, epochs)
    pa = load_checkpoint(a["checkpoint_path"], configuration=a["configuration"], dataset=da)
    pb = load_checkpoint(b["checkpoint_path"], configuration=b["configuration"], dataset=db)
    if pa.model != pb.model or pa.state != pb.state or not _same(pa.adaptation, pb.adaptation):
        raise AssertionError("final executable, optimizer arrays, or RNG differ")
    matched = ["data orders", "per-update family eligibility and commitment counts", "sampled support and functional replays",
               "final executable", "all moment mantissas and exponents", "RNG"]
    if not history_comparison["count_ce_rounding"] and not history_comparison["additional_representation_fields"]:
        matched.append("quarter and epoch metrics")
    return {
        "reference_tag": "step122-research", "configuration": b["configuration"], "dataset": _schedule(db),
        "epochs": len(hb), "updates": b["updates"], "examples": b["examples"], "matched": matched,
        "history_comparison": history_comparison,
        "executable_sha256": sha256(json.dumps(model_to_payload(pb.model), sort_keys=True).encode()).hexdigest(),
        "reference_training_cpu_seconds": a["training_cpu_seconds"],
        "optimized_training_cpu_seconds": b["training_cpu_seconds"],
        "reference_training_wall_seconds": a["training_wall_seconds"],
        "optimized_training_wall_seconds": b["training_wall_seconds"],
        "reference_worker_rss_kib": a["worker_peak_rss_kib"], "optimized_worker_rss_kib": b["worker_peak_rss_kib"],
        "reference_training_cpu_by_stage": [e["training_cpu_by_stage"] for e in ha],
        "optimized_training_cpu_by_stage": [e["training_cpu_by_stage"] for e in hb],
        "validation": hb[-1]["validation"],
    }


def verify_decisions(old, new, replay):
    def load(path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)

    traces = load(old), load(new)
    for trace in traces:
        if _schedule(trace["dataset"]) != replay["dataset"] or trace["configuration"] != replay["configuration"]:
            raise AssertionError("decision trace configuration or data order differs from replay")
    a, b = (trace["decision_sha256_by_update"] for trace in traces)
    updates = replay["updates"]
    if len(a) != updates or a != b:
        raise AssertionError("entry-level eligibility and commitment fingerprints differ")
    return {"matched_updates": updates, "sha256_of_ordered_update_digests": sha256("".join(a).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--reference-decisions", type=Path)
    parser.add_argument("--optimized-decisions", type=Path)
    parser.add_argument("--epochs", choices=(5, 15), type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.reference_decisions) != bool(args.optimized_decisions):
        parser.error("supply both decision traces for entry-level verification")
    result = verify(args.reference, args.optimized, args.epochs)
    if args.reference_decisions:
        result["decision_fingerprints"] = verify_decisions(args.reference_decisions, args.optimized_decisions, result)
    write_report(args.output, result)
    print(f"Verified {result['epochs']} epochs, {result['updates']} updates, and exact final state. "
          f"Training CPU {result['reference_training_cpu_seconds']:.2f} s → "
          f"{result['optimized_training_cpu_seconds']:.2f} s.")


if __name__ == "__main__":
    main()
