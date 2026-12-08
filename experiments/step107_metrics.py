"""Read-only per-bank diagnostics on a frozen finite-intervention trace."""

import numpy as np

from lrp.credit106 import dense_backward


def _absolute_edges(bank, outgoing):
    identity = ((bank.u0 == 0) & (bank.u1 == 1)).astype(np.float64)
    negation = ((bank.u0 == 1) & (bank.u1 == 0)).astype(np.float64)
    left = np.abs(bank.d0) * outgoing
    right = np.abs(bank.d1) * outgoing
    return np.where(bank.inputs, right @ identity + left @ negation,
                    left @ identity + right @ negation)


def _representations(outputs):
    p = outputs.mean(axis=0)
    active = (p > 0) & (p < 1)
    varied = p[active]
    entropy = -(varied * np.log2(varied) + (1 - varied) * np.log2(1 - varied)).sum()
    return {
        "distinct": len(np.unique(outputs, axis=0)),
        "constant": int((~active).sum()),
        "mean_bit_entropy": float(entropy / outputs.shape[1]),
    }


def stage_metrics(trainer, update):
    """Describe sensitivity, mass, cancellation, fit and pressure separately."""
    effective = getattr(update.forward, "effective_banks", tuple(b.outputs for b in update.forward.banks))
    rows = []
    for trace, effective_outputs, fit, mass, proposal in zip(
        update.forward.banks, effective, update.fitting[:-1], update.masses,
        update.dense_results, strict=True,
    ):
        unit = np.ones_like(fit, dtype=np.int32)
        signed, sensitivities = dense_backward(trace, unit)
        aggregated, _ = dense_backward(trace, fit)
        absolute = _absolute_edges(trace, np.abs(fit).astype(np.float64))
        zero = _absolute_edges(trace, (fit == 0).astype(np.float64))
        no_support = _absolute_edges(trace, (mass == 0).astype(np.float64))
        total = absolute.sum().item()
        edges = len(fit) * trace.inputs.shape[1] * trace.outputs.shape[1]
        row = {
            "absolute_sensitivity_mean": sensitivities.sum().item() / edges,
            "signed_sensitivity_mean": signed.sum().item() / edges,
            "mean_sensitive_consumers_per_source": sensitivities.mean().item(),
            "sensitivity_boundary_rows": np.mean((trace.d0 != 0) | (trace.d1 != 0)).item(),
            "directed_edges_with_zero_consumer_fit": round(zero.sum().item()),
            "directed_edges_without_consumer_merge_mass": round(no_support.sum().item()),
            "fitted_nonzero_fraction": np.count_nonzero(fit) / fit.size,
            "fitted_mean_absolute": np.abs(fit).mean().item() / trainer.scale,
            "fitted_mean_signed": fit.mean().item() / trainer.scale,
            "mean_merge_mass": mass.mean().item(), "max_merge_mass": mass.max(initial=0).item(),
            "absolute_outgoing_before_cancellation": total / trainer.scale,
            "outgoing_signed_cancellation_fraction": max(0.0, 1 - np.abs(aggregated).sum().item() / total) if total else 0.0,
            "cancelling_sources": int(np.count_nonzero((absolute > 0) & (aggregated == 0))),
            "mixer": proposal.metrics["mixer"],
            "local_proposal_marginals": proposal.metrics["marginal_evaluations"],
            "raw_representation": _representations(trace.outputs),
            "effective_representation": _representations(effective_outputs),
        }
        rows.append(row)
    return {"deep_stages": rows}
