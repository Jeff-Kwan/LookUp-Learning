"""Graded supervision and adaptation from a single frozen forward trace."""

from time import process_time

from .credit105 import propagate_graded
from .graded_credit import AGREEMENT_SCALE, weighted_entry_evidence
from .objectives import _required_margin, classification_scores
from .objectives105 import direct_supervision
from .program import forward


def train_graded_batch(
    model, state, packed_inputs, labels, *, threshold, objective, margin,
    credit_merge, instruction_update, propagate_inputs,
):
    """Score, backpropagate, and propose one simultaneous graded update."""
    from .adaptation105 import AdaptationMetrics, propose_dense_update
    from .training import BatchUpdate

    if state.program.has_trainable_routes:
        raise ValueError("the graded dense study uses fixed operand indices")
    mode = {"full-normalized": "full", "bounded-normalized": "bounded"}[credit_merge]
    conditional = instruction_update == "conditional" or instruction_update.endswith("-conditional")
    adaptation = "independent" if instruction_update == "conditional" else instruction_update.removesuffix("-conditional")
    if margin is None:
        margin = _required_margin("multiclass", None, model.votes_per_class)
    size = len(labels)
    program = state.program
    cache = {}
    start = process_time()
    trace = forward(program, packed_inputs, size, aggregation_cache=cache)
    after_forward = process_time()
    class_scores = classification_scores(model, trace, size)
    after_scores = process_time()
    direct, supervision = direct_supervision(
        model, trace, labels, size, objective=objective, margin=margin, scores=class_scores,
    )
    after_direct = process_time()
    credit = propagate_graded(
        program, trace, direct, supervision, size, mode=mode, aggregation_cache=cache,
        propagate_inputs=propagate_inputs,
    )
    after_backward = process_time()
    evidence = weighted_entry_evidence(
        program, trace, credit.weights, program.trainable_signals, size, aggregation_cache=cache,
    )
    after_evidence = process_time()
    profile = AdaptationMetrics()
    proposal = propose_dense_update(
        state, trace, evidence, size, threshold * AGREEMENT_SCALE, weights=credit.weights,
        mode=adaptation, conditional=conditional, profile=profile, aggregation_cache=cache,
    )
    finished = process_time()
    timing = {
        "forward": after_forward - start,
        "class_scores": after_scores - after_forward,
        "direct_graded_credit": after_direct - after_scores,
        "backward_graded": after_backward - after_direct,
        "entry_evidence": after_evidence - after_backward,
        "optimizer": finished - after_evidence,
        "candidate_selection": profile.selection_cpu_seconds,
        "local_marginal_reevaluation": profile.reconsideration_cpu_seconds,
        "conditional_activation_fitting": profile.conditional_cpu_seconds,
    }
    return BatchUpdate(
        proposal, trace, evidence if not conditional else profile.evidence, credit.preferences, timing, cache,
        fitting_weights=credit.weights, adaptation_profile=profile,
    )
