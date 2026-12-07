"""Independent probability-only directional-channel experiment, version 1.

EXPERIMENTAL: generated development fixtures are not adoption evidence. This
module does not change the default v0 detector or frozen benchmark protocol.
The already inspected Car pilot is development-contaminated for any future v1
use; neither it nor its per-row artifacts informed these frozen settings.

Derivation (not copied from Cleanlab or another implementation): let z be a
latent class, y its observed label, and T[a,b] = P(y=b | z=a). Under class-
conditional noise, p = P(y | x) = r T for latent posterior r = P(z | x).
High-margin probability argmax groups approximate pure latent-class anchors;
observed anchor-label counts estimate rows of T, shrunk toward identity.
Recover r by constrained least squares on the probability simplex. The error
posterior is 1 - r[y] T[y,y] / (r T)[y]. Multiply it by the raw positive
alternative-minus-given margin g. Thus 0 <= score <= g; class normalization
cannot amplify a small disagreement. Strong systematic rare-class model
errors can still flag correct labels: this is not a false-positive guarantee.

Identifiability requires approximately pure anchors, majority-correct classes,
a stable invertible channel, and approximately calibrated noisy-label scores.
None is provable from (y,p) alone. Genuine class overlap and label corruption
can induce the same (y,p) distribution. In particular, observed-label
calibration does not itself establish a clean-label posterior. No real-error
confirmation or performance improvement is claimed.

Settings below were frozen before generated fixtures. Two folds, assigned
using probability argmax and a fixed RNG only, keep each scored row's observed
label out of its channel estimation. No noise rate/mechanism, original label,
features, planted mask, or benchmark result is accepted. Failed channel
assumptions or numerical reconstruction trigger an explicit raw-margin fallback.
"""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

__all__ = ["ChannelRanking", "FROZEN_SETTINGS", "rank_experimental_channel"]

FROZEN_SETTINGS = MappingProxyType({
    "version": "experimental-directional-channel-v1",
    "calibration_folds": 2,
    "calibration_seed": 1729,
    "anchor_fraction": 0.10,
    "minimum_anchors_per_class": 2,
    "diagonal_pseudocount": 32.0,
    "total_off_diagonal_pseudocount": 1.0,
    "minimum_channel_diagonal_exclusive": 0.5,
    "maximum_condition_number": 10.0,
    "solver_steps": 256,
    "solver_update_tolerance": 1e-8,
    "maximum_reconstruction_l2": 0.05,
})


@dataclass(frozen=True)
class ChannelRanking:
    """Two complete positional queues and explicit conditional-model diagnostics.

    Both queues preserve source order for score ties. ``posterior_error`` is
    NaN when unavailable; fallback scores are raw disagreement, not posteriors.
    ``diagnostics`` never labels statistical assumptions as proven.
    """
    queue: pd.DataFrame
    disagreement_queue: pd.DataFrame
    diagnostics: dict


def _validate(y, probabilities):
    if not isinstance(y, pd.Series) or y.empty or y.isna().any():
        raise ValueError("Observed labels must be a nonempty nonmissing Series.")
    if not isinstance(probabilities, pd.DataFrame) or not probabilities.index.equals(y.index):
        raise ValueError("Probability DataFrame must match observed-label index/order exactly.")
    classes = probabilities.columns
    if (isinstance(classes, pd.MultiIndex) or len(classes) < 2 or
            not classes.is_unique or classes.hasnans):
        raise ValueError("Probability columns must declare at least two unique nonmissing classes.")
    encoded = classes.get_indexer(y)
    if (encoded < 0).any():
        raise ValueError("Every observed label must occur in probability columns.")
    try:
        p = probabilities.to_numpy(dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Probabilities must be numeric.") from exc
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or
            not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Finite probability rows must be in [0,1] and sum to one.")
    return p, encoded, classes


def _simplex(values):
    # KKT: projected coordinate j is max(values[j]-theta, 0), where their sum
    # is one. Sort to identify the positive active set and its common theta.
    ordered = np.sort(values, axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1) - 1
    sizes = np.arange(1, values.shape[1] + 1)
    active = ordered - cumulative / sizes > 0
    last = active.sum(axis=1) - 1
    theta = cumulative[np.arange(len(values)), last] / (last + 1)
    return np.maximum(values - theta[:, None], 0)


def _recover(p, channel):
    latent = _simplex(p)
    step = 1 / np.linalg.norm(channel, ord=2) ** 2
    updates = np.full(len(p), np.inf)
    iterations = 0
    for iterations in range(1, FROZEN_SETTINGS["solver_steps"] + 1):
        gradient = (latent @ channel - p) @ channel.T
        following = _simplex(latent - step * gradient)
        updates = np.max(np.abs(following - latent), axis=1)
        latent = following
        if np.max(updates) <= FROZEN_SETTINGS["solver_update_tolerance"]:
            break
    residuals = np.linalg.norm(latent @ channel - p, axis=1)
    converged = updates <= FROZEN_SETTINGS["solver_update_tolerance"]
    return latent, residuals, converged, iterations


def _channel(p, encoded, predicted, margins, calibration):
    k = p.shape[1]
    counts = np.zeros((k, k), dtype=float)
    anchor_positions = []
    for label in range(k):
        eligible = np.flatnonzero(calibration & (predicted == label))
        if len(eligible) < FROZEN_SETTINGS["minimum_anchors_per_class"]:
            return None, {"fallback_reason": f"insufficient_anchors_for_class_position_{label}",
                          "anchor_positions": anchor_positions}
        size = max(FROZEN_SETTINGS["minimum_anchors_per_class"],
                   int(np.ceil(FROZEN_SETTINGS["anchor_fraction"] * len(eligible))))
        anchors = eligible[np.argsort(-margins[eligible], kind="stable")[:size]]
        anchor_positions.extend(anchors.tolist())
        counts[label] = np.bincount(encoded[anchors], minlength=k)
    diagonal = FROZEN_SETTINGS["diagonal_pseudocount"]
    off = FROZEN_SETTINGS["total_off_diagonal_pseudocount"] / (k - 1)
    pseudocounts = np.full((k, k), off)
    np.fill_diagonal(pseudocounts, diagonal)
    channel = counts + pseudocounts
    channel /= channel.sum(axis=1, keepdims=True)
    condition = float(np.linalg.cond(channel))
    evidence = {"anchor_positions": anchor_positions, "anchor_counts": counts.tolist(),
                "channel": channel.tolist(), "condition_number": condition,
                "fallback_reason": None}
    if (np.diag(channel) <= FROZEN_SETTINGS["minimum_channel_diagonal_exclusive"]).any():
        evidence["fallback_reason"] = "channel_not_strictly_majority_correct"
    elif not np.isfinite(condition) or condition > FROZEN_SETTINGS["maximum_condition_number"]:
        evidence["fallback_reason"] = "channel_ill_conditioned"
    return channel if evidence["fallback_reason"] is None else None, evidence


def rank_experimental_channel(observed_labels: pd.Series, probabilities: pd.DataFrame) -> ChannelRanking:
    """Rank aligned observed labels + OOF scores only, with frozen experimental settings.

    Probability columns are the declared class order. Input indices may repeat;
    returned ``position`` is the authoritative positional identity. No original-
    label truth is supplied or accessed; suggestions are review hypotheses only.
    Use ``disagreement_queue`` to isolate the contribution of channel estimation.
    """
    p, encoded, classes = _validate(observed_labels, probabilities)
    n, k = p.shape
    given = p[np.arange(n), encoded]
    alternatives = p.copy()
    alternatives[np.arange(n), encoded] = -np.inf
    raw_alternative = alternatives.argmax(axis=1)
    gap = np.maximum(0, alternatives[np.arange(n), raw_alternative] - given)
    predicted = p.argmax(axis=1)
    ordered = np.sort(p, axis=1)
    top_margin = ordered[:, -1] - ordered[:, -2]
    folds = np.empty(n, dtype=int)
    for label in range(k):
        positions = np.flatnonzero(predicted == label)
        # Reset per predicted-class group: permuting class columns must not
        # change calibration folds when their probability argmax is unambiguous.
        shuffled = np.random.default_rng(FROZEN_SETTINGS["calibration_seed"]).permutation(positions)
        folds[shuffled] = np.arange(len(shuffled)) % FROZEN_SETTINGS["calibration_folds"]
    scores = gap.copy()
    errors = np.full(n, np.nan)
    suggested = raw_alternative.copy()
    methods = np.full(n, "disagreement_fallback", dtype=object)
    reasons = np.full(n, "", dtype=object)
    channels = []
    for fold in range(FROZEN_SETTINGS["calibration_folds"]):
        scored = np.flatnonzero(folds == fold)
        if not len(scored):
            continue
        channel, evidence = _channel(p, encoded, predicted, top_margin, folds != fold)
        evidence.update(scored_fold=fold, scored_positions=scored.tolist())
        channels.append(evidence)
        if channel is None:
            reasons[scored] = evidence["fallback_reason"]
            continue
        latent, residuals, converged, iterations = _recover(p[scored], channel)
        evidence.update(solver_iterations=iterations, reconstruction_l2=residuals.tolist(),
                        solver_converged=converged.tolist())
        joint = latent * channel[:, encoded[scored]].T
        denominator = joint.sum(axis=1)
        usable = (converged & (residuals <= FROZEN_SETTINGS["maximum_reconstruction_l2"]) &
                  np.isfinite(denominator) & (denominator > 0))
        outside = residuals > FROZEN_SETTINGS["maximum_reconstruction_l2"]
        reasons[scored[~converged]] = "latent_solver_not_converged"
        reasons[scored[converged & outside]] = "probabilities_outside_fitted_channel"
        reasons[scored[converged & ~outside & ~usable]] = "undefined_error_posterior"
        valid = scored[usable]
        given_joint = joint[np.arange(len(scored)), encoded[scored]]
        posterior = np.clip(1 - given_joint[usable] / denominator[usable], 0, 1)
        errors[valid] = posterior
        scores[valid] = posterior * gap[valid]
        methods[valid] = "conditional_channel_posterior_times_gap"
        joint[np.arange(len(scored)), encoded[scored]] = -np.inf
        suggested[valid] = joint[usable].argmax(axis=1)
    base = pd.DataFrame({
        "position": np.arange(n), "source_index": observed_labels.index.to_numpy(),
        "observed_label": observed_labels.to_numpy(),
        "suggested_label": classes.to_numpy()[suggested],
        "given_probability": given, "disagreement_control_score": gap,
        "posterior_error": errors, "review_score": scores,
        "score_method": methods, "fallback_reason": reasons,
    })
    order = np.argsort(-scores, kind="stable")
    control_order = np.argsort(-gap, kind="stable")
    queue = base.iloc[order].reset_index(drop=True).rename_axis("review_rank")
    control = base.iloc[control_order].copy()
    control["review_score"] = control["disagreement_control_score"]
    control["suggested_label"] = classes.to_numpy()[raw_alternative[control_order]]
    control["score_method"] = "raw_positive_disagreement_control"
    control["posterior_error"] = np.nan
    control["fallback_reason"] = ""
    control = control.reset_index(drop=True).rename_axis("review_rank")
    return ChannelRanking(queue, control, {
        "settings": dict(FROZEN_SETTINGS), "scope": "experimental development only; no adoption claim",
        "assumptions": "not identifiable or certified from observed labels and probabilities alone",
        "calibration_fold_ids": folds.tolist(), "channels": channels,
        "fallback_rows": int(np.sum(methods == "disagreement_fallback")),
        "channel_rows": int(np.sum(methods != "disagreement_fallback")),
        "uncertainty_bound": "0 <= review_score <= raw positive alternative-minus-given margin",
        "contaminated_benchmark_cell": "previously inspected Car pilot is development evidence if used again",
    })
