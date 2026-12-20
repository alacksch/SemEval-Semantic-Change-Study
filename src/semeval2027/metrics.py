"""BCubed, temporal sense distributions, JSD and ranking metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr


def bcubed(gold: Mapping[str, set[str]], predicted: Mapping[str, set[str]]) -> dict[str, float]:
    """Extended BCubed for overlapping categories/clusters (Amigó et al., 2009).

    This is the extended, overlapping form, not the single-label shortcut. Its
    exact match is 1.0 and each item must have at least one gold/predicted label.
    """
    if set(gold) != set(predicted):
        raise ValueError("Gold and prediction item identifiers differ")
    if not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if any(not v for v in gold.values()) or any(not v for v in predicted.values()):
        raise ValueError("Every item must have at least one gold and predicted label")
    items = list(gold)

    def memberships(assignments):
        labels = {label: i for i, label in enumerate(sorted(set().union(*assignments)))}
        rows, cols = [], []
        for row, assigned in enumerate(assignments):
            rows.extend([row] * len(assigned))
            cols.extend(labels[label] for label in assigned)
        return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                          shape=(len(assignments), len(labels)), dtype=np.int32)

    gold_matrix = memberships([gold[x] for x in items])
    pred_matrix = memberships([predicted[x] for x in items])
    gold_shared = (gold_matrix @ gold_matrix.T).toarray()
    pred_shared = (pred_matrix @ pred_matrix.T).toarray()
    shared = np.minimum(gold_shared, pred_shared)

    # Extended BCubed's multiplicity precision/recall. A sparse membership
    # matrix gives the exact shared-label counts; vectorized reductions avoid
    # repeatedly scanning every pair in Python for every development sweep.
    pred_neighbors = pred_shared > 0
    gold_neighbors = gold_shared > 0
    p_fraction = np.divide(shared, pred_shared, out=np.zeros_like(shared, dtype=float), where=pred_neighbors)
    r_fraction = np.divide(shared, gold_shared, out=np.zeros_like(shared, dtype=float), where=gold_neighbors)
    p_vals = p_fraction.sum(axis=1) / pred_neighbors.sum(axis=1)
    r_vals = r_fraction.sum(axis=1) / gold_neighbors.sum(axis=1)
    precision, recall = float(np.mean(p_vals)), float(np.mean(r_vals))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def sense_distributions(rows, assignments: Mapping[tuple[str, str], set[str]], fractional: bool = True):
    """Return per-word, per-period sense probabilities; period_label only."""
    counts: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for usage in rows:
        labels = assignments[usage.key]
        if not labels:
            raise ValueError(f"No predicted sense for {usage.key}")
        contribution = 1.0 / len(labels) if fractional else 1.0
        for label in labels:
            counts[usage.word][usage.period_label][label] += contribution
    distributions = {}
    for word, periods in counts.items():
        distributions[word] = {}
        for period, values in periods.items():
            total = sum(values.values())
            distributions[word][period] = {sense: count / total for sense, count in values.items()}
    return distributions


def jsd(p: Mapping[str, float], q: Mapping[str, float], base: float = 2.0) -> float:
    """Jensen-Shannon divergence over arbitrary sparse distributions."""
    senses = set(p) | set(q)
    if not senses:
        raise ValueError("Distributions must not both be empty")
    pv = np.array([p.get(s, 0.0) for s in senses], dtype=float)
    qv = np.array([q.get(s, 0.0) for s in senses], dtype=float)
    if np.any(pv < 0) or np.any(qv < 0) or not math.isclose(pv.sum(), 1, abs_tol=1e-8) or not math.isclose(qv.sum(), 1, abs_tol=1e-8):
        raise ValueError("Inputs must be nonnegative probability distributions summing to one")
    m = (pv + qv) / 2
    def kl(a):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / m[mask])))
    value = 0.5 * (kl(pv) + kl(qv)) / math.log(base)
    return float(value)


def transition_scores(rows, assignments, fractional: bool = True):
    distributions = sense_distributions(rows, assignments, fractional=fractional)
    output = []
    from .data import ordered_periods
    for word, periods in ordered_periods(rows).items():
        for earlier, later in zip(periods, periods[1:]):
            output.append({"word": word, "period_from": earlier, "period_to": later,
                           "score": jsd(distributions[word][earlier], distributions[word][later])})
    return output


def spearman(predicted: Sequence[float], gold: Sequence[float]) -> float | None:
    if len(predicted) != len(gold) or len(predicted) < 2:
        raise ValueError("Spearman requires equal-length vectors with at least two transitions")
    result = spearmanr(predicted, gold)
    return None if np.isnan(result.statistic) else float(result.statistic)
