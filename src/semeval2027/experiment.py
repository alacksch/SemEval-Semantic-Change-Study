"""Development evaluation and reproducible configuration sweep."""

from __future__ import annotations

from collections import defaultdict

from .metrics import bcubed, transition_scores, spearman


def evaluate_assignments(usages, gold, predictions):
    if {u.key for u in usages} != set(gold) or set(gold) != set(predictions):
        raise ValueError("Usage, gold and predicted IDs must match exactly")
    per_word = {}
    for word in sorted({u.word for u in usages}):
        keys = [u.key for u in usages if u.word == word]
        per_word[word] = bcubed({k: gold[k] for k in keys}, {k: predictions[k] for k in keys})
    return {"per_word": per_word, "macro": {m: sum(r[m] for r in per_word.values()) / len(per_word) for m in ("precision", "recall", "f1")}}


def evaluate_dynamics(usages, gold, predictions, fractional=True):
    pred = transition_scores(usages, predictions, fractional=fractional)
    gold_scores = transition_scores(usages, gold, fractional=fractional)
    p = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in pred}
    g = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in gold_scores}
    keys = sorted(set(p) & set(g))
    rho = spearman([p[k] for k in keys], [g[k] for k in keys]) if len(keys) >= 2 else None
    return {"spearman": rho, "n_transitions": len(keys), "predicted": pred, "gold": gold_scores}


def sweep_dev(usages, gold, modes=("word", "char", "word_char"), thresholds=(0.35, 0.45, 0.55, 0.65, 0.75), margins=(0.0, 0.04, 0.08)):
    """Tune only unsupervised clustering parameters using the permitted dev labels."""
    from .clustering import cluster_usages
    results = []
    for mode in modes:
        for threshold in thresholds:
            for margin in margins:
                predictions = cluster_usages(usages, mode, threshold, margin)
                wsi = evaluate_assignments(usages, gold, predictions)
                dynamics = evaluate_dynamics(usages, gold, predictions)
                results.append({"mode": mode, "distance_threshold": threshold, "multi_margin": margin,
                                "macro_bcubed_f1": wsi["macro"]["f1"], "spearman": dynamics["spearman"],
                                "n_transitions": dynamics["n_transitions"], "per_word": wsi["per_word"]})
    return sorted(results, key=lambda r: (r["macro_bcubed_f1"], -1.0 if r["spearman"] is None else r["spearman"]), reverse=True)
