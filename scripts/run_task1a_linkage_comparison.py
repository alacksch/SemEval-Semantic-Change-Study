"""Grouped-CV comparison of three agglomerative linkages for Task 1a."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from semeval2027.clustering import load_or_extract_xl_lexeme_targets
from semeval2027.data import load_gold, load_usages
from semeval2027.metrics import bcubed


LINKAGES = ("average", "complete", "single")
THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
MARGINS = (0.0, 0.08)


def cluster_one_word(usages, vectors, linkage, threshold, margin):
    if len(usages) == 1:
        return {usages[0].key: {"1"}}
    x = normalize(np.asarray(vectors, dtype=np.float64))
    distances = np.maximum(1.0 - cosine_similarity(x), 0.0)
    np.fill_diagonal(distances, 0.0)
    labels = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage=linkage,
        distance_threshold=threshold,
    ).fit_predict(distances) + 1
    result = {u.key: {str(label)} for u, label in zip(usages, labels)}
    if margin > 0 and len(set(labels)) > 1:
        centers = normalize(np.vstack([x[labels == label].mean(axis=0) for label in sorted(set(labels))]))
        similarities = cosine_similarity(x, centers)
        for i, u in enumerate(usages):
            best = similarities[i].max()
            result[u.key] = {
                str(j + 1) for j, score in enumerate(similarities[i])
                if best - score <= margin
            } or result[u.key]
    return result


def paired_ci(scores, baseline, words, seed=31, reps=10000):
    delta = np.asarray([scores[w] - baseline[w] for w in words], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(words), size=(reps, len(words)))
    values = delta[draws].mean(axis=1)
    return float(delta.mean()), [float(x) for x in np.quantile(values, [0.025, 0.975])]


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    gold = load_gold(root / "dev.zip", member="SV/subtask1.jsonl")
    vectors = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model)
    words = sorted({u.word for u in usages})
    indices = defaultdict(list)
    for i, usage in enumerate(usages):
        indices[usage.word].append(i)
    configs = [(linkage, threshold, margin) for linkage in LINKAGES
               for threshold in THRESHOLDS for margin in MARGINS]
    scores, per_config_word = {}, {}
    for linkage, threshold, margin in configs:
        config = (linkage, threshold, margin)
        pred = {}
        for word in words:
            idx = indices[word]
            pred.update(cluster_one_word(
                [usages[i] for i in idx], vectors[idx], linkage, threshold, margin,
            ))
        per_config_word[config] = {
            word: bcubed(
                {u.key: gold[u.key] for u in usages if u.word == word},
                {u.key: pred[u.key] for u in usages if u.word == word},
            )["f1"] for word in words
        }

    oof, selected = {}, {}
    for heldout in words:
        train = [w for w in words if w != heldout]
        best = max(configs, key=lambda c: (
            float(np.mean([per_config_word[c][w] for w in train])),
            -abs(c[1] - 0.375),
            -c[2],
        ))
        selected[heldout] = {"linkage": best[0], "threshold": best[1], "margin": best[2]}
        oof[heldout] = per_config_word[best][heldout]

    one_cluster = {
        w: bcubed(
            {u.key: gold[u.key] for u in usages if u.word == w},
            {u.key: {"one"} for u in usages if u.word == w},
        )["f1"] for w in words
    }
    rng = np.random.default_rng(32)
    vals = np.asarray([oof[w] for w in words])
    sampled = vals[rng.integers(0, len(words), size=(10000, len(words)))].mean(axis=1)
    delta, delta_ci = paired_ci(oof, one_cluster, words)
    result = {
        "dataset": "Swedish dev; outer target-word-held-out validation",
        "metric": "Macro per-word extended BCubed F1",
        "candidate_linkages": LINKAGES,
        "candidate_thresholds": THRESHOLDS,
        "candidate_margins": MARGINS,
        "selection": "Each fold chooses the linkage/threshold/margin maximizing training-word macro BCubed; ties prefer threshold nearest 0.375, then lower overlap margin.",
        "oof_macro_bcubed_f1": float(np.mean(vals)),
        "oof_word_bootstrap_95ci": [float(x) for x in np.quantile(sampled, [0.025, 0.975])],
        "per_word_oof_f1": oof,
        "selected_config_by_heldout_word": selected,
        "one_cluster_macro_f1": float(np.mean(list(one_cluster.values()))),
        "paired_gain_over_one_cluster": delta,
        "paired_gain_over_one_cluster_word_bootstrap_95ci": delta_ci,
        "original_xl_oof_macro_f1": 0.8218520915858111,
        "wide_grid_xl_oof_macro_f1": 0.7808700278258733,
        "caveat": "This new family was compared on the same ten words after earlier model exploration; this is exploratory sensitivity, not independent confirmation.",
    }
    out = root / "outputs/metrics/task1a_linkage_comparison.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
