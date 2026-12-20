"""Assess threshold-selection sensitivity without adding labeled data.

The experiment uses cached per-usage XL-LEXEME cosine scores. It compares
ordinary grouped threshold fitting with a nested policy that uses inner
word-held-out predictions to decide whether to use cosine thresholding or
fall back to the all-positive baseline. Leave-one-word-out and leave-two-
words-out outer folds are both reported.
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from semeval2027.data import load_usages
from semeval2027.task2 import load_task2_data, positive_f1


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    _, gold = load_task2_data(root / "dev.zip", "SV")
    keys = np.asarray([f"{usage.word}\t{usage.sentence_id}" for usage in usages])
    with np.load(root / "outputs/cache/task2_xl_lexeme_scores.npz") as data:
        cache_keys, scores = data["keys"], data["scores"].astype(float)
    if not np.array_equal(keys, cache_keys):
        raise ValueError("XL score cache does not match current dev usage order")

    words = sorted({usage.word for usage in usages})
    y = np.asarray([gold[usage.key] for usage in usages], dtype=np.int8)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)
    candidates = np.linspace(-0.1, 0.95, 43)

    def word_f1(word: str, threshold: float | None) -> float:
        idx = by_word[word]
        prediction = np.ones(len(idx), dtype=np.int8) if threshold is None else scores[idx] >= threshold
        return positive_f1(y[idx], prediction)

    def fit_threshold(train_words: list[str]) -> float:
        return float(max(candidates, key=lambda threshold: np.mean([
            word_f1(word, float(threshold)) for word in train_words
        ])))

    def inner_gain(train_words: list[str]) -> tuple[float, float, float]:
        """Nested LOO estimate of thresholding gain using train words only."""
        inner_predictions = {}
        for inner_held in train_words:
            inner_train = [word for word in train_words if word != inner_held]
            inner_threshold = fit_threshold(inner_train)
            inner_predictions[inner_held] = word_f1(inner_held, inner_threshold)
        threshold_macro = float(np.mean(list(inner_predictions.values())))
        baseline_macro = float(np.mean([word_f1(word, None) for word in train_words]))
        return threshold_macro - baseline_macro, threshold_macro, baseline_macro

    baseline = {word: word_f1(word, None) for word in words}
    one_word = {"ordinary_threshold": {}, "nested_fallback": {}, "folds": []}
    for held_out in words:
        train_words = [word for word in words if word != held_out]
        threshold = fit_threshold(train_words)
        ordinary = word_f1(held_out, threshold)
        gain, inner_score, inner_baseline = inner_gain(train_words)
        use_threshold = gain > 0.0
        nested = word_f1(held_out, threshold if use_threshold else None)
        one_word["ordinary_threshold"][held_out] = ordinary
        one_word["nested_fallback"][held_out] = nested
        one_word["folds"].append({
            "held_out_word": held_out,
            "outer_training_words": train_words,
            "threshold": threshold,
            "inner_threshold_macro_f1": inner_score,
            "inner_all_positive_macro_f1": inner_baseline,
            "inner_paired_gain": gain,
            "policy": "threshold" if use_threshold else "all_positive",
            "ordinary_held_out_f1": ordinary,
            "nested_held_out_f1": nested,
        })

    pair_predictions = {"ordinary_threshold": defaultdict(list), "nested_fallback": defaultdict(list)}
    pair_folds = []
    for held_pair in combinations(words, 2):
        train_words = [word for word in words if word not in held_pair]
        threshold = fit_threshold(train_words)
        gain, inner_score, inner_baseline = inner_gain(train_words)
        use_threshold = gain > 0.0
        for held_out in held_pair:
            pair_predictions["ordinary_threshold"][held_out].append(word_f1(held_out, threshold))
            pair_predictions["nested_fallback"][held_out].append(
                word_f1(held_out, threshold if use_threshold else None)
            )
        pair_folds.append({
            "held_out_words": list(held_pair),
            "outer_training_words": train_words,
            "threshold": threshold,
            "inner_threshold_macro_f1": inner_score,
            "inner_all_positive_macro_f1": inner_baseline,
            "inner_paired_gain": gain,
            "policy": "threshold" if use_threshold else "all_positive",
            "held_out_f1": {word: word_f1(word, threshold if use_threshold else None)
                            for word in held_pair},
        })

    pair_results = {
        name: {word: float(np.mean(pair_predictions[name][word])) for word in words}
        for name in pair_predictions
    }

    rng = np.random.default_rng(20261219)
    draws = rng.integers(0, len(words), size=(20000, len(words)))

    def summarize(per_word: dict[str, float]) -> dict:
        values = np.asarray([per_word[word] for word in words])
        return {
            "macro_f1": float(values.mean()),
            "word_bootstrap_95ci": [float(x) for x in np.quantile(values[draws].mean(axis=1), [0.025, 0.975])],
            "per_word_f1": per_word,
        }

    def paired_delta(candidate: dict[str, float], reference: dict[str, float]) -> dict:
        delta = np.asarray([candidate[word] - reference[word] for word in words])
        return {
            "mean_gain": float(delta.mean()),
            "word_bootstrap_95ci": [float(x) for x in np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])],
        }

    output = {
        "task": "Task 2; Swedish development; XL-LEXEME cached cosine scores",
        "validation": "Target-word grouped CV. Leave-one-word-out outer folds use nine training words. Leave-two-words-out evaluates all 45 held-out pairs; each word's score is averaged over the nine pairs containing it.",
        "threshold_grid": [float(x) for x in candidates],
        "nested_policy": "Within each outer training set, perform inner leave-one-word-out threshold selection. Use the fitted cosine threshold on the outer test word(s) only if inner OOF macro F1 exceeds inner all-positive macro F1; otherwise predict positive for every usage.",
        "all_positive": summarize(baseline),
        "leave_one_word_out": {
            "ordinary_threshold": summarize(one_word["ordinary_threshold"]),
            "nested_fallback": summarize(one_word["nested_fallback"]),
            "ordinary_gain_vs_all_positive": paired_delta(one_word["ordinary_threshold"], baseline),
            "nested_gain_vs_all_positive": paired_delta(one_word["nested_fallback"], baseline),
            "nested_minus_ordinary": paired_delta(one_word["nested_fallback"], one_word["ordinary_threshold"]),
            "folds": one_word["folds"],
        },
        "leave_two_words_out": {
            "ordinary_threshold": summarize(pair_results["ordinary_threshold"]),
            "nested_fallback": summarize(pair_results["nested_fallback"]),
            "ordinary_gain_vs_all_positive": paired_delta(pair_results["ordinary_threshold"], baseline),
            "nested_gain_vs_all_positive": paired_delta(pair_results["nested_fallback"], baseline),
            "nested_minus_ordinary": paired_delta(pair_results["nested_fallback"], pair_results["ordinary_threshold"]),
            "folds": pair_folds,
        },
        "caveat": "All model scores and policy ideas use the same ten labeled words. Leave-two-out is a sensitivity analysis, not independent replication; word-bootstrap intervals are coarse with ten words. No official scorer parity is claimed.",
    }
    path = root / "outputs/metrics/task2_nested_threshold_robustness.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        protocol: {key: value for key, value in output[protocol].items() if key != "folds"}
        for protocol in ("leave_one_word_out", "leave_two_words_out")
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
