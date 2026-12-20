"""Exploratory nested-by-word score blend for XL-LEXEME and Scandi Gemma."""

from __future__ import annotations

import json
from collections import defaultdict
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
        xl_keys, xl_scores = data["keys"], data["scores"].astype(float)
    with np.load(root / "outputs/cache/task2_scandi_embeddinggemma_scores.npz") as data:
        gemma_keys, gemma_scores = data["keys"], data["scores"].astype(float)
    if not np.array_equal(keys, xl_keys) or not np.array_equal(keys, gemma_keys):
        raise ValueError("Cached score keys/order do not match dev usage order")

    words = sorted({usage.word for usage in usages})
    y = np.asarray([gold[usage.key] for usage in usages], dtype=np.int8)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)

    weights = [0.0, 0.25, 0.5, 0.75, 1.0]  # XL-LEXEME share; remaining share is Gemma.

    def standardize(scores: np.ndarray, train_words: list[str]) -> np.ndarray:
        word_means = [float(np.mean(scores[by_word[word]])) for word in train_words]
        mean = float(np.mean(word_means))
        variance = float(np.mean([
            np.mean((scores[by_word[word]] - mean) ** 2) for word in train_words
        ]))
        return (scores - mean) / max(float(np.sqrt(variance)), 1e-8)

    predictions = {weight: {} for weight in weights}
    selected = {weight: {} for weight in weights}
    fold_data = {weight: [] for weight in weights}
    joint_oof: dict[str, float] = {}
    joint_choice: dict[str, dict] = {}
    for held_out in words:
        train_words = [word for word in words if word != held_out]
        xl_z = standardize(xl_scores, train_words)
        gemma_z = standardize(gemma_scores, train_words)
        train_indices = np.concatenate([by_word[word] for word in train_words])
        fold_candidates = {}
        for weight in weights:
            mixed = weight * xl_z + (1.0 - weight) * gemma_z
            thresholds = np.unique(np.concatenate([
                np.quantile(mixed[train_indices], np.linspace(0.0, 1.0, 101)),
                np.asarray([mixed[train_indices].min() - 1.0, mixed[train_indices].max() + 1.0]),
            ]))

            def train_macro(threshold: float) -> float:
                return float(np.mean([
                    positive_f1(y[by_word[word]], mixed[by_word[word]] >= threshold)
                    for word in train_words
                ]))

            threshold = max(thresholds, key=lambda value: train_macro(float(value)))
            train_score = train_macro(float(threshold))
            held_f1 = positive_f1(y[by_word[held_out]], mixed[by_word[held_out]] >= threshold)
            predictions[weight][held_out] = held_f1
            selected[weight][held_out] = float(threshold)
            fold_candidates[weight] = (train_score, float(threshold), held_f1)

        chosen_weight = max(weights, key=lambda weight: fold_candidates[weight][0])
        train_score, threshold, held_f1 = fold_candidates[chosen_weight]
        joint_oof[held_out] = held_f1
        joint_choice[held_out] = {"xl_weight": chosen_weight, "threshold": threshold,
                                  "training_macro_f1": train_score, "held_out_f1": held_f1}
        for weight in weights:
            fold_data[weight].append({"held_out_word": held_out,
                                      "threshold": selected[weight][held_out],
                                      "held_out_f1": predictions[weight][held_out]})

    baseline = {
        word: positive_f1(y[by_word[word]], np.ones(len(by_word[word]), dtype=np.int8))
        for word in words
    }
    rng = np.random.default_rng(20261220)
    draws = rng.integers(0, len(words), size=(10000, len(words)))

    def summary(per_word: dict[str, float]) -> dict:
        values = np.asarray([per_word[word] for word in words])
        delta = values - np.asarray([baseline[word] for word in words])
        return {
            "macro_f1": float(values.mean()),
            "macro_f1_word_bootstrap_95ci": [float(x) for x in np.quantile(values[draws].mean(axis=1), [0.025, 0.975])],
            "gain_vs_all_positive": float(delta.mean()),
            "gain_vs_all_positive_95ci": [float(x) for x in np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])],
            "per_word_f1": per_word,
        }

    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "validation": "Outer leave-one-target-word-out. Score means/scales, weights, and thresholds use the other nine words only.",
        "method": "For each model, standardize cosine scores using equal target-word weighting over training words; mix z-scores by XL weight, then select threshold and weight by training-word macro F1.",
        "weights_tested": weights,
        "all_positive_macro_f1": float(np.mean(list(baseline.values()))),
        "fixed_weight_results": {str(weight): summary(predictions[weight]) for weight in weights},
        "fold_selected_ensemble": summary(joint_oof),
        "fold_selected_weights": joint_choice,
        "caveat": "Exploratory: the ensemble was motivated by inspecting complementarity across the same ten held-out words. Weight selection adds flexibility on only nine training words per fold; this is not an independent confirmation or leaderboard estimate.",
    }
    path = root / "outputs/metrics/task2_score_ensemble.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "all_positive_macro_f1": result["all_positive_macro_f1"],
        "fixed_weight_macro_f1": {weight: row["macro_f1"] for weight, row in result["fixed_weight_results"].items()},
        "fold_selected_ensemble": result["fold_selected_ensemble"],
        "fold_selected_weights": joint_choice,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
