"""Compare raw cosine thresholding with within-word percentile calibration.

Outer leave-one-word-out CV: each fold selects the cosine threshold or
percentile cutoff using only the other target words' labels. The held-out
word's usage-score distribution is used unlabeled to calculate its percentiles.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from semeval2027.clustering import encode_xl_lexeme_texts, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_usages
from semeval2027.task2 import cosine_scores, load_task2_data, positive_f1


def macro_f1(y, scores_by_word, selected_words, cutoff, use_percentiles):
    return float(np.mean([
        positive_f1(
            y[scores_by_word[word]["indices"]],
            (scores_by_word[word]["percentiles"] if use_percentiles
             else scores_by_word[word]["cosines"]) >= cutoff,
        )
        for word in selected_words
    ]))


def word_bootstrap_delta(per_word, baseline, words, seed=88, replicates=10000):
    deltas = np.asarray([per_word[word] - baseline[word] for word in words], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(words), size=(replicates, len(words)))
    means = deltas[draws].mean(axis=1)
    return float(deltas.mean()), [float(x) for x in np.quantile(means, [0.025, 0.975])]


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    revision = os.environ.get("SEMEVAL_MODEL_REVISION") or None
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    labels = np.asarray([gold[usage.key] for usage in usages], dtype=np.int8)

    contexts = load_or_extract_xl_lexeme_targets(
        usages, root / "outputs/cache/embeddings", model, revision=revision
    )
    glosses = encode_xl_lexeme_texts(
        [f"<t>{word}</t> {definitions[word]}" for word in words],
        model_name=model,
        revision=revision,
    )
    gloss_index = {word: i for i, word in enumerate(words)}
    repeated_glosses = np.vstack([glosses[gloss_index[usage.word]] for usage in usages])
    cosine = cosine_scores(contexts, repeated_glosses, usages)

    indices = defaultdict(list)
    for i, usage in enumerate(usages):
        indices[usage.word].append(i)
    scores = {}
    for word in words:
        idx = np.asarray(indices[word], dtype=int)
        # This transform is label-free and uses only the word's usage scores.
        percentiles = rankdata(cosine[idx], method="average") / len(idx)
        scores[word] = {"indices": idx, "cosines": cosine[idx], "percentiles": percentiles}

    raw_candidates = np.linspace(-0.1, 0.95, 43)
    percentile_candidates = np.arange(0.05, 1.0, 0.05)
    raw_oof, percentile_oof, baselines = {}, {}, {}
    raw_cutoffs, percentile_cutoffs = {}, {}
    folds = []

    for held_out in words:
        train_words = [word for word in words if word != held_out]
        raw_cutoff = max(
            raw_candidates,
            key=lambda value: macro_f1(labels, scores, train_words, value, False),
        )
        percentile_cutoff = max(
            percentile_candidates,
            key=lambda value: macro_f1(labels, scores, train_words, value, True),
        )
        held_indices = scores[held_out]["indices"]
        raw_oof[held_out] = positive_f1(
            labels[held_indices], scores[held_out]["cosines"] >= raw_cutoff
        )
        percentile_oof[held_out] = positive_f1(
            labels[held_indices], scores[held_out]["percentiles"] >= percentile_cutoff
        )
        baselines[held_out] = positive_f1(
            labels[held_indices], np.ones(len(held_indices), dtype=np.int8)
        )
        raw_cutoffs[held_out] = float(raw_cutoff)
        percentile_cutoffs[held_out] = float(percentile_cutoff)
        folds.append({
            "held_out_word": held_out,
            "training_words": train_words,
            "raw_cosine_cutoff": float(raw_cutoff),
            "percentile_cutoff": float(percentile_cutoff),
            "raw_cosine_held_out_f1": raw_oof[held_out],
            "percentile_held_out_f1": percentile_oof[held_out],
            "all_positive_held_out_f1": baselines[held_out],
        })

    raw_delta, raw_ci = word_bootstrap_delta(raw_oof, baselines, words)
    percentile_delta, percentile_ci = word_bootstrap_delta(percentile_oof, baselines, words)
    raw_macro = float(np.mean(list(raw_oof.values())))
    percentile_macro = float(np.mean(list(percentile_oof.values())))
    baseline_macro = float(np.mean(list(baselines.values())))
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "XL-LEXEME",
        "model_path": model,
        "model_revision": revision,
        "validation": "Outer leave-one-target-word-out; each cutoff is selected using labels from the other nine words only.",
        "percentile_method": "Within each word, average ranks of its unlabeled cosine scores divided by usage count. Select one global percentile cutoff from 0.05 through 0.95 in 0.05 increments on training words. The held-out word's unlabeled score distribution is used to calculate its percentiles.",
        "raw_cutoff_method": "Select a single raw cosine cutoff from 43 equally spaced candidates from -0.1 to 0.95 using training words only.",
        "candidate_raw_cutoffs": [float(x) for x in raw_candidates],
        "candidate_percentile_cutoffs": [float(x) for x in percentile_candidates],
        "all_positive_macro_f1": baseline_macro,
        "raw_cosine_macro_f1": raw_macro,
        "raw_cosine_paired_gain_vs_all_positive": raw_delta,
        "raw_cosine_paired_gain_95ci": raw_ci,
        "percentile_macro_f1": percentile_macro,
        "percentile_paired_gain_vs_all_positive": percentile_delta,
        "percentile_paired_gain_95ci": percentile_ci,
        "percentile_minus_raw_macro_f1": percentile_macro - raw_macro,
        "word_bootstrap": {"replicates": 10000, "seed": 88, "unit": "target word"},
        "per_word": {
            word: {
                "raw_cosine_f1": raw_oof[word],
                "percentile_f1": percentile_oof[word],
                "all_positive_f1": baselines[word],
            }
            for word in words
        },
        "folds": folds,
        "selected_raw_cutoffs": raw_cutoffs,
        "selected_percentile_cutoffs": percentile_cutoffs,
        "caveat": "Only ten Swedish words; the outer folds exclude held-out labels from cutoff selection, but this is exploratory development evidence, not an official score or an independent replication.",
    }
    output = root / "outputs/metrics/task2_percentile_calibration.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        key: result[key]
        for key in (
            "all_positive_macro_f1", "raw_cosine_macro_f1",
            "raw_cosine_paired_gain_vs_all_positive", "raw_cosine_paired_gain_95ci",
            "percentile_macro_f1", "percentile_paired_gain_vs_all_positive",
            "percentile_paired_gain_95ci", "percentile_minus_raw_macro_f1",
            "selected_percentile_cutoffs", "per_word",
        )
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
