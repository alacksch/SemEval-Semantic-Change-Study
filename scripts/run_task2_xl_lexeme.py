"""Word-held-out Task 2 definition matching with XL-LEXEME cosine similarity."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from semeval2027.clustering import (
    encode_xl_lexeme_texts,
    load_or_extract_transformer_targets,
    load_or_extract_xl_lexeme_targets,
)
from semeval2027.data import Usage, load_usages
from semeval2027.task2 import cosine_scores, load_task2_data, positive_f1


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    encoder = os.environ.get("SEMEVAL_ENCODER", "xl-lexeme").lower()
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme") if encoder == "xl-lexeme" else "intfloat/multilingual-e5-small")
    revision = os.environ.get("SEMEVAL_MODEL_REVISION") or None
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    if {u.key for u in usages} != set(gold):
        raise ValueError("Usage and Task 2 labels do not match")

    if encoder == "xl-lexeme":
        context_vectors = load_or_extract_xl_lexeme_targets(
            usages, root / "outputs/cache/embeddings", model, revision=revision
        )
    elif encoder == "e5":
        revision = revision or "614241f622f53c4eeff9890bdc4f31cfecc418b3"
        context_vectors = load_or_extract_transformer_targets(
            usages, root / "outputs/cache/embeddings", model, revision=revision
        )
    else:
        raise ValueError("SEMEVAL_ENCODER must be xl-lexeme or e5")
    words = sorted(definitions)
    gloss_texts = [(f"<t>{word}</t> {definitions[word]}" if encoder == "xl-lexeme"
                    else f"{word}: {definitions[word]}") for word in words]
    if encoder == "xl-lexeme":
        gloss_vectors = encode_xl_lexeme_texts(gloss_texts, model_name=model, revision=revision)
    else:
        gloss_usages = [Usage(word, f"gloss:{word}", text, "gloss", None, 0, len(text), None)
                        for word, text in zip(words, gloss_texts)]
        gloss_vectors = load_or_extract_transformer_targets(
            gloss_usages, root / "outputs/cache/embeddings", model, revision=revision
        )
    gloss_index = {word: i for i, word in enumerate(words)}
    repeated_gloss = np.vstack([gloss_vectors[gloss_index[u.word]] for u in usages])
    similarities = cosine_scores(context_vectors, repeated_gloss, usages)
    labels = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    by_word = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)

    thresholds = np.linspace(-0.1, 0.95, 43).tolist()
    heldout_scores, heldout_thresholds, folds = {}, {}, []
    for heldout in words:
        train_words = [w for w in words if w != heldout]

        def macro_f1(threshold, selected_words):
            scores = []
            for word in selected_words:
                idx = by_word[word]
                scores.append(positive_f1(labels[idx], similarities[idx] >= threshold))
            return float(np.mean(scores))

        threshold = max(thresholds, key=lambda t: macro_f1(t, train_words))
        heldout_scores[heldout] = macro_f1(threshold, [heldout])
        heldout_thresholds[heldout] = threshold
        folds.append({"held_out_word": heldout, "threshold": threshold,
                      "training_macro_f1": macro_f1(threshold, train_words),
                      "held_out_f1": heldout_scores[heldout]})

    always_positive = float(np.mean([
        positive_f1(labels[by_word[w]], np.ones(len(by_word[w]), dtype=np.int8)) for w in words
    ]))
    always_negative = float(np.mean([
        positive_f1(labels[by_word[w]], np.zeros(len(by_word[w]), dtype=np.int8)) for w in words
    ]))
    fixed_zero = float(np.mean([
        positive_f1(labels[by_word[w]], similarities[by_word[w]] >= 0.0) for w in words
    ]))
    full_dev_threshold = max(thresholds, key=lambda t: float(np.mean([
        positive_f1(labels[by_word[w]], similarities[by_word[w]] >= t) for w in words
    ])))
    rng = np.random.default_rng(1907)
    word_scores = np.asarray([heldout_scores[w] for w in words])
    word_baseline = np.asarray([
        positive_f1(labels[by_word[w]], np.ones(len(by_word[w]), dtype=np.int8)) for w in words
    ])
    sample = rng.integers(0, len(words), size=(10000, len(words)))
    cv_boot = word_scores[sample].mean(axis=1)
    delta_boot = (word_scores - word_baseline)[sample].mean(axis=1)
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "XL-LEXEME" if encoder == "xl-lexeme" else "intfloat/multilingual-e5-small",
        "encoder": encoder,
        "model_path": model,
        "approach": "Cosine similarity between mean-pooled target-in-context usage and supplied definition; XL-LEXEME inputs mark the exact target with <t> tags. A global cutoff is selected using training words only.",
        "words": len(words),
        "usages": len(usages),
        "positive_f1_macro_word_held_out": float(np.mean(list(heldout_scores.values()))),
        "held_out_word_bootstrap_95ci": [float(x) for x in np.quantile(cv_boot, [0.025, 0.975])],
        "paired_gain_over_all_positive": float(np.mean(word_scores - word_baseline)),
        "paired_gain_over_all_positive_word_bootstrap_95ci": [
            float(x) for x in np.quantile(delta_boot, [0.025, 0.975])
        ],
        "per_word_held_out_f1": heldout_scores,
        "selected_thresholds": heldout_thresholds,
        "always_positive_word_macro_f1": always_positive,
        "always_negative_word_macro_f1": always_negative,
        "fixed_cosine_threshold_0_word_macro_f1": fixed_zero,
        "full_dev_selected_threshold": full_dev_threshold,
        "full_dev_resubstitution_macro_f1": float(np.mean([
            positive_f1(labels[by_word[w]], similarities[by_word[w]] >= full_dev_threshold)
            for w in words
        ])),
        "threshold_candidates": thresholds,
        "folds": folds,
        "caveat": "Only ten Swedish development words; threshold selection and evaluation use overlapping folds, and this is not a leaderboard estimate.",
    }
    out_name = "task2_xl_lexeme.json" if encoder == "xl-lexeme" else "task2_e5.json"
    out = root / "outputs/metrics" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "positive_f1_macro_word_held_out", "always_positive_word_macro_f1",
        "fixed_cosine_threshold_0_word_macro_f1", "per_word_held_out_f1", "selected_thresholds",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
