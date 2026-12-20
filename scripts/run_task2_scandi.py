"""Evaluate the Swedish-focused EmbeddingGemma-Scandi model on Task 2."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from semeval2027.data import load_usages
from semeval2027.task2 import load_task2_data, positive_f1


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model_path = root / ".models/embeddinggemma-scandi-300m"
    revision_path = root / ".models/huggingface/hub/models--emillykkejensen--EmbeddingGemma-Scandi-300m/refs/main"
    revision = revision_path.read_text(encoding="utf-8").strip() if revision_path.exists() else "unknown"

    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)
    labels = np.asarray([gold[usage.key] for usage in usages], dtype=np.int8)

    model = SentenceTransformer(str(model_path), local_files_only=True, device="cpu")
    model.max_seq_length = 512
    query_texts = [usage.text for usage in usages]
    queries = model.encode_query(query_texts, batch_size=32, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=True)
    document_texts = [f"{word}: {definitions[word]}" for word in words]
    unique_documents = model.encode_document(document_texts, batch_size=16, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=True)
    definition_vectors = {word: unique_documents[i] for i, word in enumerate(words)}
    documents = np.vstack([definition_vectors[usage.word] for usage in usages])
    scores = np.sum(queries * documents, axis=1)
    cache_path = root / "outputs/cache/task2_scandi_embeddinggemma_scores.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        keys=np.asarray([f"{usage.word}\t{usage.sentence_id}" for usage in usages]),
        scores=scores,
        revision=revision,
    )

    thresholds = np.linspace(-0.1, 0.95, 43).tolist()
    oof: dict[str, float] = {}
    selected: dict[str, float] = {}
    fold_rows = []
    for held_out in words:
        train_words = [word for word in words if word != held_out]

        def macro_f1(threshold: float, selected_words: list[str]) -> float:
            return float(np.mean([
                positive_f1(labels[by_word[word]], scores[by_word[word]] >= threshold)
                for word in selected_words
            ]))

        threshold = max(thresholds, key=lambda t: macro_f1(t, train_words))
        oof[held_out] = positive_f1(labels[by_word[held_out]], scores[by_word[held_out]] >= threshold)
        selected[held_out] = float(threshold)
        fold_rows.append({"held_out_word": held_out, "threshold": float(threshold),
                          "training_macro_f1": macro_f1(threshold, train_words),
                          "held_out_f1": oof[held_out]})

    all_positive = {
        word: positive_f1(labels[by_word[word]], np.ones(len(by_word[word]), dtype=np.int8))
        for word in words
    }
    delta = np.asarray([oof[word] - all_positive[word] for word in words])
    rng = np.random.default_rng(1907)
    draws = rng.integers(0, len(words), size=(10000, len(words)))
    delta_boot = delta[draws].mean(axis=1)
    score_boot = np.asarray([oof[word] for word in words])[draws].mean(axis=1)

    xl_result_path = root / "outputs/metrics/task2_xl_lexeme.json"
    xl_result = json.loads(xl_result_path.read_text(encoding="utf-8")) if xl_result_path.exists() else {}
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "emillykkejensen/EmbeddingGemma-Scandi-300m",
        "model_revision": revision,
        "method": "EmbeddingGemma-Scandi encode_query usage / encode_document target definition, cosine similarity; one global threshold selected using only the other nine target words in each outer fold.",
        "validation": "Outer leave-one-target-word-out, threshold selected on nine training words only.",
        "words": len(words),
        "usages": len(usages),
        "macro_f1": float(np.mean(list(oof.values()))),
        "macro_f1_word_bootstrap_95ci": [float(x) for x in np.quantile(score_boot, [0.025, 0.975])],
        "all_positive_macro_f1": float(np.mean(list(all_positive.values()))),
        "paired_gain_vs_all_positive": float(delta.mean()),
        "paired_gain_word_bootstrap_95ci": [float(x) for x in np.quantile(delta_boot, [0.025, 0.975])],
        "xl_lexeme_reference_macro_f1": xl_result.get("positive_f1_macro_word_held_out"),
        "per_word_f1": oof,
        "per_word_all_positive_f1": all_positive,
        "selected_thresholds": selected,
        "folds": fold_rows,
        "threshold_candidates": thresholds,
        "bootstrap": {"unit": "target word", "replicates": 10000, "seed": 1907},
        "caveat": "Only ten Swedish development words. This is exploratory local validation, not an official score or independent replication.",
    }
    output = root / "outputs/metrics/task2_scandi_embeddinggemma.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "model_revision", "macro_f1", "macro_f1_word_bootstrap_95ci", "all_positive_macro_f1",
        "paired_gain_vs_all_positive", "paired_gain_word_bootstrap_95ci",
        "xl_lexeme_reference_macro_f1", "per_word_f1", "selected_thresholds",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
