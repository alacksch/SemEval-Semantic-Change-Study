"""Save a qualitative audit of XL-LEXEME Task 2 held-out errors."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from semeval2027.clustering import encode_xl_lexeme_texts, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_usages
from semeval2027.task2 import cosine_scores, load_task2_data, positive_f1


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    contexts = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model)
    glosses = encode_xl_lexeme_texts(
        [f"<t>{word}</t> {definitions[word]}" for word in words], model_name=model
    )
    gloss_index = {word: i for i, word in enumerate(words)}
    paired_gloss = np.vstack([glosses[gloss_index[u.word]] for u in usages])
    scores = cosine_scores(contexts, paired_gloss, usages)
    score_cache = root / "outputs/cache/task2_xl_lexeme_scores.npz"
    score_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        score_cache,
        keys=np.asarray([f"{usage.word}\t{usage.sentence_id}" for usage in usages]),
        scores=scores,
    )
    labels = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)

    candidates = np.linspace(-0.1, 0.95, 43)
    report = {}
    for held_out in words:
        train_words = [word for word in words if word != held_out]
        threshold = max(candidates, key=lambda t: np.mean([
            positive_f1(labels[by_word[word]], scores[by_word[word]] >= t)
            for word in train_words
        ]))
        indices = by_word[held_out]
        errors = {"false_positive": [], "false_negative": []}
        for i in indices:
            gold_label = int(labels[i])
            predicted = int(scores[i] >= threshold)
            kind = "false_positive" if predicted and not gold_label else "false_negative" if gold_label and not predicted else None
            if kind:
                errors[kind].append({
                    "sentence_id": usages[i].sentence_id,
                    "score": float(scores[i]),
                    "gold": gold_label,
                    "text": usages[i].text,
                })
        errors["false_positive"].sort(key=lambda row: row["score"], reverse=True)
        errors["false_negative"].sort(key=lambda row: row["score"], reverse=True)
        report[held_out] = {
            "definition": definitions[held_out],
            "threshold": float(threshold),
            "f1": positive_f1(labels[indices], scores[indices] >= threshold),
            "positive_rate": float(labels[indices].mean()),
            "predicted_positive_rate": float(np.mean(scores[indices] >= threshold)),
            "false_positive_count": len(errors["false_positive"]),
            "false_negative_count": len(errors["false_negative"]),
            "highest_scoring_false_positives": errors["false_positive"][:5],
            "highest_scoring_false_negatives": errors["false_negative"][:5],
        }
    output = root / "outputs/metrics/task2_xl_error_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
