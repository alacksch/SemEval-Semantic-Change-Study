"""Create a Task 2 archive from usages + definitions and a fixed dev threshold."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from semeval2027.clustering import encode_xl_lexeme_texts, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_usages
from semeval2027.submission import validate_subtask2, write_subtask2
from semeval2027.task2 import cosine_scores, load_task2_definitions


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="ZIP containing language usages.jsonl and definitions.jsonl")
    parser.add_argument("--language", default="SV")
    parser.add_argument("--output", default="outputs/predictions/SV_subtask2.zip")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Cosine threshold; defaults to the full-dev threshold stored in task2_xl_lexeme.json")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(args.input, member=f"{args.language}/usages.jsonl")
    definitions = load_task2_definitions(args.input, args.language)
    metric_path = root / "outputs/metrics/task2_xl_lexeme.json"
    threshold = args.threshold
    if threshold is None:
        import json
        if not metric_path.exists():
            parser.error(f"No development-selected threshold found; run {root / 'scripts/run_task2_xl_lexeme.py'} first")
        threshold = float(json.loads(metric_path.read_text(encoding="utf-8"))["full_dev_selected_threshold"])

    contexts = load_or_extract_xl_lexeme_targets(
        usages, root / "outputs/cache/embeddings", model,
        revision=os.environ.get("SEMEVAL_MODEL_REVISION") or None,
    )
    words = sorted(definitions)
    glosses = [f"<t>{word}</t> {definitions[word]}" for word in words]
    gloss_vectors = encode_xl_lexeme_texts(
        glosses, model_name=model, revision=os.environ.get("SEMEVAL_MODEL_REVISION") or None,
    )
    word_index = {word: i for i, word in enumerate(words)}
    by_usage = np.vstack([gloss_vectors[word_index[u.word]] for u in usages])
    scores = cosine_scores(contexts, by_usage, usages)
    predictions = {u.key: int(scores[i] >= threshold) for i, u in enumerate(usages)}
    write_subtask2(usages, predictions, args.output, args.language)
    validate_subtask2(usages, args.output, args.language)
    print(f"Wrote and validated {len(predictions)} Task 2 labels to {args.output}; threshold={threshold:.4f}")


if __name__ == "__main__":
    main()
