"""Definition-conditioned binary sense matching for SemEval Task 3 Subtask 2."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np


def load_task2_definitions(path: str | Path, language: str = "SV"):
    """Load supplied per-word definitions from an organizer ZIP archive."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            def member(suffix):
                matches = [n for n in names if n.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {suffix} member, found {matches}")
                return archive.read(matches[0]).decode("utf-8-sig")
            definition_text = member(f"{language}/definitions.jsonl")
    else:
        raise ValueError("Task 2 input requires an archive containing definitions.jsonl")

    definitions = {}
    for line in definition_text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        word, definition = row.get("word", row.get("target")), row.get("definition")
        if not word or not definition or word in definitions:
            raise ValueError(f"Invalid or duplicate definition row: {row}")
        definitions[str(word)] = str(definition)

    return definitions


def load_task2_gold(path: str | Path, language: str = "SV"):
    """Load binary Task 2 development labels; never use for inference inputs."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("Task 2 gold labels require an archive containing subtask2.jsonl")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        matches = [n for n in names if n.endswith(f"{language}/subtask2.jsonl")]
        if len(matches) != 1:
            raise ValueError(f"Expected one Task 2 gold file, found {matches}")
        gold_text = archive.read(matches[0]).decode("utf-8-sig")
    labels = {}
    for line in gold_text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        word, sid, label = row.get("word", row.get("target")), row.get("sentence_id"), row.get("label")
        if not word or not sid or label not in (0, 1):
            raise ValueError(f"Invalid Task 2 label row: {row}")
        key = (str(word), str(sid))
        if key in labels:
            raise ValueError(f"Duplicate Task 2 label: {key}")
        labels[key] = int(label)
    return labels


def load_task2_data(path: str | Path, language: str = "SV"):
    """Load definitions and labels for offline development evaluation."""
    return load_task2_definitions(path, language), load_task2_gold(path, language)


def positive_f1(gold, predicted):
    gold, predicted = np.asarray(gold, dtype=np.int8), np.asarray(predicted, dtype=np.int8)
    tp = int(np.sum((gold == 1) & (predicted == 1)))
    fp = int(np.sum((gold == 0) & (predicted == 1)))
    fn = int(np.sum((gold == 1) & (predicted == 0)))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def cosine_scores(context_vectors, definition_vectors, usages):
    """Cosine similarity between each marked usage and its word's marked gloss."""
    contexts = np.asarray(context_vectors, dtype=np.float64)
    definitions = np.asarray(definition_vectors, dtype=np.float64)
    contexts /= np.maximum(np.linalg.norm(contexts, axis=1, keepdims=True), 1e-12)
    definitions /= np.maximum(np.linalg.norm(definitions, axis=1, keepdims=True), 1e-12)
    return np.asarray([contexts[i] @ definitions[i] for i in range(len(usages))], dtype=np.float64)
