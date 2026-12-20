"""Word-held-out Task 2 inference with multilingual NLI entailment scoring."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from semeval2027.data import load_usages
from semeval2027.task2 import load_task2_data, positive_f1


def hypothesis(word, definition):
    return f"In this usage, {word} means: {definition}."


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model_path = root / ".models/mdeberta-xnli"
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), local_files_only=True, torch_dtype=torch.float32
    ).eval()
    pairs = [(u.text, hypothesis(u.word, definitions[u.word])) for u in usages]
    label_ids = {str(label).lower(): int(index) for index, label in model.config.id2label.items()}
    ent_id, con_id = label_ids["entailment"], label_ids["contradiction"]
    scores = np.empty(len(usages), dtype=np.float32)
    probabilities = np.empty(len(usages), dtype=np.float32)
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            tokens = tokenizer([a for a, _ in batch], [b for _, b in batch],
                               padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            logits = model(**tokens).logits.cpu().numpy()
            scores[start:start + len(batch)] = logits[:, ent_id] - logits[:, con_id]
            probabilities[start:start + len(batch)] = softmax(logits, axis=1)[:, ent_id]
            if (start // batch_size + 1) % 20 == 0 or start + batch_size >= len(pairs):
                print(f"NLI-scored {min(start + batch_size, len(pairs))}/{len(pairs)} usages", flush=True)

    y = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    by_word = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)
    heldout, selected, folds = {}, {}, []
    for word in words:
        train_words = [w for w in words if w != word]
        train_indices = np.concatenate([by_word[w] for w in train_words])
        thresholds = np.unique(np.concatenate([
            np.quantile(scores[train_indices], np.linspace(0, 1, 101)),
            np.asarray([-10.0, 0.0, 10.0]),
        ])).tolist()

        def macro_f1(threshold, selected_words):
            return float(np.mean([
                positive_f1(y[by_word[w]], scores[by_word[w]] >= threshold)
                for w in selected_words
            ]))

        threshold = max(thresholds, key=lambda t: macro_f1(t, train_words))
        selected[word] = float(threshold)
        heldout[word] = macro_f1(threshold, [word])
        folds.append({"held_out_word": word, "threshold": float(threshold),
                      "training_macro_f1": macro_f1(threshold, train_words),
                      "held_out_f1": heldout[word]})

    baseline = np.asarray([
        positive_f1(y[by_word[w]], np.ones(len(by_word[w]), dtype=np.int8)) for w in words
    ])
    observed = np.asarray([heldout[w] for w in words])
    rng = np.random.default_rng(2027)
    sample = rng.integers(0, len(words), size=(10000, len(words)))
    cv_boot = observed[sample].mean(axis=1)
    delta_boot = (observed - baseline)[sample].mean(axis=1)
    all_dev_threshold = max(thresholds, key=lambda t: float(np.mean([
        positive_f1(y[by_word[w]], scores[by_word[w]] >= t) for w in words
    ])))
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "approach": "Premise is the usage sentence; hypothesis is 'In this usage, WORD means: DEFINITION.' Score is entailment logit minus contradiction logit; threshold chosen on other words only.",
        "words": len(words),
        "usages": len(usages),
        "macro_f1_word_held_out": float(observed.mean()),
        "held_out_word_bootstrap_95ci": [float(v) for v in np.quantile(cv_boot, [0.025, 0.975])],
        "per_word_held_out_f1": heldout,
        "selected_thresholds": selected,
        "all_positive_macro_f1": float(baseline.mean()),
        "paired_gain_over_all_positive": float((observed - baseline).mean()),
        "paired_gain_word_bootstrap_95ci": [float(v) for v in np.quantile(delta_boot, [0.025, 0.975])],
        "full_dev_selected_threshold": float(all_dev_threshold),
        "full_dev_resubstitution_macro_f1": float(np.mean([
            positive_f1(y[by_word[w]], scores[by_word[w]] >= all_dev_threshold) for w in words
        ])),
        "mean_entailment_probability": float(probabilities.mean()),
        "folds": folds,
        "caveat": "Only ten Swedish dev words; threshold is trained on other words in each fold. This is not a leaderboard estimate; XNLI fine-tuning language coverage does not include Swedish among the original XNLI languages.",
    }
    out = root / "outputs/metrics/task2_nli.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "macro_f1_word_held_out", "held_out_word_bootstrap_95ci", "all_positive_macro_f1",
        "paired_gain_over_all_positive", "paired_gain_word_bootstrap_95ci",
        "per_word_held_out_f1", "selected_thresholds",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
