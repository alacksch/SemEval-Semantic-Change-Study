"""Compare two target-aware NLI formulations with the existing NLI baseline."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from semeval2027.data import load_usages
from semeval2027.task2 import load_task2_data, positive_f1


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    model_path = root / ".models/mdeberta-xnli"
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), local_files_only=True, torch_dtype=torch.float32
    ).eval()
    label_ids = {str(label).lower(): int(index) for index, label in model.config.id2label.items()}
    ent_id, con_id = label_ids["entailment"], label_ids["contradiction"]

    variants = {
        "target_marked_sense_statement": lambda usage, word, definition: (
            usage.text[:usage.start] + " [TARGET] " + usage.text[usage.start:usage.end]
            + " [/TARGET] " + usage.text[usage.end:],
            f'The word "{word}" is used here in the sense: {definition}.'
        ),
    }
    batch_size = 32
    y = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)
    all_positive = {
        word: positive_f1(y[by_word[word]], np.ones(len(by_word[word]), dtype=np.int8))
        for word in words
    }
    baseline_array = np.asarray([all_positive[word] for word in words])
    output = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli local checkpoint",
        "validation": "Outer leave-one-target-word-out; each variant's threshold selected using labels from the other nine words only.",
        "all_positive_macro_f1": float(baseline_array.mean()),
        "variants": {},
        "caveat": "Prompt variants were chosen after observing baseline errors; results are exploratory. XNLI training did not include Swedish among its original languages, and ten words do not establish generalization.",
    }

    with torch.no_grad():
        for name, make_pair in variants.items():
            pairs = [make_pair(usage, usage.word, definitions[usage.word]) for usage in usages]
            scores = np.empty(len(usages), dtype=np.float32)
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                tokens = tokenizer([a for a, _ in batch], [b for _, b in batch],
                                   padding=True, truncation=True, max_length=256,
                                   return_tensors="pt")
                logits = model(**tokens).logits.cpu().numpy()
                scores[start:start + len(batch)] = logits[:, ent_id] - logits[:, con_id]
                if (start // batch_size + 1) % 40 == 0 or start + batch_size >= len(pairs):
                    print(f"{name}: scored {min(start + batch_size, len(pairs))}/{len(pairs)}", flush=True)

            per_word, selected, folds = {}, {}, []
            for held_out in words:
                train_words = [word for word in words if word != held_out]

                def macro_f1(threshold: float, selected_words: list[str]) -> float:
                    return float(np.mean([
                        positive_f1(y[by_word[word]], scores[by_word[word]] >= threshold)
                        for word in selected_words
                    ]))

                train_indices = np.concatenate([by_word[word] for word in train_words])
                candidates = np.unique(np.concatenate([
                    np.quantile(scores[train_indices], np.linspace(0.0, 1.0, 101)),
                    np.asarray([-10.0, 0.0, 10.0]),
                ]))
                threshold = max(candidates, key=lambda value: macro_f1(float(value), train_words))
                per_word[held_out] = positive_f1(
                    y[by_word[held_out]], scores[by_word[held_out]] >= threshold
                )
                selected[held_out] = float(threshold)
                folds.append({"held_out_word": held_out, "threshold": float(threshold),
                              "training_macro_f1": macro_f1(float(threshold), train_words),
                              "held_out_f1": per_word[held_out]})
            observed = np.asarray([per_word[word] for word in words])
            delta = observed - baseline_array
            rng = np.random.default_rng(20261220)
            draws = rng.integers(0, len(words), size=(10000, len(words)))
            output["variants"][name] = {
                "macro_f1": float(observed.mean()),
                "macro_f1_word_bootstrap_95ci": [float(x) for x in np.quantile(
                    observed[draws].mean(axis=1), [0.025, 0.975]
                )],
                "paired_gain_vs_all_positive": float(delta.mean()),
                "paired_gain_95ci": [float(x) for x in np.quantile(
                    delta[draws].mean(axis=1), [0.025, 0.975]
                )],
                "per_word_f1": per_word,
                "selected_thresholds": selected,
                "folds": folds,
            }

    path = root / "outputs/metrics/task2_nli_hypothesis_variants.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in row.items() if key != "folds"}
                      for name, row in output["variants"].items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
