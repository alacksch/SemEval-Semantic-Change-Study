"""Compare a small prespecified set of XL-LEXEME Task 2 gloss framings."""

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
    model_path = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    words = sorted(definitions)
    labels = np.asarray([gold[usage.key] for usage in usages], dtype=np.int8)
    by_word: dict[str, list[int]] = defaultdict(list)
    for i, usage in enumerate(usages):
        by_word[usage.word].append(i)

    variants = {
        "current_marked_gloss": lambda word, definition: f"<t>{word}</t> {definition}",
        "plain_word_prefix": lambda word, definition: f"{word}: {definition}",
        "natural_sense_sentence": lambda word, definition: f'The word "{word}" is used here in the sense: {definition}.',
        "definition_only": lambda word, definition: definition,
    }
    flattened = [variants[name](word, definitions[word]) for name in variants for word in words]
    encoded = encode_xl_lexeme_texts(flattened, model_name=model_path)
    baseline_gloss = encoded[:len(words)]
    contexts = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model_path)
    candidates = np.linspace(-0.1, 0.95, 43)

    output = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish development",
        "model": "XL-LEXEME",
        "validation": "Outer leave-one-target-word-out; each variant's threshold selected using only the other nine words.",
        "threshold_candidates": [float(x) for x in candidates],
        "variants": {},
        "caveat": "Four small gloss framings evaluated on the same ten Swedish development words; this is exploratory selection evidence, not independent confirmation.",
    }
    for variant_index, (name, _) in enumerate(variants.items()):
        start = variant_index * len(words)
        gloss = encoded[start:start + len(words)]
        gloss_index = {word: i for i, word in enumerate(words)}
        repeated = np.vstack([gloss[gloss_index[u.word]] for u in usages])
        scores = cosine_scores(contexts, repeated, usages)
        per_word, selected, folds = {}, {}, []
        for held_out in words:
            train_words = [word for word in words if word != held_out]

            def macro_f1(threshold: float, selected_words: list[str]) -> float:
                return float(np.mean([
                    positive_f1(labels[by_word[word]], scores[by_word[word]] >= threshold)
                    for word in selected_words
                ]))

            threshold = max(candidates, key=lambda value: macro_f1(float(value), train_words))
            per_word[held_out] = positive_f1(
                labels[by_word[held_out]], scores[by_word[held_out]] >= threshold
            )
            selected[held_out] = float(threshold)
            folds.append({"held_out_word": held_out, "threshold": float(threshold),
                          "training_macro_f1": macro_f1(float(threshold), train_words),
                          "held_out_f1": per_word[held_out]})
        baseline = {
            word: positive_f1(labels[by_word[word]], np.ones(len(by_word[word]), dtype=np.int8))
            for word in words
        }
        delta = np.asarray([per_word[word] - baseline[word] for word in words])
        rng = np.random.default_rng(20261219)
        draws = rng.integers(0, len(words), size=(10000, len(words)))
        output["variants"][name] = {
            "macro_f1": float(np.mean(list(per_word.values()))),
            "macro_f1_word_bootstrap_95ci": [float(x) for x in np.quantile(
                np.asarray(list(per_word.values()))[draws].mean(axis=1), [0.025, 0.975]
            )],
            "all_positive_macro_f1": float(np.mean(list(baseline.values()))),
            "paired_gain_vs_all_positive": float(delta.mean()),
            "paired_gain_95ci": [float(x) for x in np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])],
            "per_word_f1": per_word,
            "selected_thresholds": selected,
            "folds": folds,
        }

    # Target-marker ablation: retain the current gloss, remove <t> tags only
    # from usage inputs. This is kept as a separate comparison from gloss text.
    unmarked_contexts = encode_xl_lexeme_texts(
        [usage.text for usage in usages], model_name=model_path, batch_size=16
    )
    repeated_baseline = np.vstack([baseline_gloss[gloss_index[u.word]] for u in usages])
    ablation_scores = cosine_scores(unmarked_contexts, repeated_baseline, usages)
    ablation_per_word, ablation_selected, ablation_folds = {}, {}, []
    for held_out in words:
        train_words = [word for word in words if word != held_out]

        def ablation_macro(threshold: float, selected_words: list[str]) -> float:
            return float(np.mean([
                positive_f1(labels[by_word[word]], ablation_scores[by_word[word]] >= threshold)
                for word in selected_words
            ]))

        threshold = max(candidates, key=lambda value: ablation_macro(float(value), train_words))
        ablation_per_word[held_out] = positive_f1(
            labels[by_word[held_out]], ablation_scores[by_word[held_out]] >= threshold
        )
        ablation_selected[held_out] = float(threshold)
        ablation_folds.append({"held_out_word": held_out, "threshold": float(threshold),
                               "training_macro_f1": ablation_macro(float(threshold), train_words),
                               "held_out_f1": ablation_per_word[held_out]})
    baseline = {
        word: positive_f1(labels[by_word[word]], np.ones(len(by_word[word]), dtype=np.int8))
        for word in words
    }
    ablation_delta = np.asarray([ablation_per_word[word] - baseline[word] for word in words])
    ablation_rng = np.random.default_rng(20261219)
    ablation_draws = ablation_rng.integers(0, len(words), size=(10000, len(words)))
    output["variants"]["unmarked_usage_context"] = {
        "macro_f1": float(np.mean(list(ablation_per_word.values()))),
        "macro_f1_word_bootstrap_95ci": [float(x) for x in np.quantile(
            np.asarray(list(ablation_per_word.values()))[ablation_draws].mean(axis=1), [0.025, 0.975]
        )],
        "all_positive_macro_f1": float(np.mean(list(baseline.values()))),
        "paired_gain_vs_all_positive": float(ablation_delta.mean()),
        "paired_gain_95ci": [float(x) for x in np.quantile(
            ablation_delta[ablation_draws].mean(axis=1), [0.025, 0.975]
        )],
        "per_word_f1": ablation_per_word,
        "selected_thresholds": ablation_selected,
        "folds": ablation_folds,
    }

    path = root / "outputs/metrics/task2_xl_prompt_variants.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in row.items() if key != "folds"}
                      for name, row in output["variants"].items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
