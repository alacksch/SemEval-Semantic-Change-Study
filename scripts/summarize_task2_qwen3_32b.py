"""Compare saved Qwen3-32B predictions with Task 2 baselines (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    qwen = json.loads((root / "outputs/metrics/task2_qwen3_32b.json").read_text(encoding="utf-8"))
    xl = json.loads((root / "outputs/metrics/task2_xl_lexeme.json").read_text(encoding="utf-8"))
    words = sorted(qwen["per_word_f1"])
    baseline = qwen["all_positive_per_word_f1"]
    xl_word = xl["per_word_held_out_f1"]
    qwen_word = qwen["per_word_f1"]
    delta_baseline = np.asarray([qwen_word[w] - baseline[w] for w in words])
    delta_xl = np.asarray([qwen_word[w] - xl_word[w] for w in words])
    qwen_values = np.asarray([qwen_word[w] for w in words])
    rng = np.random.default_rng(20270403)
    draws = rng.integers(0, len(words), size=(100_000, len(words)))

    def interval(values: np.ndarray) -> list[float]:
        boot = values[draws].mean(axis=1)
        return [float(x) for x in np.quantile(boot, [0.025, 0.975])]

    result = {
        "task": "Subtask 2; target-word-level comparison on Swedish development",
        "qwen_model": qwen["model"],
        "qwen_revision": qwen["model_revision"],
        "qwen_macro_f1": qwen["macro_f1"],
        "qwen_word_bootstrap_95ci": interval(qwen_values),
        "xl_lexeme_macro_f1": xl["positive_f1_macro_word_held_out"],
        "all_positive_macro_f1": qwen["all_positive_macro_f1"],
        "qwen_paired_gain_vs_xl_lexeme": float(delta_xl.mean()),
        "qwen_paired_gain_vs_xl_lexeme_word_bootstrap_95ci": interval(delta_xl),
        "qwen_paired_gain_vs_all_positive": float(delta_baseline.mean()),
        "qwen_paired_gain_vs_all_positive_word_bootstrap_95ci": interval(delta_baseline),
        "per_word": {
            word: {
                "qwen3_32b_f1": qwen_word[word],
                "xl_lexeme_f1": xl_word[word],
                "all_positive_f1": baseline[word],
                "qwen_minus_xl": float(delta_xl[i]),
                "qwen_minus_baseline": float(delta_baseline[i]),
            }
            for i, word in enumerate(words)
        },
        "caveat": "Paired bootstrap resamples ten target words. Qwen is zero-shot; XL-LEXEME fits a global cosine threshold on other words. The comparison uses the same word groups and metric but different classifier families. This single comparison does not isolate parameter count or establish cross-language generalization.",
    }
    out = root / "outputs/metrics/task2_qwen3_32b_comparison.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "qwen_macro_f1", "xl_lexeme_macro_f1", "all_positive_macro_f1",
        "qwen_paired_gain_vs_xl_lexeme",
        "qwen_paired_gain_vs_xl_lexeme_word_bootstrap_95ci",
        "qwen_paired_gain_vs_all_positive",
        "qwen_paired_gain_vs_all_positive_word_bootstrap_95ci",
        "per_word",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
