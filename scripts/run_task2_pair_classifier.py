"""Nested word-held-out Task 2 classifier using XL-LEXEME pair features."""

from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")

from semeval2027.clustering import encode_xl_lexeme_texts, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_usages
from semeval2027.task2 import load_task2_data, positive_f1


def make_features(context, gloss):
    context = context / np.maximum(np.linalg.norm(context, axis=1, keepdims=True), 1e-12)
    gloss = gloss / np.maximum(np.linalg.norm(gloss, axis=1, keepdims=True), 1e-12)
    return np.concatenate([context * gloss, np.abs(context - gloss)], axis=1).astype(np.float32)


def fit_predict(x_train, y_train, x_test, c_value):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, class_weight="balanced", max_iter=200,
                           solver="lbfgs", random_state=17),
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def select_c_and_threshold(x, y, word_indices, train_words):
    """Inner leave-one-word-out OOF tuning, fully contained in outer train."""
    cs = (0.001, 0.01, 0.1)
    inner_scores = {}
    for c_value in cs:
        oof = {}
        for inner_test in train_words:
            inner_train_words = [w for w in train_words if w != inner_test]
            train_idx = np.concatenate([word_indices[w] for w in inner_train_words])
            test_idx = np.asarray(word_indices[inner_test])
            oof[inner_test] = fit_predict(x[train_idx], y[train_idx], x[test_idx], c_value)
        inner_scores[c_value] = oof

    candidates = {}
    for c_value in cs:
        values = np.concatenate([inner_scores[c_value][w] for w in train_words])
        thresholds = np.unique(np.concatenate([np.quantile(values, np.linspace(0, 1, 101)), [-1.0, 0.0, 1.0]])).tolist()
        for threshold in thresholds:
            macro = float(np.mean([
                positive_f1(y[word_indices[w]], inner_scores[c_value][w] >= threshold)
                for w in train_words
            ]))
            candidates[(c_value, float(threshold))] = macro
    return max(candidates, key=candidates.get), max(candidates.values())


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    vectors = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model)
    words = sorted(definitions)
    gloss = encode_xl_lexeme_texts([f"<t>{w}</t> {definitions[w]}" for w in words], model_name=model)
    gloss_by_word = {w: gloss[i] for i, w in enumerate(words)}
    repeated = np.vstack([gloss_by_word[u.word] for u in usages])
    x = make_features(vectors, repeated)
    y = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    word_indices = {w: np.asarray([i for i, u in enumerate(usages) if u.word == w]) for w in words}

    oof_f1, chosen, folds = {}, {}, []
    for heldout in words:
        train_words = [w for w in words if w != heldout]
        (c_value, threshold), inner_f1 = select_c_and_threshold(x, y, word_indices, train_words)
        train_idx = np.concatenate([word_indices[w] for w in train_words])
        test_idx = word_indices[heldout]
        probabilities = fit_predict(x[train_idx], y[train_idx], x[test_idx], c_value)
        oof_f1[heldout] = positive_f1(y[test_idx], probabilities >= threshold)
        chosen[heldout] = {"C": c_value, "threshold": threshold}
        folds.append({"held_out_word": heldout, "C": c_value, "probability_threshold": threshold,
                      "inner_word_oof_macro_f1": inner_f1, "held_out_f1": oof_f1[heldout]})
        print(f"Nested classifier held out {heldout}: F1={oof_f1[heldout]:.3f}", flush=True)

    base = np.asarray([
        positive_f1(y[word_indices[w]], np.ones(len(word_indices[w]), dtype=np.int8)) for w in words
    ])
    observed = np.asarray([oof_f1[w] for w in words])
    rng = np.random.default_rng(2028)
    sample = rng.integers(0, len(words), size=(10000, len(words)))
    delta = (observed - base)[sample].mean(axis=1)
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish nested target-word CV",
        "encoder": "XL-LEXEME",
        "method": "Standardized elementwise product and absolute difference of unit target-context and target-definition embeddings; balanced logistic regression. Outer lemma held out; C and threshold chosen by inner leave-one-word-out on other lemmas.",
        "macro_f1_word_held_out": float(observed.mean()),
        "per_word_held_out_f1": oof_f1,
        "all_positive_macro_f1": float(base.mean()),
        "paired_gain_over_all_positive": float((observed - base).mean()),
        "paired_gain_word_bootstrap_95ci": [float(v) for v in np.quantile(delta, [0.025, 0.975])],
        "selected_parameters": chosen,
        "folds": folds,
        "caveat": "Only ten Swedish words; nested word-grouped CV is exploratory, and the scores are not an official leaderboard estimate.",
    }
    out = root / "outputs/metrics/task2_pair_classifier_xl_lexeme.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "macro_f1_word_held_out", "all_positive_macro_f1", "paired_gain_over_all_positive",
        "paired_gain_word_bootstrap_95ci", "per_word_held_out_f1", "selected_parameters",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
