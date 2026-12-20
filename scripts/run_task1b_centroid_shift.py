"""Word-held-out test of an XL-LEXEME centroid-shift signal for Task 1b."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from semeval2027.clustering import cluster_usages, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_gold, load_usages, ordered_periods
from semeval2027.metrics import transition_scores


def rho(predicted, gold):
    value = spearmanr(predicted, gold).statistic
    return None if np.isnan(value) else float(value)


def word_block_ci(pred_by_word, gold_by_word, seed=2027, reps=5000):
    words = sorted(pred_by_word)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        sampled = rng.choice(words, len(words), replace=True)
        pred = [s for w in sampled for s in pred_by_word[w]]
        gold = [s for w in sampled for s in gold_by_word[w]]
        score = rho(pred, gold)
        if score is not None:
            vals.append(score)
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def centroid_shift(rows, vectors):
    periods = ordered_periods(rows)
    by_word_period = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        vector = vectors[i].astype(np.float64)
        vector /= max(np.linalg.norm(vector), 1e-12)
        by_word_period[row.word][row.period_label].append(vector)
    scores = {}
    for word, labels in periods.items():
        centers = {}
        for period in labels:
            center = np.mean(by_word_period[word][period], axis=0)
            centers[period] = center / max(np.linalg.norm(center), 1e-12)
        for before, after in zip(labels, labels[1:]):
            scores[(word, before, after)] = float(1.0 - np.dot(centers[before], centers[after]))
    return scores


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    gold = load_gold(root / "dev.zip", member="SV/subtask1.jsonl")
    vectors = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model)

    words = sorted({u.word for u in usages})
    by_word = {w: [u for u in usages if u.word == w] for w in words}
    gold_rows = transition_scores(usages, gold, fractional=True)
    gold_map = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in gold_rows}
    raw_shift = centroid_shift(usages, vectors)
    saved = json.loads((root / "outputs/metrics/leave_one_word_out_xl_lexeme.json").read_text(encoding="utf-8"))
    configs = {
        row["held_out_word"]: (
            row["track_1b_config"]["distance_threshold"],
            row["track_1b_config"]["multi_margin"],
        )
        for row in saved["folds"]
    }
    candidates = (0.0, 0.25, 0.5, 1.0, 2.0)
    pred_by_word, gold_by_word, chosen = {}, {}, {}
    for heldout in words:
        threshold, margin = configs[heldout]
        predictions = {}
        for word in words:
            indices = [i for i, u in enumerate(usages) if u.word == word]
            predictions.update(cluster_usages(
                by_word[word], distance_threshold=threshold, multi_margin=margin,
                embeddings=vectors[indices],
            ))
        jsd_rows = transition_scores(usages, predictions, fractional=True)
        jsd_map = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in jsd_rows}
        train_keys = [key for key in gold_map if key[0] != heldout]
        heldout_keys = [key for key in gold_map if key[0] == heldout]
        best_alpha = max(candidates, key=lambda a: (
            -1.0 if rho(
                [jsd_map[k] + a * raw_shift[k] for k in train_keys],
                [gold_map[k] for k in train_keys],
            ) is None else rho(
                [jsd_map[k] + a * raw_shift[k] for k in train_keys],
                [gold_map[k] for k in train_keys],
            ),
            -a,
        ))
        chosen[heldout] = best_alpha
        pred_by_word[heldout] = [jsd_map[k] + best_alpha * raw_shift[k] for k in heldout_keys]
        gold_by_word[heldout] = [gold_map[k] for k in heldout_keys]

    flat_pred = [x for w in words for x in pred_by_word[w]]
    flat_gold = [x for w in words for x in gold_by_word[w]]
    result = {
        "dataset": "Swedish dev; outer target-word-held-out evaluation",
        "feature": "XL-LEXEME cosine distance between normalized adjacent-period mean context embeddings",
        "method": "For each held-out word, use the original saved 1b training-word-selected clustering config; choose alpha from {0,0.25,0.5,1,2} to maximize training-word Spearman of JSD + alpha * centroid shift; score only the held-out transitions.",
        "spearman": rho(flat_pred, flat_gold),
        "word_block_bootstrap_95ci": word_block_ci(pred_by_word, gold_by_word),
        "per_word_transition_counts": {w: len(pred_by_word[w]) for w in words},
        "selected_alpha_by_heldout_word": chosen,
        "baseline_original_jSD_spearman": saved["out_of_fold"]["dynamics_spearman"],
        "baseline_original_jSD_ci": saved["out_of_fold"]["dynamics_word_block_bootstrap_95ci"],
        "caveat": "Exploratory reuse of the same ten dev words and prior config search; not an independent comparison or official score.",
    }
    out = root / "outputs/metrics/task1b_centroid_shift.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
