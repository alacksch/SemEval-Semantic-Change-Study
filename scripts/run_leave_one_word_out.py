"""Word-grouped cross-validation for Swedish E5 or XL-LEXEME selection.

Each fold holds out one target word. Threshold and overlap margin are selected
using only the other words, separately for Track 1a and Track 1b. This avoids
letting usages or periods from the same lemma leak across train and test.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from semeval2027.clustering import (
    cluster_usages,
    load_or_extract_transformer_targets,
    load_or_extract_xl_lexeme_targets,
)
from semeval2027.data import load_gold, load_usages
from semeval2027.experiment import evaluate_assignments
from semeval2027.metrics import bcubed, transition_scores

ENCODER = os.environ.get("SEMEVAL_ENCODER", "e5").lower()
MODEL = os.environ.get("SEMEVAL_MODEL", (
    "pierluigic/xl-lexeme" if ENCODER == "xl-lexeme" else "intfloat/multilingual-e5-small"
))
REVISION = os.environ.get("SEMEVAL_MODEL_REVISION", (
    "614241f622f53c4eeff9890bdc4f31cfecc418b3" if ENCODER == "e5" else ""
)) or None
THRESHOLDS = tuple(float(x) for x in os.environ.get(
    "SEMEVAL_THRESHOLDS", "0.05,0.075,0.10,0.15,0.20,0.225,0.25,0.275,0.30,0.325,0.35,0.375,0.40"
).split(","))
MARGINS = tuple(float(x) for x in os.environ.get(
    "SEMEVAL_MARGINS", "0.0,0.04,0.08,0.12,0.16"
).split(","))


def score_rho(predicted, gold):
    if len(predicted) < 2:
        return None
    value = spearmanr(predicted, gold).statistic
    return None if np.isnan(value) else float(value)


def bootstrap_word_macro(per_word, words, seed=17, n_boot=5000):
    rng = np.random.default_rng(seed)
    vals = np.asarray([per_word[w] for w in words], dtype=float)
    draws = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[draws].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def bootstrap_paired_difference(per_word, baseline_per_word, words, seed=21, n_boot=5000):
    rng = np.random.default_rng(seed)
    deltas = np.asarray([per_word[w] - baseline_per_word[w] for w in words], dtype=float)
    draws = rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    means = deltas[draws].mean(axis=1)
    return float(deltas.mean()), [float(x) for x in np.quantile(means, [0.025, 0.975])]


def bootstrap_word_rho(pred_by_word, gold_by_word, words, seed=18, n_boot=1000):
    rng = np.random.default_rng(seed)
    samples = rng.choice(words, size=(n_boot, len(words)), replace=True)
    width = max(len(pred_by_word[w]) for w in words) * len(words)
    pred = np.full((n_boot, width), np.nan)
    gold = np.full((n_boot, width), np.nan)
    for row, sampled_words in enumerate(samples):
        cursor = 0
        for word in sampled_words:
            n = len(pred_by_word[word])
            pred[row, cursor:cursor + n] = pred_by_word[word]
            gold[row, cursor:cursor + n] = gold_by_word[word]
            cursor += n
    pred_ranks = rankdata(pred, axis=1, method="average", nan_policy="omit")
    gold_ranks = rankdata(gold, axis=1, method="average", nan_policy="omit")
    valid = ~np.isnan(pred)
    counts = valid.sum(axis=1)
    pred_means = np.nansum(pred_ranks, axis=1) / counts
    gold_means = np.nansum(gold_ranks, axis=1) / counts
    pred_centered = np.where(valid, pred_ranks - pred_means[:, None], 0.0)
    gold_centered = np.where(valid, gold_ranks - gold_means[:, None], 0.0)
    covariance = np.sum(pred_centered * gold_centered, axis=1)
    scale = np.sqrt(np.sum(pred_centered ** 2, axis=1) * np.sum(gold_centered ** 2, axis=1))
    scores = covariance[scale > 0] / scale[scale > 0]
    return [float(x) for x in np.quantile(scores, [0.025, 0.975])]


def main():
    threadpool_limits(limits=4)
    print("Loading Swedish dev data and cached embeddings", flush=True)
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    usages = load_usages(root / "dev.zip")
    gold = load_gold(root / "dev.zip")
    if ENCODER == "xl-lexeme":
        vectors = load_or_extract_xl_lexeme_targets(
            usages, root / "outputs/cache/embeddings", MODEL, revision=REVISION
        )
    elif ENCODER == "e5":
        vectors = load_or_extract_transformer_targets(
            usages, root / "outputs/cache/embeddings", MODEL, revision=REVISION
        )
    else:
        raise ValueError("SEMEVAL_ENCODER must be 'e5' or 'xl-lexeme'")
    words = sorted({u.word for u in usages})
    indices_by_word = defaultdict(list)
    for i, usage in enumerate(usages):
        indices_by_word[usage.word].append(i)

    configs = [(threshold, margin) for threshold in THRESHOLDS for margin in MARGINS]
    predictions = {}
    per_word_f1 = {}
    dynamics_by_config = {}
    gold_dynamics = transition_scores(usages, gold, fractional=True)
    gold_by_word = defaultdict(list)
    for row in gold_dynamics:
        gold_by_word[row["word"]].append(row["score"])
    transition_keys = [(r["word"], r["period_from"], r["period_to"]) for r in gold_dynamics]
    print(f"Scoring {len(configs)} configurations over {len(words)} words", flush=True)

    for threshold, margin in configs:
        config = (threshold, margin)
        pred = {}
        for word in words:
            idx = indices_by_word[word]
            pred.update(cluster_usages(
                [usages[i] for i in idx],
                distance_threshold=threshold,
                multi_margin=margin,
                embeddings=vectors[idx],
            ))
        predictions[config] = pred
        per_word_f1[config] = {
            word: bcubed(
                {u.key: gold[u.key] for u in usages if u.word == word},
                {u.key: pred[u.key] for u in usages if u.word == word},
            )["f1"]
            for word in words
        }
        score_rows = transition_scores(usages, pred, fractional=True)
        by_key = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in score_rows}
        dynamics_by_config[config] = by_key
        print(f"Scored threshold={threshold:.3f}, margin={margin:.2f}", flush=True)
    print("Configuration scoring complete; running word-held-out selection", flush=True)

    cv_f1, cv_dynamics = {}, {}
    joint_cv_f1, joint_cv_dynamics, joint_configs = {}, {}, {}
    fold_rows = []
    for heldout in words:
        train_words = [w for w in words if w != heldout]
        train_keys = [key for key in transition_keys if key[0] in train_words]

        def train_rho(config):
            return score_rho(
                [dynamics_by_config[config][k] for k in train_keys],
                [next(r["score"] for r in gold_dynamics
                      if (r["word"], r["period_from"], r["period_to"]) == k)
                 for k in train_keys],
            )

        training_rhos = {config: train_rho(config) for config in configs}

        f1_config = max(
            configs,
            key=lambda c: (np.mean([per_word_f1[c][w] for w in train_words]),
                           -1.0 if training_rhos[c] is None else training_rhos[c]),
        )
        rho_config = max(
            configs,
            key=lambda c: (-1.0 if training_rhos[c] is None else training_rhos[c],
                           np.mean([per_word_f1[c][w] for w in train_words])),
        )
        cv_f1[heldout] = per_word_f1[f1_config][heldout]
        cv_dynamics[heldout] = {
            key: dynamics_by_config[rho_config][key]
            for key in transition_keys if key[0] == heldout
        }
        joint_config = max(
            (c for c in configs if training_rhos[c] is not None),
            key=lambda c: (np.mean([per_word_f1[c][w] for w in train_words]) + training_rhos[c],
                           np.mean([per_word_f1[c][w] for w in train_words])),
        )
        joint_configs[heldout] = joint_config
        joint_cv_f1[heldout] = per_word_f1[joint_config][heldout]
        joint_cv_dynamics[heldout] = {
            key: dynamics_by_config[joint_config][key]
            for key in transition_keys if key[0] == heldout
        }
        fold_rows.append({
            "held_out_word": heldout,
            "track_1a_config": {"distance_threshold": f1_config[0], "multi_margin": f1_config[1]},
            "track_1a_held_out_f1": cv_f1[heldout],
            "track_1b_config": {"distance_threshold": rho_config[0], "multi_margin": rho_config[1]},
            "track_1b_training_spearman": training_rhos[rho_config],
            "joint_config": {"distance_threshold": joint_config[0], "multi_margin": joint_config[1]},
            "joint_training_objective_f1_plus_spearman": float(
                np.mean([per_word_f1[joint_config][w] for w in train_words]) + training_rhos[joint_config]
            ),
            "joint_held_out_f1": joint_cv_f1[heldout],
        })
        print(f"Completed held-out word: {heldout}", flush=True)

    cv_pred_flat = [score for word in words for score in cv_dynamics[word].values()]
    cv_gold_flat = [score for word in words for score in gold_by_word[word]]
    cv_rho = score_rho(cv_pred_flat, cv_gold_flat)
    cv_macro = float(np.mean(list(cv_f1.values())))
    joint_pred_flat = [score for word in words for score in joint_cv_dynamics[word].values()]
    joint_macro = float(np.mean(list(joint_cv_f1.values())))
    joint_rho = score_rho(joint_pred_flat, cv_gold_flat)

    # Full-dev setting is included as a resubstitution reference, not as a
    # held-out estimate. Also include simple static baselines.
    fixed = (0.275, 0.08)
    fixed_f1 = float(np.mean([per_word_f1[fixed][w] for w in words]))
    fixed_pred = predictions[fixed]
    fixed_rows = {(r["word"], r["period_from"], r["period_to"]): r["score"]
                  for r in transition_scores(usages, fixed_pred, fractional=True)}
    fixed_rho = score_rho([fixed_rows[k] for k in transition_keys], [r["score"] for r in gold_dynamics])

    one_cluster = {u.key: {"one"} for u in usages}
    one_f1 = evaluate_assignments(usages, gold, one_cluster)["macro"]["f1"]
    one_per_word_f1 = {
        word: bcubed(
            {u.key: gold[u.key] for u in usages if u.word == word},
            {u.key: one_cluster[u.key] for u in usages if u.word == word},
        )["f1"] for word in words
    }
    one_rho = score_rho(
        [r["score"] for r in transition_scores(usages, one_cluster, fractional=True)],
        [r["score"] for r in gold_dynamics],
    )

    result = {
        "dataset": "Swedish dev; target-word-grouped leave-one-word-out",
        "model": MODEL,
        "model_revision": REVISION,
        "words": len(words),
        "usages": len(usages),
        "transitions": len(gold_dynamics),
        "selection": {
            "track_1a": "maximize macro extended BCubed F1 over training words; ties broken by training dynamics Spearman",
            "track_1b": "maximize Spearman over training-word transitions; ties broken by training-word macro BCubed F1",
            "candidate_thresholds": THRESHOLDS,
            "candidate_margins": MARGINS,
        },
        "out_of_fold": {
            "macro_bcubed_f1": cv_macro,
            "paired_gain_over_one_cluster": bootstrap_paired_difference(cv_f1, one_per_word_f1, words, seed=23)[0],
            "paired_gain_over_one_cluster_word_bootstrap_95ci": bootstrap_paired_difference(cv_f1, one_per_word_f1, words, seed=23)[1],
            "macro_bcubed_word_bootstrap_95ci": bootstrap_word_macro(cv_f1, words),
            "dynamics_spearman": cv_rho,
            "dynamics_word_block_bootstrap_95ci": bootstrap_word_rho(
                {w: list(cv_dynamics[w].values()) for w in words}, gold_by_word, words
            ),
            "per_word_f1": cv_f1,
        },
        "joint_system_out_of_fold": {
            "selection": "maximize training-word macro BCubed F1 plus training-transition Spearman; require nonconstant training predictions; one configuration supplies both tracks in each fold",
            "macro_bcubed_f1": joint_macro,
            "paired_gain_over_one_cluster": bootstrap_paired_difference(joint_cv_f1, one_per_word_f1, words, seed=24)[0],
            "paired_gain_over_one_cluster_word_bootstrap_95ci": bootstrap_paired_difference(joint_cv_f1, one_per_word_f1, words, seed=24)[1],
            "macro_bcubed_word_bootstrap_95ci": bootstrap_word_macro(joint_cv_f1, words, seed=19),
            "dynamics_spearman": joint_rho,
            "dynamics_word_block_bootstrap_95ci": bootstrap_word_rho(
                {w: list(joint_cv_dynamics[w].values()) for w in words}, gold_by_word, words, seed=20
            ),
            "per_word_f1": joint_cv_f1,
            "selected_configs": {w: {"distance_threshold": c[0], "multi_margin": c[1]}
                                 for w, c in joint_configs.items()},
        },
        "resubstitution_and_reference": {
            "full_dev_selected_threshold_0.275_margin_0.08": {
                "macro_bcubed_f1": fixed_f1,
                "dynamics_spearman": fixed_rho,
            },
            "one_cluster_per_word": {
                "macro_bcubed_f1": one_f1,
                "dynamics_spearman": one_rho,
                "word_held_out_macro_bcubed_f1": one_f1,
                "word_held_out_dynamics_spearman": None,
                "note": "This parameter-free baseline has identical per-word predictions in every fold; its held-out macro F1 equals the full-dev per-word macro, and its temporal ranking is constant.",
            },
        },
        "folds": fold_rows,
        "selection_counts": {
            "track_1a": {f"{a:.3f}/{b:.2f}": n for (a, b), n in Counter(
                (r["track_1a_config"]["distance_threshold"], r["track_1a_config"]["multi_margin"])
                for r in fold_rows
            ).items()},
            "track_1b": {f"{a:.3f}/{b:.2f}": n for (a, b), n in Counter(
                (r["track_1b_config"]["distance_threshold"], r["track_1b_config"]["multi_margin"])
                for r in fold_rows
            ).items()},
            "joint": {f"{a:.3f}/{b:.2f}": n for (a, b), n in Counter(
                (r["joint_config"]["distance_threshold"], r["joint_config"]["multi_margin"])
                for r in fold_rows
            ).items()},
        },
        "caveat": "Only ten target words are available. Bootstrap intervals are word-block intervals and are descriptive; the official evaluator was not available for parity testing.",
        "bootstrap_replicates": 1000,
    }
    output_name = "leave_one_word_out_xl_lexeme.json" if ENCODER == "xl-lexeme" else "leave_one_word_out.json"
    result["encoder"] = ENCODER
    output = Path(os.environ.get("SEMEVAL_METRICS_OUTPUT", root / "outputs/metrics" / output_name))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"joint_system_out_of_fold": result["joint_system_out_of_fold"],
                      "track_specific_out_of_fold": result["out_of_fold"],
                      "resubstitution_and_reference": result["resubstitution_and_reference"],
                      "selection_counts": result["selection_counts"]}, indent=2))


if __name__ == "__main__":
    main()


