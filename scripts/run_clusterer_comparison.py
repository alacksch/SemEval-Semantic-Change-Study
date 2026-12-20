"""Compare clustering choices with target-word-grouped CV on Swedish dev.

The evaluation labels select a configuration only on the training words in
each fold. Each selected configuration is then scored on one unseen target
word. This is an exploratory development experiment, not a leaderboard score.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from semeval2027.clustering import cluster_usages, load_or_extract_transformer_targets
from semeval2027.data import load_gold, load_usages
from semeval2027.metrics import bcubed, transition_scores

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def rho(pred, gold):
    if len(pred) < 2 or np.ptp(pred) == 0 or np.ptp(gold) == 0:
        return None
    return float(spearmanr(pred, gold).statistic)


def main():
    threadpool_limits(limits=4)
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    usages = load_usages(root / "dev.zip")
    gold = load_gold(root / "dev.zip")
    vectors = load_or_extract_transformer_targets(
        usages, root / "outputs/cache/embeddings", MODEL, revision=REVISION
    )
    words = sorted({u.word for u in usages})
    indices = defaultdict(list)
    for i, u in enumerate(usages):
        indices[u.word].append(i)

    # Keep the first comparison focused on the selected agglomerative method:
    # threshold and overlap are the main tunable decisions. K-means is already
    # represented by the fixed-k dev ablation and can be added as a follow-up.
    configs = [{"method": "agglomerative", "threshold": t, "margin": m, "k": None}
               for t in (0.20, 0.225, 0.25, 0.275, 0.30) for m in (0.0, 0.08)]
    per_config = {}
    dynamics = {}
    gold_rows = transition_scores(usages, gold, fractional=True)
    keys = [(r["word"], r["period_from"], r["period_to"]) for r in gold_rows]
    gold_by_key = {k: r["score"] for k, r in zip(keys, gold_rows)}

    for ci, cfg in enumerate(configs):
        pred = {}
        for word in words:
            idx = indices[word]
            pred.update(cluster_usages(
                [usages[i] for i in idx],
                distance_threshold=cfg["threshold"] or 0.275,
                multi_margin=cfg["margin"], embeddings=vectors[idx],
                method=cfg["method"], n_clusters=cfg["k"] or 4,
            ))
        per_config[ci] = {
            word: bcubed(
                {u.key: gold[u.key] for u in usages if u.word == word},
                {u.key: pred[u.key] for u in usages if u.word == word},
            )["f1"] for word in words
        }
        rows = transition_scores(usages, pred, fractional=True)
        dynamics[ci] = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in rows}
        print(f"Scored {ci + 1}/{len(configs)}: {cfg}", flush=True)

    fold_results = []
    heldout_f1, heldout_scores, joint_f1, joint_scores = {}, {}, {}, {}
    for heldout in words:
        train = [w for w in words if w != heldout]
        train_keys = [k for k in keys if k[0] in train]
        candidates = list(range(len(configs)))

        # 1a and 1b selection are reported separately as diagnostics.
        f1_choice = max(candidates, key=lambda i: np.mean([per_config[i][w] for w in train]))
        rho_choice = max(candidates, key=lambda i: (
            -1 if rho([dynamics[i][k] for k in train_keys], [gold_by_key[k] for k in train_keys]) is None
            else rho([dynamics[i][k] for k in train_keys], [gold_by_key[k] for k in train_keys])
        ))
        # One configuration selected for both tracks provides a single-system
        # diagnostic. Joint objective matches the earlier exploratory CV rule.
        joint_choice = max(candidates, key=lambda i: (
            np.mean([per_config[i][w] for w in train]) +
            (-1 if rho([dynamics[i][k] for k in train_keys], [gold_by_key[k] for k in train_keys]) is None
             else rho([dynamics[i][k] for k in train_keys], [gold_by_key[k] for k in train_keys])),
            np.mean([per_config[i][w] for w in train]),
        ))
        heldout_f1[heldout] = per_config[f1_choice][heldout]
        fold_keys = [k for k in keys if k[0] == heldout]
        heldout_scores.update({k: dynamics[rho_choice][k] for k in fold_keys})
        joint_f1[heldout] = per_config[joint_choice][heldout]
        joint_scores.update({k: dynamics[joint_choice][k] for k in fold_keys})
        fold_results.append({
            "held_out_word": heldout,
            "track_1a_config": configs[f1_choice],
            "track_1a_f1": heldout_f1[heldout],
            "track_1b_config": configs[rho_choice],
            "track_1b_training_spearman": rho(
                [dynamics[rho_choice][k] for k in train_keys], [gold_by_key[k] for k in train_keys]
            ),
            "joint_config": configs[joint_choice],
            "joint_f1": joint_f1[heldout],
        })

    score_keys = list(keys)
    result = {
        "dataset": "Swedish dev; target-word-grouped leave-one-word-out",
        "model": MODEL,
        "model_revision": REVISION,
        "configuration_count": len(configs),
        "selection": "For each held-out lemma, choose configurations using only the other nine lemmas; separate track diagnostics and one joint configuration.",
        "track_specific_out_of_fold": {
            "macro_bcubed_f1": float(np.mean(list(heldout_f1.values()))),
            "dynamics_spearman": rho([heldout_scores[k] for k in score_keys], [gold_by_key[k] for k in score_keys]),
            "per_word_f1": heldout_f1,
        },
        "single_joint_system_out_of_fold": {
            "macro_bcubed_f1": float(np.mean(list(joint_f1.values()))),
            "dynamics_spearman": rho([joint_scores[k] for k in score_keys], [gold_by_key[k] for k in score_keys]),
            "per_word_f1": joint_f1,
        },
        "folds": fold_results,
        "configurations": configs,
        "caveat": "Only ten Swedish target words; results are exploratory and do not establish leaderboard performance.",
    }
    out = root / "outputs/metrics/clusterer_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("track_specific_out_of_fold", "single_joint_system_out_of_fold")}, indent=2))


if __name__ == "__main__":
    main()
