"""Task 2: induce clusters, then match one cluster to the supplied definition.

All clustering parameters are chosen on training lemmas only in each outer
leave-one-word-out fold. The target lemma's gold labels are used only to score
the final held-out predictions.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from semeval2027.clustering import cluster_usages, encode_xl_lexeme_texts, load_or_extract_xl_lexeme_targets
from semeval2027.data import load_usages
from semeval2027.task2 import cosine_scores, load_task2_data, positive_f1


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".models/huggingface"))
    model = os.environ.get("SEMEVAL_MODEL", str(root / ".models/xl-lexeme"))
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    definitions, gold = load_task2_data(root / "dev.zip", "SV")
    vectors = load_or_extract_xl_lexeme_targets(usages, root / "outputs/cache/embeddings", model)
    words = sorted(definitions)
    gloss = encode_xl_lexeme_texts([f"<t>{w}</t> {definitions[w]}" for w in words], model_name=model)
    gloss /= np.maximum(np.linalg.norm(gloss, axis=1, keepdims=True), 1e-12)
    word_idx = {w: [i for i, u in enumerate(usages) if u.word == w] for w in words}
    y = np.asarray([gold[u.key] for u in usages], dtype=np.int8)
    cfgs = [(t, m) for t in (0.20, 0.225, 0.25, 0.275, 0.30) for m in (0.0, 0.04, 0.08, 0.12)]
    predictions = {}
    details = {}
    for ci, (threshold, margin) in enumerate(cfgs):
        cfg_pred, cfg_detail = {}, {}
        for wi, word in enumerate(words):
            idx = word_idx[word]
            local_usages = [usages[i] for i in idx]
            local_vec = vectors[idx]
            assignments = cluster_usages(local_usages, distance_threshold=threshold,
                                          multi_margin=margin, embeddings=local_vec)
            clusters = sorted(set().union(*assignments.values()))
            sims = {}
            for cluster in clusters:
                members = [j for j, u in enumerate(local_usages) if cluster in assignments[u.key]]
                center = local_vec[members].mean(axis=0)
                center = center / max(np.linalg.norm(center), 1e-12)
                sims[cluster] = float(center @ gloss[wi])
            chosen = max(clusters, key=lambda c: sims[c])
            for usage in local_usages:
                cfg_pred[usage.key] = int(chosen in assignments[usage.key])
            cfg_detail[word] = {"selected_cluster": chosen, "cluster_definition_cosines": sims,
                                "predicted_positive_fraction": float(np.mean([cfg_pred[u.key] for u in local_usages]))}
        predictions[ci], details[ci] = cfg_pred, cfg_detail
        print(f"Scored cluster-match config {ci + 1}/{len(cfgs)} {threshold}/{margin}", flush=True)

    fold_scores, fold_cfgs, fold_rows = {}, {}, []
    for heldout in words:
        train = [w for w in words if w != heldout]

        def train_macro(ci):
            vals = []
            for word in train:
                idx = word_idx[word]
                vals.append(positive_f1(y[idx], [predictions[ci][usages[i].key] for i in idx]))
            return float(np.mean(vals))

        selected = max(range(len(cfgs)), key=train_macro)
        idx = word_idx[heldout]
        fold_scores[heldout] = positive_f1(y[idx], [predictions[selected][usages[i].key] for i in idx])
        fold_cfgs[heldout] = {"threshold": cfgs[selected][0], "multi_margin": cfgs[selected][1]}
        fold_rows.append({"held_out_word": heldout, "selected_config": fold_cfgs[heldout],
                          "training_macro_f1": train_macro(selected), "held_out_f1": fold_scores[heldout],
                          "held_out_cluster_details": details[selected][heldout]})

    all_pos = {w: positive_f1(y[word_idx[w]], np.ones(len(word_idx[w]), dtype=np.int8)) for w in words}
    boot_rng = np.random.default_rng(2017)
    observed = np.asarray([fold_scores[w] for w in words])
    base = np.asarray([all_pos[w] for w in words])
    sample = boot_rng.integers(0, len(words), (10000, len(words)))
    delta = (observed - base)[sample].mean(axis=1)
    result = {
        "task": "SemEval-2027 Task 3 Subtask 2; Swedish target-word-held-out",
        "encoder": "XL-LEXEME",
        "method": "Cluster all word usages with XL-LEXEME, choose the cluster centroid most similar to that word's supplied definition, mark its usages positive. Clustering settings selected on other words only.",
        "macro_f1_word_held_out": float(observed.mean()),
        "per_word_held_out_f1": fold_scores,
        "selected_configs": fold_cfgs,
        "all_positive_macro_f1": float(base.mean()),
        "paired_gain_over_all_positive": float((observed - base).mean()),
        "paired_gain_word_bootstrap_95ci": [float(v) for v in np.quantile(delta, [0.025, 0.975])],
        "folds": fold_rows,
        "candidate_configs": [{"threshold": t, "multi_margin": m} for t, m in cfgs],
        "caveat": "Only ten Swedish target words. Development labels tune clustering settings on nine lemmas per fold; this remains exploratory and is not a leaderboard estimate.",
    }
    out = root / "outputs/metrics/task2_cluster_match_xl_lexeme.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "macro_f1_word_held_out", "all_positive_macro_f1", "paired_gain_over_all_positive",
        "paired_gain_word_bootstrap_95ci", "per_word_held_out_f1", "selected_configs",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
