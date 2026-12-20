"""Run target-word-grouped LOO for the fixed word/character TF-IDF systems."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semeval2027.clustering import _cluster_matrix, context_tfidf
from semeval2027.data import load_gold, load_usages
from semeval2027.metrics import bcubed, transition_scores


THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85,
              0.90, 0.925, 0.95, 0.975, 0.99)
MODES = ("word", "char")


def rho(predicted, reference):
    if len(predicted) < 2:
        return None
    value = spearmanr(predicted, reference).statistic
    return None if np.isnan(value) else float(value)


def main():
    threadpool_limits(limits=4)
    root = ROOT
    usages = load_usages(root / "dev.zip", member="SV/usages.jsonl")
    gold = load_gold(root / "dev.zip", member="SV/subtask1.jsonl")
    words = sorted({u.word for u in usages})
    indices = {w: [i for i, u in enumerate(usages) if u.word == w] for w in words}
    gold_transitions = transition_scores(usages, gold, fractional=True)
    transition_keys = [(r["word"], r["period_from"], r["period_to"]) for r in gold_transitions]
    gold_by_key = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in gold_transitions}
    output = {"validation": "10-fold leave-one-target-word-out; all threshold selection uses the other nine words",
              "threshold_candidates": list(THRESHOLDS), "multi_margin": 0.0, "results": {}}

    for mode in MODES:
        print(f"Preparing {mode} TF-IDF matrices", flush=True)
        matrices = {w: context_tfidf([usages[i] for i in indices[w]], mode=mode) for w in words}
        config_f1, config_rho, config_joint = {}, {}, {}
        by_config_f1, by_config_scores = {}, {}
        for threshold in THRESHOLDS:
            pred = {}
            for word in words:
                local = _cluster_matrix([usages[i] for i in indices[word]], matrices[word],
                                        distance_threshold=threshold, multi_margin=0.0)
                pred.update(local)
            per_word = {w: bcubed({u.key: gold[u.key] for u in usages if u.word == w},
                                  {u.key: pred[u.key] for u in usages if u.word == w})["f1"] for w in words}
            rows = transition_scores(usages, pred, fractional=True)
            scores = {(r["word"], r["period_from"], r["period_to"]): r["score"] for r in rows}
            by_config_f1[threshold] = per_word
            by_config_scores[threshold] = scores

        heldout_f1, heldout_rhos, heldout_joint_f1, heldout_joint_rhos, chosen = {}, {}, {}, {}, {}
        for heldout in words:
            train = [w for w in words if w != heldout]
            train_keys = [k for k in transition_keys if k[0] in train]
            train_rhos = {t: rho([by_config_scores[t][k] for k in train_keys],
                                 [gold_by_key[k] for k in train_keys]) for t in THRESHOLDS}
            best_f1 = max(THRESHOLDS, key=lambda t: (np.mean([by_config_f1[t][w] for w in train]),
                                                     -1 if train_rhos[t] is None else train_rhos[t]))
            best_rho = max(THRESHOLDS, key=lambda t: (-1 if train_rhos[t] is None else train_rhos[t],
                                                       np.mean([by_config_f1[t][w] for w in train])))
            best_joint = max(THRESHOLDS, key=lambda t: (np.mean([by_config_f1[t][w] for w in train]) +
                                                        (-1 if train_rhos[t] is None else train_rhos[t]),
                                                        np.mean([by_config_f1[t][w] for w in train])))
            heldout_f1[heldout] = by_config_f1[best_f1][heldout]
            heldout_rhos[heldout] = {k: by_config_scores[best_rho][k] for k in transition_keys if k[0] == heldout}
            heldout_joint_f1[heldout] = by_config_f1[best_joint][heldout]
            heldout_joint_rhos[heldout] = {k: by_config_scores[best_joint][k] for k in transition_keys if k[0] == heldout}
            chosen[heldout] = {"track_1a_threshold": best_f1, "track_1b_threshold": best_rho,
                               "shared_threshold": best_joint}

        pred_rho = [heldout_rhos[k[0]][k] for k in transition_keys]
        pred_joint_rho = [heldout_joint_rhos[k[0]][k] for k in transition_keys]
        ref_rho = [gold_by_key[k] for k in transition_keys]
        output["results"][mode] = {
            "track_specific": {"macro_bcubed_f1": float(np.mean(list(heldout_f1.values()))),
                               "dynamics_spearman": rho(pred_rho, ref_rho), "per_word_f1": heldout_f1},
            "shared": {"macro_bcubed_f1": float(np.mean(list(heldout_joint_f1.values()))),
                       "dynamics_spearman": rho(pred_joint_rho, ref_rho), "per_word_f1": heldout_joint_f1},
            "selected_thresholds_by_heldout_word": chosen,
        }
        print(mode, output["results"][mode]["track_specific"], output["results"][mode]["shared"], flush=True)

    path = root / "outputs/metrics/task1_tfidf_grouped_loo.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
