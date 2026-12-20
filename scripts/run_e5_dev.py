"""Run/cached multilingual E5-small target embeddings on Swedish development usages."""

import json
import logging
from pathlib import Path

import torch

from semeval2027.clustering import cluster_usages, load_or_extract_transformer_targets
from semeval2027.data import load_gold, load_usages
from semeval2027.experiment import evaluate_assignments, evaluate_dynamics

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    usages, gold = load_usages(root / "dev.zip"), load_gold(root / "dev.zip")
    vectors = load_or_extract_transformer_targets(usages, root / "outputs/cache/embeddings",
                                                 MODEL, batch_size=8, revision=REVISION)
    experiments = []
    for threshold in (0.10, 0.15, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35):
        for margin in (0.0, 0.04, 0.08, 0.12):
            pred = cluster_usages(usages, distance_threshold=threshold, multi_margin=margin, embeddings=vectors)
            wsi = evaluate_assignments(usages, gold, pred)
            temporal = evaluate_dynamics(usages, gold, pred)
            clusters = sum(len({label for u in usages if u.word == word for label in pred[u.key]})
                           for word in sorted({u.word for u in usages}))
            experiments.append({"distance_threshold": threshold, "multi_margin": margin,
                                "multi_assignment_count": sum(len(labels) > 1 for labels in pred.values()),
                                "cluster_count_sum_across_words": clusters,
                                "macro_bcubed": wsi["macro"], "per_word": wsi["per_word"],
                                "spearman": temporal["spearman"], "transitions": temporal["n_transitions"]})
    experiments.sort(key=lambda x: (x["macro_bcubed"]["f1"] + (x["spearman"] or 0)), reverse=True)
    out = root / "outputs/metrics/e5_dev.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL, "model_revision": REVISION, "pooling": "mean final-layer target-overlapping subwords",
                               "usage_count": len(usages), "experiments": experiments}, indent=2, ensure_ascii=False), encoding="utf-8")
    for x in experiments:
        print(x["distance_threshold"], x["multi_margin"], x["cluster_count_sum_across_words"],
              x["multi_assignment_count"], x["macro_bcubed"]["f1"], x["spearman"])


if __name__ == "__main__":
    main()
