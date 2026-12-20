"""Evaluate on a deterministic, sense-stratified slice of the synthetic English set."""

import json
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path

from semeval2027.data import Usage
from semeval2027.clustering import cluster_usages, load_or_extract_transformer_targets
from semeval2027.experiment import evaluate_assignments, evaluate_dynamics

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def load_slice(sentences_zip: Path, per_sense_count: int = 5):
    groups = defaultdict(list)
    with zipfile.ZipFile(sentences_zip) as archive:
        for name in archive.namelist():
            if name.endswith(".jsonl") and name.startswith("generated_sentences/"):
                try:
                    sense_count = int(name.split("/")[1].split("_")[0])
                except ValueError:
                    continue
                if 2 <= sense_count <= 6:
                    groups[sense_count].append(name)
        selected = [name for count in range(2, 7) for name in sorted(groups[count])[:per_sense_count]]
        usages, gold = [], {}
        invalid_offsets = 0
        for name in selected:
            lemma = Path(name).stem
            for i, line in enumerate(archive.read(name).decode("utf-8").splitlines()):
                row = json.loads(line)
                if row["start"] < 0 or row["end"] <= row["start"] or row["end"] > len(row["text"]):
                    invalid_offsets += 1
                    continue
                usage = Usage(lemma, f"{lemma}:{i}", row["text"], str(row["year"]), row["year"],
                              int(row["start"]), int(row["end"]), row.get("pos"))
                usages.append(usage)
                gold[usage.key] = {str(row["sense_id"])}
    return usages, gold, selected, invalid_offsets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["tfidf", "e5"], default="tfidf")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive_path = root / "sentences.zip"
    usages, gold, selected, invalid_offsets = load_slice(archive_path)
    vectors = load_or_extract_transformer_targets(usages, root / "outputs/cache/embeddings",
                                                  MODEL, batch_size=8, revision=REVISION) if args.encoder == "e5" else None
    results = {"dataset": "Zenodo 10.5281/zenodo.21703081 (synthetic; separate from competition dev)",
               "encoder": args.encoder, "model_revision": REVISION if args.encoder == "e5" else None,
               "words": len(selected), "usages": len(usages), "invalid_offset_rows_excluded": invalid_offsets,
               "sampled_sense_count_groups": [2,3,4,5,6],
               "word_selection": selected, "experiments": []}
    one_cluster = {usage.key: {"one_cluster"} for usage in usages}
    results["experiments"].append({
        "features": "one_cluster_baseline", "distance_threshold": None,
        "multi_margin": 0.0, "multi_assignment_count": 0,
        "wsi": evaluate_assignments(usages, gold, one_cluster), "dynamics": None,
    })
    configs = [("word", 0.225, 0.0), ("word", 0.275, 0.0), ("word", 0.275, 0.08)] if args.encoder == "e5" else [("word", 0.99, 0.0), ("char", 0.975, 0.0), ("word_char", 0.97, 0.0)]
    for mode, threshold, margin in configs:
        predictions = cluster_usages(usages, mode, threshold, margin, embeddings=vectors)
        results["experiments"].append({"features": mode, "distance_threshold": threshold, "multi_margin": margin,
                                       "multi_assignment_count": sum(len(labels) > 1 for labels in predictions.values()),
                                       "wsi": evaluate_assignments(usages, gold, predictions),
                                       "dynamics": evaluate_dynamics(usages, gold, predictions)["spearman"]})
    output = root / "outputs/metrics/synthetic_benchmark.json" if args.encoder == "tfidf" else root / "outputs/metrics/synthetic_e5.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"words": results["words"], "usages": results["usages"],
                      "summary": [{"encoder": args.encoder, "features": x["features"], "threshold": x["distance_threshold"], "margin": x["multi_margin"],
                                   "macro_bcubed_f1": x["wsi"]["macro"]["f1"], "spearman": x["dynamics"]}
                                  for x in results["experiments"]]}, indent=2))


if __name__ == "__main__":
    main()
