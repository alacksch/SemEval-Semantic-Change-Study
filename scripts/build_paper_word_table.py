"""Build a word-level paper analysis table from existing Swedish artifacts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semeval2027.data import load_gold, load_usages
from semeval2027.clustering import cluster_usages, load_or_extract_xl_lexeme_targets
from semeval2027.metrics import bcubed


METRICS = ROOT / "outputs/metrics"
OUT = ROOT / "reports/paper_word_metrics.csv"


def read_json(name: str) -> dict:
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def main() -> None:
    usages = load_usages(ROOT / "dev.zip", member="SV/usages.jsonl")
    gold1 = load_gold(ROOT / "dev.zip", member="SV/subtask1.jsonl")
    task1 = read_json("leave_one_word_out_xl_lexeme.json")
    task2_xl = read_json("task2_xl_lexeme.json")
    task2_qwen = read_json("task2_qwen3_32b.json")
    task2_lora = read_json("task2_qwen3_32b_lora_20261220T002743Z.json")
    task2_audit = read_json("task2_xl_error_audit.json")
    qwen_predictions = {(row["word"], row["sentence_id"]): row["answer"] == "YES"
                        for row in task2_qwen["answers"]}
    lora_predictions = {
        (row["word"], row["sentence_id"]): bool(row["prediction"])
        for fold in task2_lora["folds"] for row in fold["predictions"]
    }

    words = sorted({usage.word for usage in usages})
    vectors = load_or_extract_xl_lexeme_targets(
        usages,
        ROOT / "outputs/cache/embeddings",
        model_name=str(ROOT / ".models/xl-lexeme"),
    )
    indices_by_word = {word: [i for i, usage in enumerate(usages) if usage.word == word]
                       for word in words}
    task1_one_cluster = {}
    task1_cluster_audit = {}
    configs = task1["joint_system_out_of_fold"]["selected_configs"]
    for word in words:
        indices = indices_by_word[word]
        word_usages = [usages[i] for i in indices]
        keys = [usage.key for usage in word_usages]
        gold = {key: gold1[key] for key in keys}
        predicted = {key: {"one_cluster"} for key in keys}
        task1_one_cluster[word] = bcubed(gold, predicted)["f1"]
        config = configs[word]
        assignments = cluster_usages(
            word_usages,
            distance_threshold=float(config["distance_threshold"]),
            multi_margin=float(config["multi_margin"]),
            embeddings=vectors[indices],
        )
        counts = {}
        for labels in assignments.values():
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
        task1_cluster_audit[word] = {
            "cluster_count": len(counts),
            "largest_cluster_share": max(counts.values()) / len(word_usages),
            "multi_assigned_rate": sum(len(labels) > 1 for labels in assignments.values()) / len(word_usages),
        }

    rows = []
    for word in words:
        diag = task2_audit[word]
        word_usages = [usage for usage in usages if usage.word == word]
        gold_positive_rate = diag["positive_rate"]
        all_positive_f1 = 2 * gold_positive_rate / (1 + gold_positive_rate)
        qwen_rate = sum(qwen_predictions[usage.key] for usage in word_usages) / len(word_usages)
        lora_rate = sum(lora_predictions[usage.key] for usage in word_usages) / len(word_usages)
        xl_f1 = task2_xl["per_word_held_out_f1"][word]
        qwen_f1 = task2_qwen["per_word_f1"][word]
        lora_f1 = task2_lora["per_word_f1"][word]
        rows.append({
            "word": word,
            "task1_one_cluster_bcubed_f1": task1_one_cluster[word],
            "task1_xl_shared_bcubed_f1": task1["joint_system_out_of_fold"]["per_word_f1"][word],
            "task1_xl_metric_specific_bcubed_f1": task1["out_of_fold"]["per_word_f1"][word],
            "task1_shared_config_cluster_count": task1_cluster_audit[word]["cluster_count"],
            "task1_shared_config_largest_cluster_share": task1_cluster_audit[word]["largest_cluster_share"],
            "task1_shared_config_multi_assigned_rate": task1_cluster_audit[word]["multi_assigned_rate"],
            "task2_gold_positive_rate": gold_positive_rate,
            "task2_all_positive_f1": all_positive_f1,
            "task2_xl_lexeme_f1": xl_f1,
            "task2_xl_delta_vs_all_positive": xl_f1 - all_positive_f1,
            "task2_xl_predicted_positive_rate": diag["predicted_positive_rate"],
            "task2_xl_false_positives": diag["false_positive_count"],
            "task2_xl_false_negatives": diag["false_negative_count"],
            "task2_qwen_zero_shot_f1": qwen_f1,
            "task2_qwen_delta_vs_all_positive": qwen_f1 - all_positive_f1,
            "task2_qwen_predicted_positive_rate": qwen_rate,
            "task2_qwen_lora_3fold_f1": lora_f1,
            "task2_qwen_lora_delta_vs_all_positive": lora_f1 - all_positive_f1,
            "task2_qwen_lora_predicted_positive_rate": lora_rate,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} words to {OUT.relative_to(ROOT)}")
    print("Task 1 shared configuration beat one cluster on:", ", ".join(
        row["word"] for row in rows
        if row["task1_xl_shared_bcubed_f1"] > row["task1_one_cluster_bcubed_f1"]
    ))


if __name__ == "__main__":
    main()
