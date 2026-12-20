"""Index every saved experiment artifact with size and SHA-256 provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs/metrics"
OUT = METRICS / "experiment_registry.json"

SCRIPT_MAP = {
    "clusterer_comparison.json": "scripts/run_clusterer_comparison.py",
    "dev_ablation.json": "python -m semeval2027.cli sweep (historical command; see README)",
    "e5_dev.json": "scripts/run_e5_dev.py",
    "leave_one_word_out.json": "scripts/run_leave_one_word_out.py (SEMEVAL_ENCODER=e5)",
    "leave_one_word_out_e5_run.log": "scripts/run_leave_one_word_out.py (SEMEVAL_ENCODER=e5)",
    "leave_one_word_out_xl_lexeme.json": "scripts/run_leave_one_word_out.py (SEMEVAL_ENCODER=xl-lexeme)",
    "leave_one_word_out_xl_lexeme_run.log": "scripts/run_leave_one_word_out.py (SEMEVAL_ENCODER=xl-lexeme)",
    "leave_one_word_out_xl_lexeme_wide_thresholds.json": "scripts/run_leave_one_word_out.py (wide threshold exploratory config)",
    "synthetic_benchmark.json": "scripts/run_synthetic_benchmark.py --encoder tfidf",
    "synthetic_e5.json": "scripts/run_synthetic_benchmark.py --encoder e5",
    "task1a_linkage_comparison.json": "scripts/run_task1a_linkage_comparison.py",
    "task1b_centroid_shift.json": "scripts/run_task1b_centroid_shift.py",
    "task2_cluster_match_xl_lexeme.json": "scripts/run_task2_cluster_match.py",
    "task2_e5.json": "scripts/run_task2_xl_lexeme.py (SEMEVAL_ENCODER=e5)",
    "task2_nested_threshold_robustness.json": "scripts/run_task2_nested_threshold_robustness.py",
    "task2_nli_hypothesis_variants.json": "scripts/run_task2_nli_hypothesis_variants.py",
    "task2_nli.json": "scripts/run_task2_nli.py",
    "task2_pair_classifier_xl_lexeme.json": "scripts/run_task2_pair_classifier.py",
    "task2_percentile_calibration.json": "scripts/run_task2_percentile_calibration.py",
    "task2_qwen3_32b.json": "scripts/run_task2_qwen3_32b_modal.py",
    "task2_qwen3_32b_lora_20261220T002743Z.json": "modal run scripts/run_task2_qwen3_32b_lora_modal.py (3 grouped folds, H200, cap 8)",
    "task2_qwen3_32b_lora_20261220T002743Z.partial.json": "modal run scripts/run_task2_qwen3_32b_lora_modal.py (fold checkpoint)",
    "task2_qwen3_32b_lora_20261220T002743Z.run.log": "Modal app logs ap-I2XhjAAcjuytfXf6SxfUOf",
    "task2_qwen3_32b_lora_comparison.csv": "derived per-word comparison from S2-19 JSON artifacts",
    "task2_qwen3_32b_comparison.json": "scripts/summarize_task2_qwen3_32b.py",
    "task2_scandi_embeddinggemma.json": "scripts/run_task2_scandi.py",
    "task2_score_ensemble.json": "scripts/run_task2_score_ensemble.py",
    "task2_xl_error_audit.json": "scripts/audit_task2_xl_errors.py",
    "task2_xl_lexeme.json": "scripts/run_task2_xl_lexeme.py",
    "task2_xl_prompt_variants.json": "scripts/run_task2_xl_prompt_variants.py",
}

NOTES = {
    "leave_one_word_out.json": "Primary E5 grouped-CV baseline; keep distinct from the similarly named summary variants.",
    "leave_one_word_out_xl_lexeme.json": "Primary XL-LEXEME grouped-CV artifact; track-specific and joint results are both saved.",
    "leave_one_word_out_xl_lexeme_wide_thresholds.json": "Exploratory wider-threshold sensitivity; weaker assignment estimate than original grid.",
    "task1a_linkage_comparison.json": "No supported improvement over the original XL-LEXEME setting.",
    "task1b_centroid_shift.json": "Tiny point change over JSD-only; not evidence of improvement.",
    "task2_nested_threshold_robustness.json": "Nested fallback failed to preserve the raw threshold point gain; same ten words reused.",
    "task2_qwen3_32b.json": "Promising zero-shot result; gold labels are local only; one ten-word sample and one prompt.",
    "task2_qwen3_32b_comparison.json": "Paired word-level comparison; Qwen vs XL interval includes zero.",
    "task2_qwen3_32b_lora_20261220T002743Z.json": "Three-fold grouped QLoRA estimate; 0.5004 macro F1 and lower than zero-shot Qwen by 0.0700 (paired word-bootstrap 95% CI [-0.1370, -0.0095]); exploratory and not an official scorer result.",
    "task2_qwen3_32b_lora_comparison.csv": "Per-word S2-19 comparison with zero-shot Qwen and XL-LEXEME.",
    "task2_score_ensemble.json": "Fixed 0.75 XL blend is post-hoc; fold-selected blend did not beat XL-LEXEME.",
    "task2_xl_error_audit.json": "Qualitative error analysis, not an independent experiment.",
    "clusterer_run.log": "Empty log; retained as an artifact, not a usable result record.",
    "xl_model_check.log": "Empty check log; retained for completeness.",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_value(data: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if data.get(name) is not None:
            return data[name]
    return None


def headline_metrics(data: Any) -> list[dict[str, Any]]:
    wanted = ("macro_bcubed_f1", "positive_f1_macro_word_held_out", "macro_f1_word_held_out",
              "macro_f1", "dynamics_spearman", "spearman", "paired_gain_over_all_positive",
              "paired_gain_vs_all_positive", "paired_gain_vs_xl_lexeme", "gain_vs_all_positive",
              "one_cluster_macro_f1", "fold_selected_ensemble")
    found: list[dict[str, Any]] = []

    def visit(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                path = f"{prefix}.{key}" if prefix else key
                low = key.lower()
                if isinstance(value, (int, float)) and any(term in low for term in wanted):
                    found.append({"metric": path, "value": value})
                elif isinstance(value, dict) and not any(skip in low for skip in (
                    "per_word", "fold", "answers", "invalid_answers", "selected_configs"
                )):
                    visit(value, path)

    visit(data)
    return found[:30]


def main() -> None:
    artifacts = []
    files = sorted(p for p in METRICS.iterdir() if p.is_file() and p != OUT)
    for path in files:
        record: dict[str, Any] = {
            "artifact": path.relative_to(ROOT).as_posix(),
            "kind": path.suffix.lstrip(".") or "file",
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "reproduction": SCRIPT_MAP.get(path.name),
            "note": NOTES.get(path.name),
        }
        if path.suffix.lower() == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    record.update({
                        "task_or_dataset": first_value(data, ("task", "dataset")),
                        "model": first_value(data, ("model", "encoder")),
                        "model_revision": data.get("model_revision"),
                        "validation": data.get("validation"),
                        "headline_metrics": headline_metrics(data),
                    })
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                record["parse_error"] = str(exc)
        artifacts.append(record)

    raw_attempts = ROOT / "data/raw/download_attempts.json"
    if raw_attempts.exists():
        artifacts.append({
            "artifact": raw_attempts.relative_to(ROOT).as_posix(),
            "kind": "json",
            "bytes": raw_attempts.stat().st_size,
            "sha256": sha256(raw_attempts),
            "reproduction": "scripts/inspect_datasets.py (download attempt ledger)",
            "note": "Failed HTTP 302 direct-download attempts; source archives are separately retained.",
        })

    out = {
        "schema_version": 1,
        "purpose": "Complete index of saved outputs/metrics artifacts. Raw JSON/logs remain the source records; this file records paths, checksums, and selected metadata.",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Indexed {len(artifacts)} artifacts -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
