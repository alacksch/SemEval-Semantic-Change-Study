# Experiment log

This is the human-readable index for every experiment and diagnostic run in this project. Raw results are preserved under `outputs/metrics/`; do not overwrite them to “clean up” results. The checksum index is generated at `outputs/metrics/experiment_registry.json`.

## Current headline results

All labeled evaluations use the existing Swedish development sample (10 target words, 1,983 usages) unless marked synthetic. The grouped estimates are local and are not official evaluator scores.

| Task/track | Current candidate | Estimate | Reference | Evidence status |
|---|---|---:|---:|---|
| Subtask 1a | XL-LEXEME, track-specific grouped LOO | 0.8219 macro extended BCubed F1 | one cluster 0.7563; paired gain +0.0655, word-bootstrap 95% CI [0.0160, 0.1298] | Promising but selected threshold 0.375 is near upper edge of tested range; shared-system paired gain CI crosses zero. |
| Subtask 1b | XL-LEXEME, track-specific grouped LOO | 0.6332 Spearman | E5 grouped estimates 0.229–0.247 | Promising estimate; ten words only, configuration differs from 1a. |
| Subtask 2 | Qwen3-32B, fixed zero-shot prompt | 0.5704 macro positive F1 | XL-LEXEME 0.5061; all-positive 0.4716 | Promising. Qwen vs XL paired gain +0.0643, CI [-0.0210, 0.1554]; does not isolate model size. |

No combined task score is calculated. No result establishes cross-language generalization. Official metric parity is unverified.

## Subtask 1 experiments

| ID | Experiment | Validation and key result | Artifact(s) | Reproduction / status |
|---|---|---|---|---|
| S1-01 | E5 full-dev threshold × overlap-margin sweep (36 settings) | Resubstitution; selected threshold 0.275, margin 0.08: BCubed 0.7502, Spearman 0.3693. Tuning/evaluation share words. | `outputs/metrics/e5_dev.json` | `python scripts/run_e5_dev.py`; exploratory only. |
| S1-02 | E5 and TF-IDF clustering/feature ablations, including K-means and one-cluster reference | Full development; one-cluster BCubed 0.7563, undefined Spearman. Character TF-IDF agglomerative 0.7513 / 0.1245; word TF-IDF agglomerative 0.6762 / 0.2175; best K-means shown (character, k=2) 0.5901 / 0.2196. | `outputs/metrics/dev_ablation.json` | Historical CLI sweep documented in `README.md`; resubstitution/selection results. |
| S1-03 | Synthetic English TF-IDF clustering comparison | 25 deterministic synthetic lemmas, 7,045 usages; character TF-IDF: BCubed 0.5693, Spearman 0.1067. | `outputs/metrics/synthetic_benchmark.json` | `python scripts/run_synthetic_benchmark.py --encoder tfidf`; external synthetic slice, not natural held-out English. |
| S1-04 | Synthetic English E5 threshold/margin comparison | Same synthetic slice; threshold .275, margin .08: BCubed 0.5686, Spearman 0.1498. Single-label .275: 0.5687 / 0.0783. | `outputs/metrics/synthetic_e5.json` | `python scripts/run_synthetic_benchmark.py --encoder e5`; controlled auxiliary check only. |
| S1-05 | E5 target-word LOO, original primary selection | Track-specific 0.7403 BCubed / 0.2291 Spearman; shared configuration 0.7200 / 0.2221. | `outputs/metrics/leave_one_word_out.json`, `outputs/metrics/leave_one_word_out_e5_run.log` | PowerShell: `$env:SEMEVAL_ENCODER="e5"; python scripts/run_leave_one_word_out.py`; grouped by word. |
| S1-06 | E5 grouped clusterer/configuration comparison | Track-specific 0.7403 / 0.2466; one shared config 0.7203 / 0.2658. This is a separate saved run/protocol from S1-05; retain both. | `outputs/metrics/clusterer_comparison.json`, `outputs/metrics/clusterer_run.log` | `python scripts/run_clusterer_comparison.py`; exploratory narrow comparison. |
| S1-07 | XL-LEXEME target-word LOO, track-specific and shared | Track-specific 0.8219 BCubed (CI [0.7445, 0.8919]) and 0.6332 Spearman (CI [0.4498, 0.7981]); shared 0.7714 / 0.4904. 1a paired gain vs one-cluster +0.0655 [0.0160, 0.1298]; shared paired gain +0.0150 [-0.0471, 0.0931]. | `outputs/metrics/leave_one_word_out_xl_lexeme.json`, `outputs/metrics/leave_one_word_out_xl_lexeme_run.log` | PowerShell: `$env:SEMEVAL_ENCODER="xl-lexeme"; python scripts/run_leave_one_word_out.py`; primary XL grouped result. Checkpoint revision `c9f85c6f05b85bc7c5014b5c23846f4467476263`. |
| S1-08 | XL-LEXEME wider-threshold sensitivity | Track-specific 0.7809 / 0.5718; shared 0.7589 / 0.6373. This changes selection grid and is exploratory, not independent confirmation. | `outputs/metrics/leave_one_word_out_xl_lexeme_wide_thresholds.json` | `scripts/run_leave_one_word_out.py` with wide candidate grid; see artifact configuration. |
| S1-09 | Linkage-method comparison for 1a | Best reported wide-grid estimate 0.7809 vs original XL result 0.8219; paired gain over one-cluster +0.0245. No supported improvement. | `outputs/metrics/task1a_linkage_comparison.json` | `python scripts/run_task1a_linkage_comparison.py`; grouped but exploratory. |
| S1-10 | Centroid-shift feature for 1b | Spearman 0.63357 vs original JSD-only 0.63316; negligible point difference, no demonstrated gain. | `outputs/metrics/task1b_centroid_shift.json` | `python scripts/run_task1b_centroid_shift.py`; same outer held-out words and tuned alpha. |

## Subtask 2 experiments

| ID | Experiment | Validation and key result | Artifact(s) | Reproduction / status |
|---|---|---|---|---|
| S2-01 | All-positive and all-negative references | LOO all-positive 0.47163 macro positive F1; all-negative 0.0000. | Recorded in each Task 2 model result, especially `task2_xl_lexeme.json`. | No fitting; essential reference. |
| S2-02 | E5 usage-definition cosine threshold | LOO 0.47163, same as all-positive; full-dev selected threshold at grid edge -0.1. | `outputs/metrics/task2_e5.json` | PowerShell: `$env:SEMEVAL_ENCODER="e5"; python scripts/run_task2_xl_lexeme.py`; no gain. |
| S2-03 | XL-LEXEME marked usage-definition cosine threshold | LOO 0.50612; paired gain vs all-positive +0.03449, CI [-0.08384, 0.15048]. | `outputs/metrics/task2_xl_lexeme.json` | `python scripts/run_task2_xl_lexeme.py`; current embedding baseline. XL revision above. |
| S2-04 | XL-LEXEME prompt/input variants | Current marked gloss 0.50612; plain prefix 0.46975; natural sense sentence 0.47124; definition-only 0.46949; unmarked usage 0.46981. | `outputs/metrics/task2_xl_prompt_variants.json` | `python scripts/run_task2_xl_prompt_variants.py`; no variant improvement. |
| S2-05 | Qualitative XL error audit | Examines error patterns, including broad/contextually different usages relative to narrow glosses; not a separate score comparison. | `outputs/metrics/task2_xl_error_audit.json` | `python scripts/audit_task2_xl_errors.py`; qualitative, labels inspected. |
| S2-06 | Multilingual NLI entailment | LOO macro F1 0.45448, below all-positive 0.47163. | `outputs/metrics/task2_nli.json` | `python scripts/run_task2_nli.py`; no improvement. |
| S2-07 | NLI hypothesis formulations | Target-marked sense statement 0.46894; paired gain over all-positive -0.00269. | `outputs/metrics/task2_nli_hypothesis_variants.json` | `python scripts/run_task2_nli_hypothesis_variants.py`; no demonstrated improvement. |
| S2-08 | XL-LEXEME pairwise logistic classifier | Nested word-held-out macro F1 0.46565; gain vs all-positive -0.00598. | `outputs/metrics/task2_pair_classifier_xl_lexeme.json` | `python scripts/run_task2_pair_classifier.py`; no improvement. |
| S2-09 | Cluster-to-definition matching | Macro F1 0.36155; paired gain vs all-positive -0.11008. | `outputs/metrics/task2_cluster_match_xl_lexeme.json` | `python scripts/run_task2_cluster_match.py`; clustering loses to direct cosine. |
| S2-10 | Scandinavian EmbeddingGemma encoder | Macro F1 0.44951; gain vs all-positive -0.02212. | `outputs/metrics/task2_scandi_embeddinggemma.json` | `python scripts/run_task2_scandi.py`; checkpoint revision `9f3307b9f601db564a9190cb475324d128dcfe86`; no improvement. |
| S2-11 | Within-word percentile calibration | Macro F1 0.47335, gain vs baseline +0.00172; raw XL threshold comparison 0.50612. | `outputs/metrics/task2_percentile_calibration.json` | `python scripts/run_task2_percentile_calibration.py`; does not improve raw threshold result. |
| S2-12 | XL/EmbeddingGemma score blend | Fixed 75% XL point estimate 0.50891; paired gain over XL +0.00279, CI [-0.0331, 0.0351]. Fold-selected blend 0.49606. Fixed weight is post-hoc; neither is supported as a gain. | `outputs/metrics/task2_score_ensemble.json` | `python scripts/run_task2_score_ensemble.py`; keep post-hoc label attached. |
| S2-13 | Nested threshold-policy robustness | LOO ordinary 0.50612, nested threshold/fallback 0.46848; leave-two-out ordinary 0.50115, nested 0.46678. All paired-gain intervals vs baseline include zero; no independent replication. | `outputs/metrics/task2_nested_threshold_robustness.json` | `python scripts/run_task2_nested_threshold_robustness.py`; uses cached usage scores. |
| S2-14 | Qwen3-32B zero-shot generative classifier | 0.57039 macro F1; vs all-positive +0.09876 [0.02871, 0.18843]; vs XL +0.06427 [-0.02097, 0.15542]. 1,983 deterministic responses, zero invalid. | `outputs/metrics/task2_qwen3_32b.json`, `outputs/metrics/task2_qwen3_32b_comparison.json` | `modal run scripts/run_task2_qwen3_32b_modal.py`; H100 BF16, pinned revision `9216db5781bf21249d130ec9da846c4624c16137`. Promising exploratory result; size effect not isolated. |
| S2-15 | Full-data Qwen3-32B QLoRA LOO runtime attempt | Incomplete: 0/10 folds; no score. H100 model load succeeded, but first fold was still training after ~30 minutes (1,838 training rows), so the run was stopped before producing predictions. This is a compute outcome, not a negative model result. | `outputs/metrics/task2_qwen3_32b_lora_full_data_incomplete.json` | Modal app `ap-qMOjb6egYV3nf7RJeWLZ3p`; stopped for runtime efficiency. Replaced by smaller fixed cap experiment below. |
| S2-16 | Qwen3-32B QLoRA with cap 48 (proposed) | Superseded before launch by the cap-8, three-group comparison S2-19; no metric artifact. | None | Planned ten-fold version was not run. |
| S2-17 | Full-corpus QLoRA runtime attempt | Incomplete: 50/992 batches, mean training loss 0.4688 at stop; no adapter saved and no validation metric. Stopped because measured pace projected a long run. | `outputs/metrics/task2_qwen3_32b_lora_full_corpus_incomplete.json` | Modal app `ap-oZclSn1B76VxvPQ8UWwGlm`; this is not evidence for or against generalization. |
| S2-18 | Qwen3-32B QLoRA quick full-corpus fit | Stopped before model loading/training (0 batches, no score or adapter) because an all-words fit would not support a held-out comparison. | `outputs/metrics/task2_qwen3_32b_lora_quick_full_fit_incomplete.json` | Modal app `ap-b0mA3KzAjNiltvfUEt7KQm`; no model-performance result. |
| S2-19 | Qwen3-32B QLoRA grouped comparison | **0.50036** macro positive F1, word bootstrap 95% CI [0.3532, 0.6538]. Paired gain vs all-positive +0.02873 [-0.08378, 0.15727]; vs XL-LEXEME -0.00576 [-0.09775, 0.07783]; vs zero-shot Qwen -0.07003 [-0.13697, -0.00950]. Zero invalid outputs. This setup is a demonstrated regression vs zero-shot Qwen on these 10 words; evidence is exploratory because CV used 3 groups and a small cap. H200 wall time was about 23 minutes. PEFT 0.17.1 emitted a stale-config warning after adapter unload; its unload path removes LoRA modules without merging, and follow-up code now clears the leftover config attribute before the next fold. | `outputs/metrics/task2_qwen3_32b_lora_20261220T002743Z.json`, `outputs/metrics/task2_qwen3_32b_lora_20261220T002743Z.partial.json`, `outputs/metrics/task2_qwen3_32b_lora_20261220T002743Z.run.log`, `outputs/metrics/task2_qwen3_32b_lora_comparison.csv` | `modal run scripts/run_task2_qwen3_32b_lora_modal.py`; H200; Qwen revision `9216db5781bf21249d130ec9da846c4624c16137`; 3 grouped folds (4/3/3 words), cap 8 per training word/label, 1 epoch. Keep zero-shot Qwen as the better supported Qwen candidate. |
| S2-20 | Final sampled QLoRA adapter fit | Incomplete: model loaded on H200, but run was stopped before any adapter checkpoint or score was saved because a full-data fit would add no held-out research evidence. | `outputs/metrics/task2_qwen3_32b_lora_final_fit_incomplete.json` | Modal app `ap-h8DZYclkfSCVLCIsYy7CIo`; no final adapter produced. |

## Pipeline, data, and compute diagnostics

These artifacts are retained because they document the process even though they are not predictive-performance experiments:

- Data/source download attempts: `data/raw/download_attempts.json`; archive inventory and hashes: `data/manifests/dataset_manifest.json`.
- Model download/load checks: `outputs/metrics/xl_download.log`, `xl_download.err`, `xl_model_check.log`; Scandi model retrieval code and logs are identified by the artifact registry.
- Runtime/import profiling: `outputs/metrics/requests_importtime.log`, `torch_importtime.log`, `transformers_importtime.log`, and `transformers_importtime_4.log`.
- `outputs/metrics/clusterer_run.log` and `xl_model_check.log` are empty; they are listed rather than treated as successful experiment evidence.
- `outputs/metrics/experiment_registry.json` lists each metric artifact/log with byte count and SHA-256. Regenerate after any new run with `python scripts/build_experiment_registry.py`.

## Record-keeping rules for future runs

1. Give every new run a unique ID and never overwrite a prior metric artifact. Save new JSON under `outputs/metrics/` with task, dataset/split, model ID and immutable revision, code/config hash, inference settings, validation unit, per-word scores, uncertainty, and baseline deltas.
2. Save the exact command and stdout/stderr log beside the metrics. For remote Modal runs, include GPU type, precision, package versions, Modal app/run ID, and whether compute failed before or after GPU allocation.
3. Keep raw predictions and aggregate metrics separate. Never include gold labels in remote inference payloads.
4. Update the tables above and regenerate the checksum index after each completed experiment. Mark exploratory/post-hoc analyses explicitly.
5. Treat score artifacts as estimates unless the official evaluator and matching test split have been verified.

## Reproduction checks

```powershell
python scripts/build_experiment_registry.py
python scripts/summarize_task2_qwen3_32b.py
pytest -q
```

## Paper analysis artifact

The paper's per-word Task 1 and Task 2 tables and the Task 1 cluster-structure diagnostics are generated from the saved development predictions and cached XL-LEXEME representations by `scripts/build_paper_word_table.py`. This is an analysis-only step: it does not fit or retrain a model. Reproduce it from the repository root with:

```powershell
python scripts/build_paper_word_table.py
```

The output is `reports/paper_word_metrics.csv`; the manuscript source is `reports/semeval_paper.tex`. No public Git remote is configured in this workspace, so the paper should not claim a public code URL until one is established.

The Task 1 word and character TF-IDF baselines now also have grouped LOO estimates. Reproduce them with `python scripts/run_task1_tfidf_grouped_loo.py`; saved results are in `outputs/metrics/task1_tfidf_grouped_loo.json`. The fixed margin is zero, and thresholds are selected from the recorded grid using training words only. The synthetic slice scripts now add a one-cluster baseline to both TF-IDF and E5 result artifacts; rerun with `python scripts/run_synthetic_benchmark.py --encoder tfidf` and `python scripts/run_synthetic_benchmark.py --encoder e5`.
