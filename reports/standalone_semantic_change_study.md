# A Small-Data Study of Contextual Embeddings for Sense Assignment, Semantic Change, and Definition-Conditioned Usage Detection

**Status:** manuscript-style internal research report; not a claim of official SemEval results or a publication-ready submission.  
**Data:** existing Swedish development set (10 target words, 1,983 usages) and a small deterministic synthetic English slice (25 lemmas). No additional labeled data were collected.

## Abstract

We evaluate frozen multilingual contextual encoders and simple clustering/classification methods on three related lexical-semantic tasks: word sense assignment (Subtask 1a), ranking temporal sense-distribution change (Subtask 1b), and definition-conditioned usage classification (Subtask 2). The primary validation unit is the target word. XL-LEXEME with target-marked contextual representations obtains 0.822 macro extended-BCubed F1 in track-specific leave-one-word-out (LOO) evaluation for Subtask 1a (one-cluster reference: 0.756), and a Spearman correlation of 0.633 for Subtask 1b. A shared-configuration diagnostic yields 0.771 BCubed F1 and 0.490 Spearman, exposing a selection tradeoff. In Subtask 2, zero-shot Qwen3-32B classification obtains 0.570 macro positive-class F1, compared with 0.506 for thresholded XL-LEXEME and 0.472 for the all-positive baseline. Its paired word-bootstrap gain over all-positive is +0.099 [0.029, 0.188], while its paired difference from XL-LEXEME is +0.064 [-0.021, 0.155]. This is a promising single-sample result, not evidence that parameter count caused the gain or that it will generalize across languages. A nested threshold fallback policy and leave-two-words-out sensitivity analysis did not establish a thresholding gain. All intervals are based on only ten words and are coarse. Official scorer parity is unverified.

## Research questions

1. Does XL-LEXEME provide useful target-word-held-out sense assignments and temporal change rankings compared with simple references?
2. Does cosine matching between an XL-LEXEME usage representation and a supplied definition improve Subtask 2 over an all-positive classifier?
3. How sensitive are the observed results to target-word selection, metric-specific tuning, threshold selection, and the limited sample size?

## Data and evaluation design

The labeled data are the supplied Swedish development set: 1,983 usages for ten lemmas (`dumpa`, `exportera`, `fru`, `fröken`, `förort`, `herre`, `kvinna`, `motiv`, `skär`, `suga`). The task metrics are evaluated separately. For Subtask 1a, local extended BCubed F1 is calculated per word and macro-averaged. For Subtask 1b, local Jensen–Shannon divergence scores between adjacent observed periods are evaluated with Spearman correlation over 65 word-period transitions. For Subtask 2, positive-class F1 is calculated per word and macro-averaged.

Target-word-grouped LOO is used as the primary estimate: settings for a held-out word are selected using the remaining words. Word-level bootstrap intervals resample the ten words, not individual usages. Because there are only ten groups, intervals are descriptive and unstable; they are not evidence of precise population-level uncertainty. Subtask 2 additionally uses all 45 leave-two-words-out pairs as a sensitivity analysis, with each word's score averaged across the nine pairs in which it is held out. This reuses the same words and is not an independent test set. Full-development results, where included, are resubstitution and exploratory only.

## Systems

### Subtask 1

XL-LEXEME is frozen. The target span is marked in its input and contextual target representations are used to cluster all periods jointly for each word with average-linkage agglomerative clustering on cosine distance. A threshold controls cluster granularity. For 1a, the grouped-validation search selects the threshold by training-word macro BCubed F1, with training dynamics Spearman as a tie-breaker. For 1b, it selects the threshold/multi-assignment margin by training-transition Spearman, with training-word BCubed F1 as a tie-breaker. These are metric-specific diagnostics, not one jointly selected system. A one-cluster-per-word reference is used for 1a. It has constant predicted dynamics, so 1b Spearman is undefined.

The primary 1b distributions assign each usage's total weight equally across its predicted labels. The local scorer uses base-2 JSD without pseudocount smoothing between consecutive observed period labels. These choices follow the local implementation; official evaluator parity for overlapping BCubed, fractional memberships, period handling, and aggregation has not been verified.

### Subtask 2

The XL-LEXEME method encodes each target-marked usage and its supplied gloss, computes cosine similarity, and selects a global threshold using training words only. All-positive prediction is the baseline. Additional exploratory comparisons include E5 cosine, multilingual NLI, a pair classifier, cluster-to-definition matching, a Scandinavian-focused embedding model, prompt variations, percentile calibration, a score blend, and a zero-shot Qwen3-32B generative classifier. The Qwen system uses one fixed English instruction, a Swedish definition, and the sentence with the exact target span marked; it returns a deterministic YES/NO label. It has no task-label training or threshold fitting. The Qwen comparison uses the same target-word groups and F1 metric as XL-LEXEME, but is a different model and decision family. A nested decision rule was tested for XL-LEXEME: use a learned threshold only when inner LOO predicts a gain over all-positive, otherwise fall back to all-positive.

## Results

### Subtask 1a: sense assignment

| System/evaluation | Macro extended BCubed F1 | Word-bootstrap 95% interval | Paired gain over one-cluster | Paired gain interval |
|---|---:|---:|---:|---:|
| One cluster per word, full development reference | 0.7563 | — | — | — |
| XL-LEXEME, track-specific LOO | **0.8219** | [0.7445, 0.8919] | +0.0655 | [0.0160, 0.1298] |
| XL-LEXEME, shared-configuration LOO diagnostic | 0.7714 | [0.7070, 0.8348] | +0.0150 | [-0.0471, 0.0931] |

Track-specific LOO per-word F1: `dumpa` 0.890; `exportera` 0.981; `fru` 0.887; `fröken` 0.822; `förort` 0.804; `herre` 0.857; `kvinna` 0.787; `motiv` 0.963; `skär` 0.606; `suga` 0.622. Track-specific LOO selected distance threshold 0.375 and zero overlap margin in all ten folds. This threshold is near the upper end of the tested range (maximum 0.40), so the setting merits a broader, prespecified sensitivity check. The observed track-specific gain should be treated as exploratory pending independent confirmation. The same shared configuration is substantially closer to the one-cluster baseline and its paired interval includes zero.

### Subtask 1b: temporal change ranking

| System/evaluation | Spearman | Word-block bootstrap 95% interval |
|---|---:|---:|
| XL-LEXEME, track-specific LOO diagnostic | **0.6332** | [0.4498, 0.7981] |
| XL-LEXEME, shared-configuration LOO diagnostic | 0.4904 | [0.1622, 0.6834] |
| Full-development XL-LEXEME selected setting (resubstitution) | 0.3693 | — |

Track-specific per-word LOO F1 is shown above because the local saved artifact records per-word assignment outcomes; Spearman is evaluated across transitions, not independently as one meaningful correlation per lemma. The track-specific Spearman search selected threshold 0.10 with margin 0.04 in eight folds and margin 0.08 in two. Its high LOO point estimate is therefore a promising diagnostic, not a clean independent confirmation: the candidate family and evaluation share only ten target groups, and there is no separate locked test set. The shared-config result demonstrates that the metric-specific optimum trades off against 1a.

### Subtask 2: definition-conditioned usage classification

| System/evaluation | Macro positive F1 | Word-bootstrap 95% interval | Gain vs all-positive | Paired gain interval |
|---|---:|---:|---:|---:|
| All-positive baseline | 0.4716 | [0.3056, 0.6579] | — | — |
| XL-LEXEME cosine threshold, LOO | **0.5061** | [0.3322, 0.6893] | +0.0345 | [-0.0832, 0.1511] |
| Qwen3-32B zero-shot, word-grouped scoring | **0.5704** | [0.4104, 0.7342] | +0.0988 | [0.0287, 0.1884] |
| Nested threshold/fallback, LOO | 0.4685 | [0.3018, 0.6554] | -0.0032 | [-0.1002, 0.0854] |
| XL-LEXEME threshold, leave-two-words-out sensitivity | 0.5011 | [0.3313, 0.6833] | +0.0295 | [-0.0805, 0.1410] |
| Nested threshold/fallback, leave-two-words-out sensitivity | 0.4668 | [0.3075, 0.6505] | -0.0049 | [-0.0825, 0.0649] |

XL-LEXEME LOO per-word F1: `dumpa` 0.131; `exportera` 0.976; `fru` 0.938; `fröken` 0.191; `förort` 0.655; `herre` 0.237; `kvinna` 0.371; `motiv` 0.685; `skär` 0.300; `suga` 0.578. Baseline per-word F1: `dumpa` 0.474; `exportera` 0.972; `fru` 0.944; `fröken` 0.109; `förort` 0.661; `herre` 0.132; `kvinna` 0.371; `motiv` 0.308; `skär` 0.432; `suga` 0.314. The classifier helps on some words and hurts on others; the macro difference is dominated by a small number of terms. The nested fallback rule fails to retain the point gain, indicating that the extra selection layer does not solve calibration instability on this sample.

Qwen3-32B per-word F1: `dumpa` 0.503; `exportera` 0.961; `fru` 0.944; `fröken` 0.141; `förort` 0.824; `herre` 0.354; `kvinna` 0.400; `motiv` 0.738; `skär` 0.444; `suga` 0.395. The point estimate exceeds XL-LEXEME on seven of ten words, with a paired mean difference of +0.0643 and word-bootstrap interval [-0.0210, 0.1554]. The Qwen gain over all-positive is +0.0988 [0.0287, 0.1884]. These ten-group bootstrap intervals are descriptive; the latter does not remove concerns about selection, prompt sensitivity, or representativeness. Importantly, this is evidence that the tested 32B model worked better than the tested specialized 560M model on this sample, not evidence that model size itself caused the gain: architecture, pretraining, prompting, and the classifier decision rule all differ. The model result was added after the initial report and should be viewed as an exploratory follow-up.

Other tested embedding/classifier approaches did not improve on XL-LEXEME before the Qwen run: E5 matched the all-positive baseline; NLI, pair classification, cluster matching, and the Scandinavian-focused encoder scored below the XL-LEXEME point estimate. Prompt variants did not beat the marked-gloss input. A 75/25 XL-LEXEME/EmbeddingGemma score blend reached 0.5089, but the paired gain over XL-LEXEME was +0.0028 with interval [-0.0331, 0.0351]. The blend was selected after inspecting these same ten words, so it is post-hoc and not a supported improvement.

## Interpretation and validity limits

The strongest supported conclusion is that XL-LEXEME is a promising frozen representation for the Swedish Subtask 1 development tasks, and zero-shot Qwen3-32B is a promising Subtask 2 candidate. Qwen's Task 2 gain over all-positive is positive in this ten-word evaluation, while its paired difference from XL-LEXEME remains uncertain. The 32B result does not isolate a model-size effect. The Subtask 1a metric-specific held-out result exceeds the one-cluster reference under the selected protocol, but the shared-configuration diagnostic weakens that comparison and the selected threshold is near the upper end of the search range. Subtask 1b is also encouraging in metric-specific LOO, with lower performance under shared selection. The nested Task 2 threshold fallback does not help. No result establishes robust cross-language generalization.

Major limitations:

- Only ten Swedish target words are labeled. Word bootstrap intervals from ten groups are highly uncertain, and the tested words may not represent new lemmas or languages.
- Hyperparameter families, prompt variants, calibration policies, and model blends were explored on the same small development sample. Later analyses are exploratory even when the fold mechanics exclude a held-out word.
- There is no independent Swedish test set, no labeled data for the other task languages in this workspace, and no cross-language evaluation.
- The official scorer source and complete 1b upload contract were not available for parity testing. These numbers are local estimates, not official scores.
- The model checkpoints are frozen pretrained models and are not adapted to historical Swedish. OCR, period imbalance, polysemy, definition breadth, and annotation conventions may cause domain shift.
- The synthetic English slice is generated and selected deterministically; it is not a substitute for a natural held-out corpus.

Accordingly, this is a reproducible pilot/evaluation report, not yet a strong empirical paper asserting state-of-the-art or robust generalization. To support a full paper, the next evidence should be: (1) a locked protocol and untouched target-word test sample, preferably substantially more than ten words; (2) metric parity checks against the official scorer; (3) evaluation in additional languages or an external natural corpus; (4) preregistered primary comparisons and correction/controls for model and threshold selection; (5) repeated runs or deterministic confirmation with pinned revisions; and (6) error analysis tied to annotation guidance and definition quality.

## Reproduction

Run from the repository root in PowerShell with the saved development archives and local checkpoints available:

```powershell
.\.venv\Scripts\python.exe scripts/run_leave_one_word_out.py
.\.venv\Scripts\python.exe scripts/run_task2_xl_lexeme.py
.\.venv\Scripts\python.exe scripts/run_task2_nested_threshold_robustness.py
.\.venv\Scripts\modal.exe run scripts/run_task2_qwen3_32b_modal.py
.\.venv\Scripts\python.exe scripts/summarize_task2_qwen3_32b.py
pytest -q
```

For XL-LEXEME Task 1 reproduction, set the environment explicitly:

```powershell
$env:SEMEVAL_ENCODER = "xl-lexeme"
$env:SEMEVAL_MODEL = "$PWD/.models/xl-lexeme"
.\.venv\Scripts\python.exe scripts/run_leave_one_word_out.py
```

Task 2 model scores are cached at `outputs/cache/task2_xl_lexeme_scores.npz`; the nested robustness check verifies that usage keys exactly match `dev.zip` before use. Metrics are written under `outputs/metrics/`. Environment versions are recorded in `requirements-tested.txt`; the XL-LEXEME snapshot revision observed locally is `c9f85c6f05b85bc7c5014b5c23846f4467476263`, and the exploratory Scandinavian EmbeddingGemma revision is `9f3307b9f601db564a9190cb475324d128dcfe86`. Some older JSON artifacts did not embed model revisions when first generated; those artifacts should be rerun if exact checkpoint provenance is required for publication.

## Artifact map

- Primary Subtask 1 grouped results: `outputs/metrics/leave_one_word_out_xl_lexeme.json`
- Subtask 2 baseline and LOO results: `outputs/metrics/task2_xl_lexeme.json`
- Subtask 2 nested/leave-two-out sensitivity: `outputs/metrics/task2_nested_threshold_robustness.json`
- Qwen3-32B raw predictions and scores: `outputs/metrics/task2_qwen3_32b.json`
- Qwen3-32B paired comparison: `outputs/metrics/task2_qwen3_32b_comparison.json`
- Model and prompt comparisons: `outputs/metrics/task2_*.json`
- Local metric implementations: `src/semeval2027/metrics.py`, `src/semeval2027/task2.py`
- Submission and prediction paths: `src/semeval2027/`, `scripts/predict_task2_xl_lexeme.py`
- Test suite: `tests/`

## References

- SemEval-2027 Task 3, official task description: https://www.changeiskey.org/event/2027-semeval/
- Amigó et al. (2009). “A comparison of extrinsic clustering evaluation metrics based on formal constraints.” *Information Retrieval*, 12, 461–486. https://doi.org/10.1007/s10791-008-9066-8
- Periti and Tahmasebi (2024). “A Systematic Comparison of Contextualized Word Embeddings for Lexical Semantic Change.” NAACL 2024. https://aclanthology.org/2024.naacl-long.240/
- Saponara, Cassotti, and Tahmasebi, synthetic lexical-semantic-change data. https://doi.org/10.5281/zenodo.21703081
