# SemEval 2027 Task 3: Swedish Word Sense Experiments

Research code and experiment records for the Swedish development data of SemEval 2027 Task 3. The repository implements and evaluates methods for three subtasks:

- **Task 1a — word sense induction:** cluster usages of each target word into induced senses.
- **Task 1b — sense dynamics:** estimate and rank changes in sense distributions across time periods.
- **Task 2 — definition matching:** decide whether a usage fits a supplied sense definition.

The experiments compare sparse TF-IDF and contextual representations, clustering and linkage choices, similarity calibration, NLI and pair classifiers, and hosted generative models. The work is an experimental research project, not an official task submission or leaderboard claim.

## Main findings

Results below use the available Swedish development set: 1,983 usages for ten target words. Target-word-grouped leave-one-word-out (LOO) holds out all usages of one word per fold.

| Subtask | System / evaluation | Result |
| --- | --- | ---: |
| 1a | XL-LEXEME, task-specific LOO | Macro extended-BCubed F1 **0.822** |
| 1a | XL-LEXEME, shared Task 1 setting per fold | Macro extended-BCubed F1 **0.771** |
| 1b | XL-LEXEME, task-specific LOO | Spearman correlation **0.633** |
| 1b | XL-LEXEME, shared Task 1 setting per fold | Spearman correlation **0.490** |
| 2 | Qwen3-32B, fixed zero-shot prompt, ten words | Macro positive-class F1 **0.570** |
| 2 | Qwen3-32B, QLoRA, three grouped folds | Macro positive-class F1 **0.500** |
| 2 | XL-LEXEME usage-definition cosine, LOO | Macro positive-class F1 **0.506** |
| 2 | All-positive baseline, LOO | Macro positive-class F1 **0.472** |

For Task 1, the task-specific rows select separate settings for each metric; the shared-setting rows use one setting for both. The zero-shot Qwen minus XL-LEXEME mean paired difference is +0.064 F1 points, with a 95% target-word bootstrap interval of [-0.021, 0.155]. QLoRA uses three grouped folds (4, 3, and 3 held-out words), so it is less precise and not directly comparable to ten-fold LOO. All estimates use only ten Swedish words and do not establish performance on other languages.

Several tested alternatives did not improve the measured scores. E5 similarity selected the lowest tested Task 2 threshold in each fold and matched the all-positive baseline. Multilingual NLI, pair classification, cluster-to-definition matching, and EmbeddingGemma scored below the XL-LEXEME cosine baseline. Calibration and score blending were close, with paired intervals including zero. See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) for experiment-level details, settings, and negative results.

## Repository map

- `src/semeval2027/` — dataset loading, representations, clustering, metrics, prediction, and output serialization.
- `scripts/` — experiment runners, model utilities, audits, and report builders.
- `configs/` — baseline and model configuration files.
- `tests/` — automated pipeline tests.
- `outputs/metrics/` — saved JSON experiment summaries and selected run logs.
- `reports/` — paper draft and supporting report assets.
- `EXPERIMENT_LOG.md` — index of experiments and reported artifacts.
- `requirements.txt` and `requirements-tested.txt` — portable base dependencies and versions used for recorded runs.

`RESEARCH_HANDOFF.md` and local working material are intentionally not part of the GitHub release archive. Dataset archives, model weights, caches, virtual environments, predictions, generated metric files (some contain per-usage answers), temporary files, and runtime logs are also excluded from the release ZIP. Input datasets and model checkpoints may have separate terms; obtain them from their original providers and follow those terms.

## Setup

Python 3.10 or later is required. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[test]"
```

The base package uses NumPy, SciPy, and scikit-learn. Transformer and sentence-embedding experiments need the corresponding optional dependencies, plus PyTorch and model access:

```powershell
pip install -e ".[transformers,sentence-embeddings,test]"
```

Some hosted-model experiments additionally need a configured Modal account, accelerator access, and permission to use the specified model. `requirements-tested.txt` records versions observed during the saved runs; it is an audit reference, not a cross-platform lockfile.

## Data and model inputs

The project does not redistribute task data or model weights. Download the Swedish sample/development input from the official SemEval task hosting page and place the archives locally as `input_data_development.zip` and `dev.zip` at the repository root, or pass a supported path to the relevant script. The task-provided labeled development archive used in these experiments contains 1,983 Swedish usages across ten target words.

The default Task 1 configuration uses XL-LEXEME. Put its checkpoint in `.models/xl-lexeme`, or set `SEMEVAL_MODEL` to the checkpoint directory. Embeddings are cached under `outputs/cache/embeddings/`. Check each script's `--help` and configuration before running; not all scripts share the same arguments or data requirements.

## Run predictions

With the sample input and XL-LEXEME checkpoint available:

```powershell
python -m semeval2027.cli predict `
  --input input_data_development.zip `
  --output outputs/predictions/SV_subtask1.zip `
  --rankings outputs/predictions/SV_subtask1b_rankings.jsonl
```

The TF-IDF baseline can run without transformer model weights:

```powershell
python -m semeval2027.cli predict `
  --input input_data_development.zip `
  --config configs/tfidf_baseline.json `
  --output outputs/predictions/SV_tfidf_subtask1.zip
```

Task 2 XL-LEXEME predictions can be generated with:

```powershell
python scripts/predict_task2_xl_lexeme.py `
  --input dev.zip `
  --language SV `
  --output outputs/predictions/SV_subtask2.zip
```

## Reproduce selected experiments

Examples for the saved development analyses:

```powershell
python scripts/run_e5_dev.py
python scripts/run_leave_one_word_out.py
python scripts/run_clusterer_comparison.py
python scripts/run_synthetic_benchmark.py --encoder tfidf
python scripts/run_task2_xl_lexeme.py
python scripts/run_task2_nested_threshold_robustness.py
```

To select XL-LEXEME for the Task 1 leave-one-word-out runner:

```powershell
$env:SEMEVAL_ENCODER = "xl-lexeme"
$env:SEMEVAL_MODEL = "$PWD/.models/xl-lexeme"
python scripts/run_leave_one_word_out.py
```

The Qwen3-32B zero-shot and QLoRA scripts use Modal and require suitable GPU/model access. Their saved summaries are in `outputs/metrics/`. Full-development sweeps are resubstitution analyses where settings are selected and evaluated on the same words; they should not be interpreted as held-out estimates.

## Evaluation and limits

Task 1 and Task 2 use separate metrics. LOO holds out target words, but folds reuse the same ten-word development set and are not independent replications. The synthetic English benchmark is an auxiliary diagnostic based on generated examples, not natural historical data. Results are limited to the tested configurations and Swedish development data; they do not establish performance on other languages or a larger unseen test set.

## License and attribution

No project license has been selected in this repository. Unless a license file is added, standard copyright applies to the project code. Third-party datasets, pretrained models, paper assets, and dependencies retain their own terms; consult their original sources before redistribution.

