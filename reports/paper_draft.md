# Soft Sense Assignments for Tracking Lexical Meaning over Time: A Small Swedish Pilot

**Course paper draft — 4–6 page format; APA-style author–date citations**  
**Status:** exploratory results; metric parity with the official evaluator remains unverified.

## Abstract

Lexical semantic change detection asks whether and how word meanings vary across historical periods. This pilot study evaluates whether allowing a contextual usage to receive more than one induced sense can improve estimates of temporal sense change. We encode target-word subwords with a pinned multilingual E5-small checkpoint and jointly cluster usages across periods using average-linkage agglomerative clustering. A centroid-similarity margin optionally adds a second sense label to ambiguous usages. We evaluate on the available SemEval-2027 Task 3 Swedish development set (1,983 usages, 10 words, 65 observed period transitions) and a small synthetic English slice (25 lemmas, 7,045 valid usages). On the Swedish development words, the selected soft-assignment setting reaches macro extended BCubed F1 0.750 and Spearman 0.369, compared with 0.750 and 0.235 for the corresponding single-label setting. On the synthetic slice, BCubed remains approximately 0.569 while Spearman rises from 0.078 to 0.150. However, target-word-held-out validation with one shared setting per fold yields 0.720 BCubed F1 and 0.222 Spearman; a word-block bootstrap interval for the latter spans -0.131 to 0.477. Track 1a-only tuning often selects a one-sense solution. These results suggest that soft assignments may help represent temporal sense distributions, but the small development sample and uncertain cross-validation estimates do not support a robust generalization claim.

**Keywords:** lexical semantic change; word sense induction; multilingual embeddings; soft clustering; Swedish; evaluation

## 1. Introduction

Word meanings can persist, broaden, narrow, or acquire new senses. Lexical semantic change detection (LSCD) operationalizes this linguistic problem by comparing word usage across time. Earlier shared tasks commonly compared two periods, while SemEval-2027 Task 3 asks systems to model sense assignments and their distributions across ten periods in six languages (Tahmasebi et al., 2027). Its Subtask 1 has two related evaluations: BCubed F1 for sense assignments and Spearman correlation between predicted and gold rankings of Jensen–Shannon divergence (JSD) across adjacent periods. The task permits a usage to express multiple senses.

Contextual representations offer a way to represent each occurrence in its sentence, after which a word sense induction (WSI) method can group similar usages. Prior work has examined contextual embeddings for LSCD and separated word-in-context, sense induction, and graded change detection; results vary by task and model, underscoring the importance of comparable evaluation conditions (Periti & Tahmasebi, 2024). Multilingual E5 is a general-purpose text-embedding model trained with multilingual contrastive objectives (Wang et al., 2024), but it is not specifically trained for historical word-sense induction.

This study asks: **Does adding a soft second sense assignment to E5-based clustering improve the estimation of changes in sense distributions while preserving assignment quality?** We compare single-label and soft-assignment variants at a fixed clustering threshold. We also report conventional baselines and a target-word-held-out validation procedure. Our contribution is a reproducible, small-scale empirical analysis of this design choice, rather than a new embedding architecture or a claim of multilingual state-of-the-art performance.

## 2. Related work

SemEval-2020 Task 1 established a shared evaluation framework and manually annotated datasets for lexical semantic change in English, German, Latin, and Swedish (Schlechtweg et al., 2020). Its task differs from the current benchmark’s ten-period, sense-oriented evaluation, but demonstrates the need to report dataset and evaluation conditions precisely. Later work compared contextualized embeddings across multiple LSCD benchmarks and decomposed the problem into word-in-context, WSI, and graded change detection. Periti and Tahmasebi (2024) found that model rankings depend on the evaluation subtask, and reported strong performance from XL-LEXEME for WSI among the models they compared. This motivates treating the present E5 results as one baseline study, rather than assuming that a general-purpose multilingual encoder is optimal.

BCubed evaluates a clustering by comparing each item with its predicted and reference neighbors; an extended form handles overlapping clusters (Amigó et al., 2009). This is relevant because both the task description and the supplied Swedish annotations allow multiple senses per usage. The exact evaluator implementation was not included in the project archives, so the present extended-BCubed implementation must be checked against the organizers’ scorer before final task claims are made.

## 3. Data

### 3.1 Swedish development data

The labeled development archive contains 1,983 Swedish usages for 10 target words. Gold annotations include 244 usages with two sense labels and 18 with three. Coverage differs by target word and period, yielding 65 adjacent observed-period transitions for the dynamics analysis. The target words, not individual usages, are the independent groups for the cross-validation analysis because usages of the same lemma are clustered together and share sense inventories.

The task specifies macro-averaging BCubed by target word and evaluating change rankings using Spearman correlation over JSD (Tahmasebi et al., 2027). Our implementation groups periods using the provided `period_label` and orders labels by their first year. It computes JSD between consecutive observed periods for each word. Predicted multi-label usages contribute fractionally to period frequencies, with total contribution one per usage.

### 3.2 Synthetic English slice

As an auxiliary check, we used a deterministic, sense-stratified sample from the synthetic LSCD resource of Saponara et al. (2026): five lemmas with each of two through six senses. After excluding five rows with invalid character offsets, the sample has 7,045 usages across 25 lemmas. This resource provides generated historical sentences and explicit sense labels over time slices. It is useful for testing the pipeline under known labels, but it is not natural historical English evidence and is not a substitute for the task’s labeled English data.

## 4. Method

### 4.1 Usage representation

For each usage, a fast tokenizer maps the provided target character span to one or more subword tokens. We pass the sentence to the pinned `intfloat/multilingual-e5-small` checkpoint (revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`) and average the final-layer hidden states for subwords overlapping the target span. The resulting vector represents the target token in context. The model is used as a frozen encoder; no task gold labels are used in the embedding or clustering step.

### 4.2 Joint clustering and soft assignments

For each target word, we cluster usages from all observed periods jointly using average-linkage agglomerative clustering with cosine distance. Joint clustering gives a shared set of cluster identifiers across periods, which is needed to calculate temporal sense distributions without a separate cluster-alignment stage. The selected full-development threshold is 0.275.

In the soft variant, we calculate a centroid for each induced cluster. For a usage, if another cluster centroid’s cosine similarity is within margin 0.08 of the best-matching centroid, we add that cluster as a second label. We use fractional membership when converting assignments to period distributions. The comparison keeps the E5 encoder and clustering threshold fixed and changes only the overlap margin.

### 4.3 Baselines and ablations

We compare E5 with word and character TF-IDF context vectors, K-means, and a one-cluster-per-word reference. TF-IDF contexts replace the target span with a marker and use the surrounding sentence text. These are development-set comparisons; because thresholds and margins were selected using the same ten Swedish words, their full-development scores are resubstitution results. The one-cluster reference is included to expose the effect of a degenerate but informative clustering baseline.

### 4.4 Metrics

For Subtask 1a, we calculate extended BCubed precision and recall for overlapping assignments and take their harmonic mean, then macro-average F1 across words. For Subtask 1b, each multi-label assignment contributes `1/k` to each of its `k` labels; we normalize per-period sense frequencies, calculate base-2 JSD for adjacent observed periods, and compute Spearman correlation over the 65 word-period transitions. This implementation follows the extended overlapping-clustering formulation of Amigó et al. (2009), but the exact task scorer and its aggregation have not been available for parity testing.

### 4.5 Word-held-out validation

To estimate how hyperparameter selection transfers to unseen words, we use leave-one-target-word-out validation. In each of ten folds, candidate thresholds `{0.20, 0.225, 0.25, 0.275, 0.30}` and margins `{0, 0.04, 0.08, 0.12}` are evaluated on the nine training words. For the primary joint-system estimate, we select a single configuration by maximizing training macro BCubed F1 plus training-transition Spearman, excluding constant rankings. That one configuration supplies assignments for both metrics on the held-out word. This sum is an explicit exploratory selection rule, not an official task score. We additionally report track-specific selection as a diagnostic; those results use different settings and should not be interpreted as one system result.

We calculate descriptive 95% bootstrap intervals by resampling target words as blocks (1,000 replicates). This respects the grouping structure better than treating each usage or transition as independent, but the intervals remain unstable with only ten words.

## 5. Results

### 5.1 Full-development comparisons

| System / setting | Macro BCubed F1 | Spearman | Interpretation |
|---|---:|---:|---|
| E5, threshold 0.275, margin 0.08 | 0.750 | 0.369 | Selected soft assignment |
| E5, threshold 0.275, margin 0 | 0.750 | 0.235 | Same threshold, single label |
| E5, threshold 0.225, margin 0 | 0.742 | 0.238 | Earlier single-label setting |
| Word TF-IDF, threshold 0.99 | 0.676 | 0.218 | Sparse baseline |
| Character TF-IDF, threshold 0.975 | 0.751 | 0.125 | High assignment F1, lower dynamics correlation |
| K-means word TF-IDF, k=4 | 0.396 | 0.287 | Fixed-cluster-count alternative |
| One cluster per word | 0.756 | Undefined | Strong assignment reference; no ranking variation |

At threshold 0.275, adding the 0.08 margin leaves full-development F1 virtually unchanged (0.7500 to 0.7502) and raises Spearman from 0.235 to 0.369. It assigns two labels to 65 of the 1,983 Swedish usages. The 0.369 correlation is a same-development-set result after parameter selection, so it should not be read as an unbiased estimate. The one-cluster reference slightly exceeds the selected setting’s BCubed score, illustrating that assignment F1 alone does not reward useful temporal structure in this sample.

### 5.2 Word-held-out validation

With one shared configuration selected per fold, out-of-fold macro BCubed F1 is **0.720** (word-block bootstrap 95% interval **0.587–0.829**) and Spearman is **0.222** (95% interval **−0.131–0.477**). The interval for dynamics includes zero. The jointly selected settings were threshold 0.275 / margin 0.08 in seven folds, threshold 0.225 / margin 0.08 in two folds, and threshold 0.225 / margin 0.12 in one fold.

When optimizing Track 1a alone, the selection procedure chooses a one-cluster solution in nine of ten folds. Track-specific selection gives held-out F1 0.740 and Spearman 0.276, but the selected settings differ between tracks. This diagnostic suggests that the two evaluation criteria pull the system toward different operating points. It also shows why reporting a high full-development score without grouped validation would overstate the evidence.

### 5.3 Synthetic-slice results

| System / setting | Macro BCubed F1 | Spearman |
|---|---:|---:|
| E5, threshold 0.275, margin 0 | 0.569 | 0.078 |
| E5, threshold 0.275, margin 0.08 | 0.569 | 0.150 |
| Character TF-IDF, threshold 0.975 | 0.569 | 0.107 |

On this small synthetic slice, the soft assignment variant again leaves F1 effectively unchanged while producing a higher Spearman correlation than its single-label counterpart. The result is consistent with the Swedish development observation, but the sample is restricted and generated; it is not evidence of performance on real English historical usages.

## 6. Discussion

The main empirical pattern is narrow: at a fixed E5 clustering threshold, allowing a second label for ambiguous usages correlates with larger JSD-ranking scores on both evaluated samples, while BCubed F1 remains nearly constant. This is plausible because a hard partition can obscure usages that share evidence for multiple senses, and fractional memberships can alter period distributions without changing most assignments. The experiments do not establish that soft assignment is generally superior: the margin was selected on the Swedish development data, the synthetic check is small, and the grouped validation produces a low and uncertain joint estimate.

The high one-cluster BCubed reference is another important result. Most usages in the ten-word development sample are well served by broad clusters under the extended metric, so a modest improvement in the aggregate F1 is not sufficient evidence that meaningful senses have been recovered. A stronger study should inspect per-word sense counts and confusion patterns, compare against the official scorer, and report performance across more target words. The official task has six languages and ten time periods, but this project currently has labeled development evidence only for ten Swedish words.

These results should be framed as a coursework pilot and ablation, not a novel algorithm or a multilingual benchmark claim. A defensible conclusion is that soft assignment is a promising adjustment for estimating sense-frequency change, while current data are too limited to establish robust gains. The next strongest validation would be an exact local run of the official evaluator, followed by evaluation on additional real labeled words or languages under a fixed, pre-specified tuning protocol.

## 7. Limitations and reproducibility

The study has four main limitations. First, only ten labeled Swedish target words are available, so a single difficult lemma can strongly affect macro scores and bootstrap intervals. Second, the selected configuration was tuned on the same development words used for the full-set comparison. Third, the external English data are synthetic; generated examples may not reproduce historical corpus noise, polysemy, or usage distributions. Fourth, the official scorer’s exact handling of overlapping BCubed labels and temporal distributions has not been tested against our implementation.

The project pins the E5 checkpoint revision and includes scripts to reproduce the threshold/margin sweep, synthetic benchmark, and leave-one-word-out procedure. The development set is available only for Swedish; therefore no claims are made about English, Italian, Spanish, Dutch, or Russian task data. The test suite currently passes 21 tests, including metric and serialization checks.

## References

Amigó, E., Gonzalo, J., Artiles, J., & Verdejo, F. (2009). A comparison of extrinsic clustering evaluation metrics based on formal constraints. *Information Retrieval, 12*, 461–486. https://doi.org/10.1007/s10791-008-9066-8

Periti, F., & Tahmasebi, N. (2024). A systematic comparison of contextualized word embeddings for lexical semantic change. In *Proceedings of NAACL 2024*. https://aclanthology.org/2024.naacl-long.240/

Saponara, D., Cassotti, P., & Tahmasebi, N. (2026). *A synthetic dataset for lexical semantic change detection over multiple time points* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21703081

Schlechtweg, D., McGillivray, B., Hengchen, S., Dubossarsky, H., & Tahmasebi, N. (2020). SemEval-2020 Task 1: Unsupervised lexical semantic change detection. In *Proceedings of the Fourteenth Workshop on Semantic Evaluation* (pp. 1–23). https://aclanthology.org/2020.semeval-1.1/

Tahmasebi, N., Cassotti, P., Morger, F., Siciliani, L., Calò, E., Mosteiro, P., De Pascale, S., & Fedorova, M. (2027). *SemEval-2027 Task 3: Semantic change across multiple time periods*. Task description. https://www.changeiskey.org/event/2027-semeval/

Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). *Multilingual E5 text embeddings: A technical report*. arXiv:2402.05672. https://arxiv.org/abs/2402.05672

---

### Before submission

- Replace the task website’s provisional webpage citation with the task overview paper if the organizers publish one.
- Verify the extended BCubed and temporal-distribution calculations against the official scorer.
- Match the assignment’s required cover page, citation style, word/page limits, and AI-use disclosure policy.
- If allowed, add results on further labeled words/languages and keep the tuning protocol fixed before running them.
