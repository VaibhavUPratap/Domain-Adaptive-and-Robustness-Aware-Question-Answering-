# TechQA experiment results

The repository tracks the verified 16-label summary tables, experiment code, and protocols. Earlier run artifacts are stored in the original experiment workspace.

## Official domain-adaptive pretraining

The first official DAPT run is complete for **BERT, RoBERTa, and DeBERTa v1**, all at seed 42. Each saved checkpoint was reloaded and evaluated on the same held-out masked tokens used to score its original pretrained checkpoint.

| Model | Original held-out MLM loss | Adapted held-out MLM loss | Loss reduction | Run time |
| --- | ---: | ---: | ---: | ---: |
| BERT base uncased | 2.6275 | 1.4123 | 1.2152 | 10m 27s |
| RoBERTa base | 3.4852 | 1.0229 | 2.4623 | 13m 19s |
| DeBERTa v1 base | 3.2872 | 0.9663 | 2.3209 | 22m 39s |

MLM stands for masked language modeling. It measures how well the model predicts hidden tokens. Loss decreased for each model after adaptation. The before-and-after comparison is within each model because the tokenizers can split the same text differently. Downstream QA evaluation is the stage that measures answer accuracy and robustness.

### Run setup

- **Corpus.** A fixed pool of 4,096 training and 256 held-out IBM Technotes. Held-out QA candidate documents were excluded before sampling by document ID and normalized text. The [corpus manifest](../results/metrics/techqa/dapt/bert-dapt-seed42-1048576/corpus.json) records the exclusions and hashes.
- **Budget.** Each model consumed 1,048,576 training input tokens over 2,048 optimizer steps and 32,768 validation input tokens. The [corpus exposure audit](../results/comparison/techqa/dapt/corpus-usage-seed42.json) records the document prefixes each tokenizer consumed under that budget.
- **Settings.** Sequence length 256, batch size 2, learning rate 0.00005, and a fixed validation mask seed. The runs used Apple MPS. The exact checkpoints and revisions are in the [BERT protocol](../configs/techqa_bert_dapt_protocol.json) and [RoBERTa and DeBERTa protocol](../configs/techqa_roberta_deberta_dapt_protocol.json).

### Result files

| File | What it contains |
| --- | --- |
| [Summary CSV](../results/comparison/techqa/dapt/seed42/summary.csv) and [summary JSON](../results/comparison/techqa/dapt/seed42/summary.json) | Exact loss values, token counts, checkpoint revisions, and verification hashes for all three runs |
| [Training curves](../results/plots/techqa/dapt/seed42-learning-curves.png) | Trailing 100-step mean training loss plotted against input tokens |
| [BERT run](../results/metrics/techqa/dapt/bert-dapt-seed42-1048576/), [RoBERTa run](../results/metrics/techqa/dapt/roberta-dapt-seed42-1048576/), and [DeBERTa run](../results/metrics/techqa/dapt/deberta-dapt-seed42-1048576/) | Configuration metadata, step logs, validation metrics, and the checkpoint reload check |
| `models/domain_adaptation/dapt/` | Local model checkpoints. The weights are ignored by Git. |

## Downstream QA and robustness

In the matched pipeline check, all three adapted models fine-tuned on the **same 16 usable TechQA training questions**. Each model was then scored on two tuning questions and two separate evaluation questions. This check verified that each saved reader can be loaded, tuned, and scored. Its sample size is suitable for a pipeline check only. [Three-model check](../results/metrics/techqa/pilots/qa/shared-reader-16-check/pipeline_check.json)

The proposed shared split uses 492 eligible labelled training questions, 60 separate questions for threshold selection, and the 310 questions in public TechQA Dev for reporting. It includes five fixed seeds and nested training samples. The 600-label budget is unavailable under these exclusions. The archive contains an overlap audit so the same exclusions and remaining document overlap can be reported in the paper. [Reproducible split archive](../data/processed/TechQA/few_shot/matched-seed42/)

The robustness review covers **354 variants** across six categories. Each clean–perturbed pair uses the same question ID and preserves the reference answer. Category counts range from three version swaps and three product alias changes to 298 formatting changes. Report the counts alongside per-category scores so readers can see which estimates are based on small samples. [Reviewed perturbations](../data/adversarial/TechQA/)

### First full public Dev run

BERT DAPT was fine-tuned on 16 selected TechQA questions using seed 42, with all 16 contributing supervision. After two epochs, the answerability threshold was selected on 60 separate tuning questions and applied to all 310 public TechQA Dev questions. The run is provisional under the proposed shared settings. [Run metrics](../results/metrics/techqa/provisional/bert-dapt-qa-16-seed42/metrics.json)

| Metric | Result |
| --- | ---: |
| IBM TechQA character F1 | 44.52% |
| Always abstain character F1 | 48.39% |
| Answerability accuracy | 50.97% |
| Questions answered at the fixed threshold | 32 / 310 |
| Character F1 on the 160 answerable questions | 0.00% |

IBM's release scoring script independently reproduced the 44.52% character F1 at the threshold selected on the tuning split. The reader answered 20 answerable questions, and none of those predictions overlapped the reference span in its correct document. The reader also returned answers for 12 unanswerable questions. Its total score is 3.87 percentage points below the always-abstain reference. [Release scorer output](../results/metrics/techqa/provisional/bert-dapt-qa-16-seed42/release_evaluation/fixed_threshold_summary.json)

### Paired robustness results for BERT

The same saved reader and fixed threshold scored all 354 reviewed variants. Each clean score below uses the original versions of the questions in that category. A prediction change means the answer text or the decision to answer changed at the fixed threshold.

| Perturbation | Pairs | Clean character F1 | Perturbed character F1 | Changed predictions |
| --- | ---: | ---: | ---: | ---: |
| Error code | 9 | 0.00% | 0.00% | 0 |
| Formatting | 298 | 46.31% | 46.31% | 0 |
| Paraphrase | 31 | 41.94% | 38.71% | 3 |
| Product alias | 3 | 66.67% | 66.67% | 1 |
| Typo | 10 | 30.00% | 30.00% | 2 |
| Version swap | 3 | 0.00% | 0.00% | 0 |

All formatting variants and one typo produced the same tokenized inputs and span offsets as the original, so those 299 pairs reused the verified clean prediction. The other 55 variants underwent separate inference. Paraphrases lowered character F1 by 3.23 percentage points. The near-floor performance on answerable questions, uneven category sizes, and single seed limit what can be inferred about robustness. [Assessment JSON](../results/metrics/techqa/provisional/bert-dapt-qa-16-seed42/assessment.json) · [Paired robustness CSV](../results/metrics/techqa/provisional/bert-dapt-qa-16-seed42/robustness/robustness.csv)

## Completed 16-label comparison

Colab verified all 15 runs at 16 labels. Each model used seeds 42–46 and was evaluated on all 310 public Dev questions and the same 354 robustness variants after threshold selection on 60 separate tuning questions. Standard deviations are across the five seeds, in F1 points. [Per-seed summary](../results/comparison/techqa/member2-16-label-final/summary.json) · [Verified source on Drive](https://drive.google.com/drive/folders/1ew_UdqwDoNZm8SfXqQm-p-oWMzYtuAue)

| Model | Mean character F1 | Standard deviation |
| --- | ---: | ---: |
| BERT | 46.13 | 2.31 |
| RoBERTa | 47.61 | 0.43 |
| DeBERTa v1 | 47.81 | 0.27 |
| Always abstain | 48.39 | — |

DeBERTa v1 had the highest mean among the three DAPT readers. All three means fell below the always-abstain reference. Aggregate robustness changes were small, and some categories have only three to ten pairs per seed. For example, BERT paraphrases changed 7.74% of predictions on average while leaving the group's mean character F1 unchanged to the reported precision. Report prediction changes and category counts alongside F1. [Clean table](../results/comparison/techqa/member2-16-label-final/clean.csv) · [Robustness table](../results/comparison/techqa/member2-16-label-final/robustness.csv)

### Answerability and paired analysis

Independent scoring of the saved predictions reproduced all three Drive summary files byte for byte. Across the five QA seeds, the readers answered 5.16% of Dev questions for BERT, 1.23% for RoBERTa, and 1.35% for DeBERTa v1. Mean character F1 on the 160 answerable questions was 0.00 for BERT, 0.0033 for RoBERTa, and 0.00 for DeBERTa v1. This low answer coverage limits the interpretation of small perturbation effects. [Per-run answerability scores](../results/comparison/techqa/member2-16-label-analysis/analysis/per_run.csv) · [Prediction archive](https://drive.google.com/file/d/1d1vPpgs3T2Y__gUeFZ2QNasbbiqIWeep/view)

On the same Dev questions and seeds, DeBERTa v1 averaged 0.19 F1 points above RoBERTa. A seed bootstrap gave a 95% interval of −0.26 to +0.58 points for that difference, and the exact two-sided paired sign-flip p-value was 0.625. Report the ranking as descriptive. The paired report also records question bootstrap intervals, absolute and relative F1 changes, and answer and abstention flips by perturbation. Five paired seeds limit the resolution of the exact test. [Paired analysis](../results/comparison/techqa/member2-16-label-analysis/analysis/paired_analysis.json)

### Scope and limitations for the paper

The target split holds out questions for tuning and reporting. Training and Dev still share 3,758 candidate document IDs and 26 gold document IDs within the eligible pool, so describe this as a question-held-out evaluation. The DAPT corpus excluded held-out candidate IDs and normalized text matches. The 15 QA runs use five QA seeds from one DAPT checkpoint per model, so their variability describes downstream sampling and fine-tuning. The public Dev results cover one label budget. They support neither a label-efficiency curve nor a zero-label conclusion. [Split overlap audit](../data/processed/TechQA/few_shot/matched-seed42/document_overlap_audit.json) · [Approved protocol](../configs/techqa_member2_qa_protocol.json)

## Paper handoff

The shortened batch covers a single label budget. Confirm the reduced paper scope with both contributors. Add Person 1's baseline and TAPT results when they share the 16-label training IDs, seeds, reporting questions, candidate documents, threshold-selection policy, and scorer. Pair the results on the common seeds and questions. The larger label budgets and zero-label conditions remain available in the full protocol for future work. [Approved TechQA protocol](../configs/techqa_member2_qa_protocol.json) · [Project status](PROJECT_COMPLETION_STATUS.md)
