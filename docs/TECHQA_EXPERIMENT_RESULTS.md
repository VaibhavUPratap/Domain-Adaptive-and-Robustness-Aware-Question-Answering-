# TechQA experiment results

The result links on this page point to generated files in the local experiment workspace. The repository tracks the code and protocols used to regenerate them.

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

## What remains

The first official downstream run finished for BERT DAPT with 16 labels and seed 42. It reproduced the trial's **44.52 character F1** on all 310 public Dev questions and the 3.23-point paraphrase drop on 31 questions. The saved official results cover all 354 robustness pairs. [Official clean score](../results/comparison/techqa/member2-first-official-paused/clean.csv) · [Official robustness scores](../results/comparison/techqa/member2-first-official-paused/robustness.csv)

The official RoBERTa run at 16 labels and seed 42 scored **47.10 character F1** on the 310 public Dev questions and completed all 354 robustness pairs. Colab verified the saved results in the Drive workspace. The remaining 58 labelled and 15 zero-label runs are pending. The zero-label protocol specifies training on 130,319 SQuAD 2.0 training questions and calibrating on its 11,873 validation questions before TechQA evaluation. Final cross-condition comparisons also need the matched baseline and TAPT results. [Approved TechQA protocol](../configs/techqa_member2_qa_protocol.json) · [Approved source recipe](../configs/techqa_member2_source_qa_protocol.json) · [Project status](PROJECT_COMPLETION_STATUS.md)
