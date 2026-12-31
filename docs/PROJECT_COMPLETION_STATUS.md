# Project completion status

The project has a frozen research direction, audited datasets, and working evaluation tools. The team has approved the Member 2 QA protocol and the official labelled DAPT batch has started. The full baseline and comparative results remain open. [Frozen research direction](final_research_direction.md) · [Experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md)

## Evidence by milestone

| Milestone | Verified so far | Completion evidence still needed |
| --- | --- | --- |
| Research design | Literature review, methodology, and research questions are documented. The technical QA comparison uses BERT, RoBERTa, and DeBERTa. | Team agreement on exact checkpoint revisions, splits, QA budgets, and run ownership. |
| Dataset exploration | SQuAD 2.0, TechQA, and AdversarialQA have executed exploration notebooks and saved preprocessing artifacts. The full IBM Technote corpus is available locally. | Record the final split IDs and what will be done with repeated questions and documents. A previous TechQA audit found 17 shared normalized question–document pairs across train and dev. |
| TechQA supervised handoff | The corrected notebook was run from the repository root and the notebook folder using temporary output paths. Release text yields 450 valid answerable train spans and 149 valid answerable dev spans. Nine dev answers have text mismatches and two are missing. | The refreshed final Parquet files and metadata are in `data/processed/TechQA/`. Agree how to treat the 11 dev exceptions in evaluation. |
| General-domain baseline | Pretrained BERT passed a small SQuAD 2.0 training, validation, checkpoint, and reload check. The shared branch includes the [1% BERT baseline and 40-question audit](bert_baseline_validation_report.md). | A full-data, scored run with full question-level predictions and benchmark EM/F1. Comparable RoBERTa and DeBERTa baselines follow. |
| Domain adaptation | The [official seed-42 DAPT results](TECHQA_EXPERIMENT_RESULTS.md) completed for BERT, RoBERTa, and DeBERTa v1. All three consumed 1,048,576 training input tokens and their saved checkpoints reproduced the held-out masked-language-model losses. | Collect the comparable baseline and TAPT artifacts, then run the assigned downstream QA comparisons. |
| Limited labels | The approved split has 492 eligible training questions and 60 separate tuning questions. All three DAPT models passed the 16-question training check. The official labelled batch began with BERT, 16 labels, seed 42. | Finish and verify the assigned cells. Calibrate each zero-label reader on source data. The 600-question budget is unavailable under the approved split. |
| Technical robustness | The provisional BERT run scored 354 clean–perturbed pairs across six categories. Paraphrasing lowered character F1 by 3.23 percentage points on 31 questions. The official batch uses the approved variant set. | Collect comparable scores across the agreed models, budgets, and seeds. |
| Results and paper | The literature and project-method drafts are available. Local pilot and fixture outputs demonstrate pipeline behavior. | Collect verified run artifacts, compute the planned comparisons, and write the results and limitations from those experiments. |

## Member 2 handoff

The first official BERT run with 16 labels and seed 42 finished all 310 Dev questions and 354 robustness pairs. The remaining 59 labelled runs and all 15 zero-label runs are paused. The zero-label rows use the approved full SQuAD 2.0 training and source-only calibration recipe. The approved split excludes 15 assignments at 600 labels. [Approved QA protocol](../configs/techqa_member2_qa_protocol.json) · [Approved source recipe](../configs/techqa_member2_source_qa_protocol.json) · [Official run folder](../results/metrics/techqa/qa/) · [TechQA results](TECHQA_EXPERIMENT_RESULTS.md)

The independent check of the shared 40-question SQuAD pilot reproduced 50.0 fixed-threshold F1. The saved tuned score of 52.5 could not be reproduced from the exported rows, which all have empty predictions. Keep the raw best span and confidence for every question in the full baseline export so the tuning calculation can be replicated. [Baseline cross-check](../results/comparison/techqa/member2-baseline-crosscheck.json)

## Shared decisions and next handoffs

1. Confirm the exact model and tokenizer revisions. The current model config specifies DeBERTa v1, while the saved tokenizer exports use v3.
2. Freeze the list of eligible labelled training questions, the tuning and reporting sets, and the handling of overlap. Select checkpoints and thresholds on tuning data. Use the release candidate documents for end-to-end TechQA evaluation.
3. Establish the shared downstream QA runner and score one baseline end-to-end. Agree on the output schema and compare the predictions against the evaluation script before expanding the matrix.
4. Freeze the adaptation corpus and token budgets. Run DAPT and TAPT, retain the checkpoint and prediction provenance, and score the assigned few-shot and robustness comparisons.
5. Use one inventory to reconcile completed, excluded, and unassigned cells. Produce final tables from verified outputs and pair observations by seed and question.

The release's public dev set and its separate 20-question validation sample are available locally. Official blind test scores require the benchmark evaluation route. Keep reports explicit about which set was evaluated.
