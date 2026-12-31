# Project completion status

The project has a frozen research direction, audited datasets, and working evaluation tools. The team has approved the Member 2 QA protocol and the official labelled DAPT batch has started. The full baseline and comparative results remain open. Results described here distinguish committed code and protocols from locally or externally stored run outputs. [Frozen research direction](final_research_direction.md) · [Experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md)

## Evidence by milestone

| Milestone | Verified so far | Completion evidence still needed |
| --- | --- | --- |
| Research design | Literature review, methodology, and research questions are documented. The technical QA comparison uses BERT, RoBERTa, and DeBERTa. | Record Person 1's matching baseline and TAPT assignments and results. |
| Dataset exploration | SQuAD 2.0, TechQA, and AdversarialQA have executed exploration notebooks and saved preprocessing artifacts. The full IBM Technote corpus is available locally. | Describe the overlap exclusions and remaining shared document IDs in the paper. [Shared split and audit](../data/processed/TechQA/few_shot/matched-seed42/) |
| TechQA supervised handoff | The corrected notebook was run from the repository root and the notebook folder using temporary output paths. Release text yields 450 valid answerable train spans and 149 valid answerable dev spans. Nine dev answers have text mismatches and two are missing. | Regenerate the corrected local Parquet exports and document the 11 dev exceptions in evaluation. |
| General-domain baseline | Pretrained BERT passed a small SQuAD 2.0 training, validation, checkpoint, and reload check. The shared branch includes the [1% BERT baseline and 40-question audit](bert_baseline_validation_report.md). | A full-data, scored run with full question-level predictions and benchmark EM/F1. Comparable RoBERTa and DeBERTa baselines follow. |
| Domain adaptation | The [official seed-42 DAPT results](TECHQA_EXPERIMENT_RESULTS.md) completed for BERT, RoBERTa, and DeBERTa v1. All three consumed 1,048,576 training input tokens and their saved checkpoints reproduced the held-out masked-language-model losses. | Collect the comparable baseline and TAPT artifacts, then run the assigned downstream QA comparisons. |
| Limited labels | The approved split has 492 eligible training questions and 60 separate tuning questions. All three DAPT models passed the 16-question training check. The official labelled batch began with BERT, 16 labels, seed 42. | Finish and verify the assigned cells. Calibrate each zero-label reader on source data. The 600-question budget is unavailable under the approved split. |
| Technical robustness | The provisional BERT run scored 354 clean–perturbed pairs across six categories. Paraphrasing lowered character F1 by 3.23 percentage points on 31 questions. The official batch uses the approved variant set. | Collect comparable scores across the agreed models, budgets, and seeds. |
| Results and paper | The literature and project-method drafts are available. Local pilot and fixture outputs demonstrate pipeline behavior. | Collect verified run artifacts, compute the planned comparisons, and write the results and limitations from those experiments. |

## Member 2 handoff

BERT and RoBERTa each finished the official 16-label, seed-42 run on all 310 Dev questions and 354 robustness pairs. BERT's outputs are in the local run folder and RoBERTa's verified outputs are in the Colab Drive folder. The remaining 58 labelled runs and 15 zero-label runs are pending. The zero-label rows use the approved full SQuAD 2.0 training and source-only calibration recipe. The approved split excludes 15 assignments at 600 labels. [Approved QA protocol](../configs/techqa_member2_qa_protocol.json) · [Approved source recipe](../configs/techqa_member2_source_qa_protocol.json) · [Official run folder](../results/metrics/techqa/qa/) · [TechQA results](TECHQA_EXPERIMENT_RESULTS.md) · [Person 2 work status and handoff](PERSON2_WORK_STATUS.md)

The independent check of the shared 40-question SQuAD pilot reproduced 50.0 fixed-threshold F1. The saved tuned score of 52.5 could not be reproduced from the exported rows, which all have empty predictions. Keep the raw best span and confidence for every question in the full baseline export so the tuning calculation can be replicated. [Baseline cross-check](../results/comparison/techqa/member2-baseline-crosscheck.json)

## Shared decisions and next handoffs

1. Use the approved DeBERTa v1 checkpoint and its tokenizer for shared comparisons. The earlier v3 tokenized exports are a separate preprocessing artifact.
2. Keep public TechQA Dev for reporting. Apply the threshold selected on the separate tuning questions and use the release candidate documents at inference.
3. Complete full-data, scored baseline and TAPT runs with full predictions under the common settings.
4. Finish the assigned DAPT QA and robustness cells and retain the checkpoint, predictions, and run provenance.
5. Reconcile completed and excluded cells and pair comparisons by seed and question. Use per-run evidence to report progress and uncertainty.

The release's public dev set and its separate 20-question validation sample are available locally. Official blind test scores require the benchmark evaluation route. Keep reports explicit about which set was evaluated.
