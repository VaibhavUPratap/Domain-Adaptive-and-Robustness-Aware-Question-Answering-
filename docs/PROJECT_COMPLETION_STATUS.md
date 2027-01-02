# Project completion status

The project has a frozen research direction, audited datasets, and working evaluation tools. Member 2 completed the shortened 16-label DAPT comparison. The matched baseline, TAPT, and final comparisons remain open. [Frozen research direction](final_research_direction.md) · [Experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md)

## Evidence by milestone

| Milestone | Verified so far | Completion evidence still needed |
| --- | --- | --- |
| Research design | Literature review, methodology, and research questions are documented. The technical QA comparison uses BERT, RoBERTa, and DeBERTa. | Record Person 1's matching baseline and TAPT assignments and results. |
| Dataset exploration | SQuAD 2.0, TechQA, and AdversarialQA have executed exploration notebooks and saved preprocessing artifacts. The full IBM Technote corpus is available locally. | Describe the overlap exclusions and remaining shared document IDs in the paper. [Shared split and audit](../data/processed/TechQA/few_shot/matched-seed42/) |
| TechQA supervised handoff | The corrected notebook was run from the repository root and the notebook folder using temporary output paths. Release text yields 450 valid answerable train spans and 149 valid answerable dev spans. Nine dev answers have text mismatches and two are missing. | Regenerate the corrected local Parquet exports and document the 11 dev exceptions in evaluation. |
| General-domain baseline | Pretrained BERT passed a small SQuAD 2.0 training, validation, checkpoint, and reload check. The shared branch includes the [1% BERT baseline and 40-question audit](bert_baseline_validation_report.md). | A full-data, scored run with full question-level predictions and benchmark EM/F1. Comparable RoBERTa and DeBERTa baselines follow. |
| Domain adaptation | The [official seed-42 DAPT results](TECHQA_EXPERIMENT_RESULTS.md) are complete for BERT, RoBERTa, and DeBERTa v1. All three consumed 1,048,576 training input tokens and their saved checkpoints reproduced the held-out masked-language-model losses. | Collect the comparable baseline and TAPT artifacts for downstream QA comparisons. |
| Limited labels | The approved split has 492 eligible training questions and 60 separate tuning questions. Member 2 verified all 15 runs at 16 labels. | Confirm the reduced paper scope and identify matching 16-label runs from Person 1. |
| Technical robustness | All 15 runs scored 354 clean–perturbed pairs across six categories. | Obtain the paired baseline and TAPT predictions for the same perturbations. |
| Results and paper | The literature and project-method drafts and summarised 16-label DAPT results are available. | Compute the matched comparisons and write the results and limitations. |

## Member 2 handoff

The shortened 16-label comparison is complete. All 15 runs were verified across three models and five seeds, with 310 public Dev questions and 354 robustness pairs per run. Confirm the reduced paper scope with both contributors and align the baseline and TAPT evidence for the matched comparison. The 64-, 128-, and 256-label budgets and the zero-label condition are outside the shortened batch. [Verified Drive summary](https://drive.google.com/drive/folders/1ew_UdqwDoNZm8SfXqQm-p-oWMzYtuAue) · [TechQA results](TECHQA_EXPERIMENT_RESULTS.md) · [Person 2 work status and handoff](PERSON2_WORK_STATUS.md)

The independent check of the shared 40-question SQuAD pilot reproduced 50.0 fixed-threshold F1. The saved tuned score of 52.5 could not be reproduced from the exported rows, which all have empty predictions. Keep the raw best span and confidence for every question in the full baseline export so the tuning calculation can be replicated. [Baseline cross-check](../results/comparison/techqa/member2-baseline-crosscheck.json)

## Shared decisions and next handoffs

1. Use the approved DeBERTa v1 checkpoint and its tokenizer for shared comparisons. The earlier v3 tokenized exports are a separate preprocessing artifact.
2. Keep public TechQA Dev for reporting. Apply the threshold selected on the separate tuning questions and use the release candidate documents at inference.
3. Complete full-data, scored baseline and TAPT runs with full predictions under the common settings.
4. Use the verified 16-label DAPT runs for the handoff and retain their checkpoints, predictions, and run provenance.
5. Reconcile completed and excluded cells and pair comparisons by seed and question. Use per-run evidence to report progress and uncertainty.

The release's public dev set and its separate 20-question validation sample are available locally. Official blind test scores require the benchmark evaluation route. Keep reports explicit about which set was evaluated.
