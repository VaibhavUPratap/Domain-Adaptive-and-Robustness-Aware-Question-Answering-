# Project completion status

The project has a frozen research direction, audited datasets, and working evaluation tools. Member 2 completed the shortened 16-label DAPT comparison. The matched baseline, TAPT, and final comparisons remain open. [Frozen research direction](final_research_direction.md) · [Experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md)

## Evidence by milestone

| Milestone | Verified so far | Completion evidence still needed |
| --- | --- | --- |
| Research design | Literature review, methodology, and research questions are documented. The technical QA comparison uses BERT, RoBERTa, and DeBERTa. | Record Person 1's matching baseline and TAPT assignments and results. |
| Dataset exploration | SQuAD 2.0, TechQA, and AdversarialQA have executed exploration notebooks and saved preprocessing artifacts. The full IBM Technote corpus is available locally. | Describe the overlap exclusions and remaining shared document IDs in the paper. [Shared split and audit](../data/processed/TechQA/few_shot/matched-seed42/) |
| TechQA supervised handoff | The corrected notebook was run from the repository root and the notebook folder using temporary output paths. Release text yields 450 valid answerable train spans and 149 valid answerable dev spans. Nine dev answers have text mismatches and two are missing. | Regenerate the corrected local Parquet exports and document the 11 dev exceptions in evaluation. |
| General-domain baseline | Person 1 completed full-data BERT SQuAD 2.0 training. Independent scoring of all 11,873 saved validation predictions reproduced 75.36 EM and 78.24 F1 at the saved threshold. [Upstream BERT results](https://github.com/Deepika2222/Domain-Adaptive-and-Robustness-Aware-Question-Answering-/blob/cd6df282f489705c96b954c1826e97c36f73c0f5/results/baseline/bert/metrics.json) | Collect the matched TechQA baseline and TAPT predictions for the 16-label paper comparison. |
| Domain adaptation | The [official seed-42 DAPT results](TECHQA_EXPERIMENT_RESULTS.md) are complete for BERT, RoBERTa, and DeBERTa v1. All three consumed 1,048,576 training input tokens and their saved checkpoints reproduced the held-out masked-language-model losses. | Collect the comparable baseline and TAPT artifacts for downstream QA comparisons. |
| Limited labels | The approved split has 492 eligible training questions and 60 separate tuning questions. Member 2 verified all 15 runs at 16 labels. | Confirm the reduced paper scope and identify matching 16-label runs from Person 1. |
| Technical robustness | All 15 runs scored 354 clean–perturbed pairs across six categories. | Obtain the paired baseline and TAPT predictions for the same perturbations. |
| Results and paper | The 16-label DAPT results, answerability breakdown, paired uncertainty analysis, and limitations are documented. [TechQA results](TECHQA_EXPERIMENT_RESULTS.md) | Compute the cross-condition comparisons once the matching baseline and TAPT predictions are available. |

## Member 2 handoff

The shortened 16-label comparison is complete. All 15 runs were verified across three models and five seeds, with 310 public Dev questions and 354 robustness pairs per run. Confirm the reduced paper scope with both contributors and align the baseline and TAPT evidence for the matched comparison. The 64-, 128-, and 256-label budgets and the zero-label condition are outside the shortened batch. [Verified Drive summary](https://drive.google.com/drive/folders/1ew_UdqwDoNZm8SfXqQm-p-oWMzYtuAue) · [TechQA results](TECHQA_EXPERIMENT_RESULTS.md) · [Person 2 work status and handoff](PERSON2_WORK_STATUS.md)

The full-data BERT result supersedes the earlier 40-question pilot as the SQuAD reference. Re-scoring the saved effective answers verifies the score at the saved threshold. SQuAD validation and the 16-label TechQA Dev comparison use different data and scoring conventions. [Full baseline cross-check](../results/comparison/techqa/member2-16-label-analysis/partner-baseline/crosscheck.json)

## Shared decisions and next handoffs

1. Use the approved DeBERTa v1 checkpoint and its tokenizer for shared comparisons. The earlier v3 tokenized exports are a separate preprocessing artifact.
2. Keep public TechQA Dev for reporting. Apply the threshold selected on the separate tuning questions and use the release candidate documents at inference.
3. Obtain the matched TechQA baseline and TAPT runs with full predictions under the common settings.
4. Use the verified 16-label DAPT runs for the handoff and retain their checkpoints, predictions, and run provenance.
5. Reconcile completed and excluded cells and pair comparisons by seed and question. Use per-run evidence to report progress and uncertainty.

The release's public dev set and its separate 20-question validation sample are available locally. Official blind test scores require the benchmark evaluation route. Keep reports explicit about which set was evaluated.
