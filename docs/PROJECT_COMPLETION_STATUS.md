# Project Completion Status & Roadmap

**Last repository audit:** 31 December 2026  
**Branch:** `main`  
**Scope:** Status inferred from committed repository artifacts. Files that exist only on a teammate's laptop are not counted as reproducible repository evidence.

## Executive status

The project has completed its research framing and substantial dataset preparation. It is **not yet at a reproducible full-results stage**. The current repository contains tokenized TechQA datasets, a SQuAD 2.0 BERT training script, and a sample evaluation audit. It does not contain committed DAPT implementation/results, a complete TechQA QA runner, or an end-to-end technical robustness pipeline.

| Work package | Current evidence | Status |
|---|---|---|
| Research design and literature | Research direction, questions, objectives, gap, and methodology documents | Documented |
| Dataset acquisition and audit | Dataset audit/analysis documents and validation scripts | Largely complete; known TechQA caveats remain |
| Preprocessing/tokenization | Processed TechQA tables and model-specific tokenized parquet files; SQuAD/AdversarialQA processed exports | Implemented artifacts present; rerun/reproducibility checks still needed |
| SQuAD BERT baseline | Training script and 40-question sample audit | Partial; full validation predictions and trustworthy full EM/F1 not present |
| RoBERTa/DeBERTa baselines | Model names in config; no verified full-run artifacts found in this repository snapshot | Pending |
| DAPT | DAPT directories are placeholders; no official run artifacts found in GitHub tree | Not verifiable / not committed |
| TAPT | No verified TAPT run artifacts found in this repository snapshot | Pending / owned by Person 1 |
| TechQA data scarcity QA runs | Sampling artifacts exist for AdversarialQA, but no shared official TechQA split inventory or QA-run matrix found | Pending |
| Technical robustness | AdversarialQA inspection scripts exist; no committed TechQA perturbation/scoring pipeline found | Pending |
| Comparative synthesis and paper | Research documents exist; no complete result tables or analysis | Pending |

## SQuAD baseline audit warning

The tracked BERT evaluation audit covers 40 stratified questions out of 11,873 validation questions. It reports:
- 40/11,873 prediction coverage;
- recomputed threshold-zero EM/F1 of 50.0/50.0 on that 40-question sample;
- the stored tuned-threshold aggregate does not reproduce from the exported raw predictions;
- full-validation predictions and a full-data checkpoint are absent from that audit.

These are diagnostic sample statistics only. They must not be presented as the full SQuAD baseline or as final research findings.

## TechQA data caveats

The repository contains original and processed TechQA data, tokenized features for BERT/RoBERTa/DeBERTa, span reports, and metadata. Earlier audit material records unresolved development-set answer-span mismatches and train/dev question-document overlap. Before using TechQA for final reporting, document:
1. which exact context text and offsets define each gold span;
2. how unmatched dev answers are treated;
3. how train/dev overlapping question-document pairs are handled;
4. which candidate documents are available at inference for both answerable and unanswerable questions;
5. how tuning and final reporting questions are separated.

The reporting set must not be used for checkpoint selection or no-answer threshold tuning.

## Person ownership

See [Person 2 work status and handoff](PERSON2_WORK_STATUS.md) for the detailed DAPT, few-shot, QA, and robustness checklist. Person 2 owns DAPT, assigned DAPT-based TechQA fine-tuning, few-shot sampling, robustness generation/scoring, and handoff. Person 1 owns baseline and TAPT experiments. Both must use the same frozen TechQA protocol for comparisons.

## Critical path

1. Recover/register any DAPT checkpoints and logs already trained but absent from this GitHub snapshot.
2. Fix and freeze the TechQA inference context policy and overlap/offset handling.
3. Freeze exact training/tuning/reporting IDs, budgets, seeds, and common QA settings.
4. Complete one reliable full SQuAD baseline and the three-model baselines under the agreed evaluator.
5. Run direct, TAPT, and DAPT QA conditions using the same split manifests and scoring policy.
6. Run paired clean/perturbed evaluation and uncertainty analysis.
7. Produce comparative tables, figures, and paper-ready methods/results.

**Do not use the former ~32% completion estimate as a current progress measure.** It was written before the current preprocessing artifacts and audits. Recalculate progress only after assigning explicit, evidence-backed weights to deliverables.
