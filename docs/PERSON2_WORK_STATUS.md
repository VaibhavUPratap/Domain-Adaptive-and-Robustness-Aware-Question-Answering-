# Person 2 Work Status and Handoff

**Repository checked:** `main`

**Status basis:** committed experiment code and protocols, with local and Colab outputs identified separately.

## Scope and ownership

Person 2 owns:
1. Domain-adaptive pretraining (DAPT) on the approved technical-document corpus.
2. Few-shot sampling and assigned downstream QA runs from DAPT checkpoints.
3. Technical robustness perturbation generation, validation, and paired scoring.
4. A reproducible results handoff to Person 1.

Person 1 owns baseline QA experiments and task-adaptive pretraining (TAPT). This document does not assign Person 1's work to Person 2.

## Available evidence

| Item | Evidence in committed repository | Status |
|---|---|---|
| Research direction and datasets | `docs/final_research_direction.md`, dataset audit documents, dataset scripts | Documented |
| TechQA processed tables | `data/processed/TechQA/` contains train/dev tables, span reports, tokenized BERT/RoBERTa/DeBERTa tables, and metadata | Present; must preserve the audit caveats |
| Few-shot data | `data/processed/adversarial_qa/few_shot/` contains 1%, 5%, and 10% parquet files | The approved TechQA split and five-seed manifests are also tracked under `data/processed/TechQA/few_shot/matched-seed42/` |
| DAPT implementation | `src/domain_adaptation/`, `experiments/domain_adaptation/`, and the approved DAPT configs | Implemented |
| Official DAPT run artifacts | Reported in [TechQA results](TECHQA_EXPERIMENT_RESULTS.md) with the local evidence paths | Three seed-42 runs completed locally |
| TechQA QA experiment runner | Approved protocol, split manifests, QA runner, and resumable Colab notebook | All 15 runs at 16 labels completed across three models and five seeds |
| Robustness pipeline | Reviewed edits, perturbation builder, inference runner, and paired scorer | 354 paired variants scored and verified for each of the 15 runs |
| SQuAD BERT baseline | `src/training/train_bert_squad2.py` exists; saved baseline audits cover a 40-question sample | Partial; not a full scored baseline |

## Important reproducibility warning

The file `results/baseline/bert/evaluation_audit.json` records only 40 predictions out of 11,873 SQuAD 2.0 validation questions. It also records that the saved tuned-threshold aggregate does not reproduce from the exported predictions. Do not report the tuned 52.5 EM/F1 as a verified result. The recomputed threshold-zero score on that 40-question sample is 50.0 EM and 50.0 F1; this is a diagnostic sample only, not a benchmark result.

The verified BERT QA result is stored locally. The notebook verified the RoBERTa QA result in the Colab Drive workspace. Keep experiment outputs and checkpoints with their protocol and execution receipts when handing them off. [Project completion status](PROJECT_COMPLETION_STATUS.md)

## Shared protocol: required before official TechQA comparisons

Both people must use the same:
- frozen training/tuning/reporting question IDs and overlap policy;
- available label budgets and nested sampling rule;
- random seeds and split-generation code;
- candidate-document/context policy (never silently use the gold document at inference);
- maximum sequence length, stride, QA optimization settings, threshold-selection policy, decoding, and EM/F1 scorer;
- perturbation IDs for paired clean-versus-perturbed comparisons.

Each architecture must use its own compatible tokenizer and checkpoint. DAPT and TAPT intentionally use different unlabelled adaptation corpora.

Do not assume a proposed pool size, tuning count, five-seed plan, or budget is approved merely because it appeared in a discussion. Store the final values and IDs in a versioned protocol file and record its hash in every run manifest.

### Budget caveats

- A 600-example budget cannot be run when the eligible common training pool is smaller than 600.
- A zero-label condition requires a defined source-trained QA reader and a threshold calibrated without TechQA reporting data. If those artifacts are absent, mark zero-label cells blocked; do not substitute a random or untrained QA head.
- If a five-seed design is used, report per-seed results and uncertainty. With only five paired seeds, avoid overstating conventional two-sided significance.

## Person 2 execution order

### P2.1 — Recover and register DAPT evidence
1. Confirm whether the previously described seed-42 DAPT checkpoints and logs exist on the local laptop or external storage.
2. For each model, capture the exact base model revision, tokenizer revision, corpus manifest/hash, train/validation token counts, masking settings, seed, training log, held-out MLM loss before/after, and checkpoint file hashes.
3. Commit the source code, run config, metrics JSON/CSV, and a small checkpoint manifest to the repository. Keep large weights in agreed storage and provide stable retrieval instructions.
4. If the claimed run cannot be recovered, rerun it from the approved configuration; do not recreate or hand-enter the old metric values.

### P2.2 — Freeze the TechQA protocol
1. Reconcile the original-text span audit and the remaining dev mismatches.
2. Decide how the 17 train/dev question-document overlaps are handled.
3. Define the inference context policy for answerable and unanswerable questions.
4. Freeze question IDs, tuning set, reporting set, budgets, seeds, and QA training/decoding/threshold settings.
5. Do not use public reporting dev data for checkpoint selection or threshold tuning.

### P2.3 — Downstream QA fine-tuning
1. Use the common QA reader and split generator agreed by both people.
2. Run only Person 2's DAPT condition and assigned cells.
3. For each model/budget/seed, save a run manifest, checkpoint, training log, one decoded prediction per question, null scores, and EM/F1.
4. Block unavailable budgets and zero-label cells explicitly instead of silently changing them.

### P2.4 — Robustness
1. Generate technical perturbations from the frozen reporting questions.
2. Validate that the gold answer remains recoverable and that edits do not change the question's meaning or create ambiguous alternatives.
3. Save accepted and rejected perturbations with reason codes.
4. Run the same checkpoint on paired clean and perturbed examples.
5. Report clean score, perturbed score, absolute/relative drop, answer-flip rate, abstention-flip rate, and uncertainty using paired question IDs.

### P2.5 — Results handoff
Deliver:
- protocol file and hash;
- split manifests and corpus manifests;
- DAPT model manifests and training logs;
- QA checkpoints and per-question predictions;
- clean/perturbed paired predictions and perturbation audit;
- metrics by model, condition, budget, and seed;
- a concise interpretation that distinguishes MLM loss from downstream QA quality.

## Next handoff

Use the verified 16-label tables as Member 2's handoff. Confirm the reduced scope together and obtain Person 1's matching baseline and TAPT predictions before writing a paired comparison. Report the 16-label condition explicitly and describe the larger budgets and zero-label conditions as outside this batch. [Repository summary files](../results/comparison/techqa/member2-16-label-final/) · [TechQA results](TECHQA_EXPERIMENT_RESULTS.md)
