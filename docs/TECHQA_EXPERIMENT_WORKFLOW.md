# TechQA experiment workflow

Run these commands from the repository root using the project virtual environment. Each command that creates an output directory requires a new path. The saved pilot datasets are under `data/processed/TechQA/` and `data/adversarial/TechQA/pilots/`. Pilot metrics and run inventories are under `results/`, with DAPT checkpoints under `models/domain_adaptation/dapt/`. Existing pilot manifests preserve the paths recorded when those runs were first created.

| Workstream | Commands | Reusable code |
| --- | --- | --- |
| DAPT | `scripts.techqa.prepare_dapt_corpus`, `experiments.domain_adaptation.run_dapt` | [src/domain_adaptation](../src/domain_adaptation) |
| Few-shot | `scripts.techqa.create_few_shot_splits`, `experiments.data_scarcity.run_qa` | [src/data_scarcity](../src/data_scarcity) |
| Robustness | `scripts.adversarial.create_techqa_perturbations`, `scripts.adversarial.export_techqa_inference`, `experiments.adversarial.score_robustness`, `experiments.adversarial.compare_robustness` | [src/adversarial](../src/adversarial) and [src/evaluation](../src/evaluation) |

## Shared protocol and baseline handoff

Record the agreed checkpoints and revisions, tuning and evaluation IDs, candidate document policy, zero-label reader policy, MLM budgets, QA settings, and run owners in a copy of the [protocol template](../configs/techqa_experiment_protocol.example.json). The draft inventory covers 270 cells across both members. A budget of 600 is unavailable if the approved training pool contains fewer than 600 eligible questions.

Person 1 owns the remaining baseline and TAPT experiments. For comparable QA scores, use the same agreed reader and use `DOC_IDS` for candidate evidence. The gold `DOCUMENT` field is for supervision and scoring. Document the disposition of the 11 inconsistent dev spans and the train/dev overlap. The corpus leakage checks cover known held-out candidate IDs and exact normalized-text duplicates.

The shared branch has an executed 1% BERT SQuAD run and a saved 40-question evaluation audit. The full-data baseline and full-validation predictions are pending. The audit also found that the tuned score in the saved sample does not reproduce from the exported predictions. Use the [baseline validation report](bert_baseline_validation_report.md) for the scope and caveats. The model config specifies DeBERTa v1, while earlier preprocessing used v3.

## DAPT corpus and few-shot splits

```sh
PY=.venv/bin/python
TECHQA=data/raw/TechQA
PREP=data/processed/TechQA
AD=data/adversarial/TechQA
RESULTS=results

"$PY" -m scripts.techqa.prepare_dapt_corpus --techqa "$TECHQA" \
  --count 32 --held-out 4 --seed 42 --reference-tokenizer bert-base-uncased \
  --output "$PREP/dapt/pilots/corpus-new"

"$PY" -m scripts.techqa.create_few_shot_splits \
  --train "$TECHQA/training_and_dev/training_Q_A.json" \
  --pilot-full-train --seeds 42 43 44 45 46 \
  --output "$PREP/few_shot/pilots/splits-new"

"$PY" -m experiments.data_scarcity.run_qa \
  --protocol configs/techqa_experiment_protocol.example.json \
  --splits "$PREP/few_shot/pilots/splits-new/splits.json" \
  --output "$RESULTS/comparison/techqa/pilots/inventory-new"
```

For official sampling, replace `--pilot-full-train` with `--eligible-ids` and the agreed JSON list of training question IDs. Use `--exclude-questions` and, where needed, `--exclude-documents` to add the frozen tuning or evaluation exclusions to the default dev and public validation exclusions.

For MLM, run `python -m experiments.domain_adaptation.run_dapt --help`. Supply the frozen protocol, corpus directory, model, seed, and a unique run ID. Use `--output-root results/metrics/techqa/dapt` for metrics and logs and `--checkpoint-root models/domain_adaptation/dapt` for weights. For local pilots, pass `--pilot` and use paths under the corresponding pilot directories. Train and validation input token budgets must be positive multiples of sequence length times batch size.

The few-shot dispatcher requires the agreed split hash and an active assignment owned by Member 2. Pass the approved command after `--runner`. It receives an absolute request JSON path containing the training IDs, mode, and checkpoint. The runner writes `predictions.jsonl` and `metrics.json` to the requested run directory. A zero-label cell needs an agreed source QA reader. For example, both DAPT and direct conditions can receive source SQuAD QA fine-tuning before transfer to TechQA. Inventory generation accepts `--results-root` to verify completed artifacts from the same protocol.

## Official BERT DAPT run

The [approved BERT protocol](../configs/techqa_bert_dapt_protocol.json) pins the original pretrained revision, the corpus manifest hash, and the numerical settings. The fixed sample contains 4,096 training and 256 MLM validation Technotes. With sequence length 256 and batch size 2, the run consumes 1,048,576 training input tokens and 32,768 validation tokens. The runner reads the corpus in a deterministic order and stops at those budgets.

The final run directory is `results/metrics/techqa/dapt/bert-dapt-seed42-1048576/`. It includes the run metadata, full corpus document manifest, optimization log, and held-out loss. The local checkpoint is under `models/domain_adaptation/dapt/bert-dapt-seed42-1048576/`. The separate reference loss uses the original pretrained model on the same held-out tokens and masking seed. That comparison measures masked-language-model adaptation. Report downstream QA quality from the separate labelled evaluation.

The [RoBERTa and DeBERTa protocol](../configs/techqa_roberta_deberta_dapt_protocol.json) uses the same corpus and input token budget. Its DeBERTa v1 checkpoint explicitly selects the documented native masked-language head with `legacy=false`. The default legacy head fails to load the original MLM parameters. Use the checkpoint-specific tokenizer in downstream QA so an encoder is never evaluated using another model's tokenized data.

`experiments.domain_adaptation.verify_dapt` reloads the saved checkpoint and recomputes original and adapted loss with the same held-out mask. `experiments.domain_adaptation.collect_dapt_results` combines verified runs with matched corpus and settings. Compare each model's held-out loss before and after adaptation. Use downstream character F1 and EM for comparisons between QA readers.

### Verified seed-42 results

The three official checkpoints completed the agreed budgets. The [run summary](../results/comparison/techqa/dapt/seed42/summary.csv) records model revisions, checkpoint hashes, exact token counts, and duration. The [training curves](../results/plots/techqa/dapt/seed42-learning-curves.png) show the smoothed per-step training losses. The [corpus exposure audit](../results/comparison/techqa/dapt/corpus-usage-seed42.json) records how many documents each tokenizer used before reaching the fixed input-token budget.

The BERT, RoBERTa, and DeBERTa v1 checkpoints were each reloaded and rescored on the same held-out masked tokens as their corresponding original checkpoints. Loss decreased within all three models. The loss values are specific to each tokenizer and do not establish a ranking of downstream QA performance.

## Downstream TechQA reader

The [QA reader](../experiments/data_scarcity/train_techqa_reader.py) accepts a run request from the dispatcher. Once the team approves the QA settings, pass the following as the trailing launcher command:

```sh
--runner .venv/bin/python -m experiments.data_scarcity.train_techqa_reader
```

- The `qa` section of the protocol names the labelled sources, training window and overlap policy, batch sizes, and checkpoint output. Set `tuning_questions` to the agreed held-out set for labelled runs. The draft split uses 60 tuning questions, keeps 512 training questions after overlap handling, and leaves the 600-question cell unavailable. The [window coverage audit](../scripts/techqa/audit_reader_coverage.py) found 492 questions with supervision available for all three reader tokenizers under the proposed 512-token settings. Use the same approved IDs across conditions when comparing models. The split remains a proposal for downstream evaluation.
- The reader fine-tunes on the assigned labelled subset. A training question whose gold span cannot fit any window is listed in `training_coverage.json`. Use one agreed policy across comparable conditions and report both requested and effective label counts.
- For zero labels, pass an agreed source QA checkpoint and `qa.zero_shot_threshold` calibrated on source data. The runner checks that the checkpoint includes a trained QA head and avoids target-label threshold selection.
- At inference, the reader evaluates `DOC_IDS` and chooses a context-only span across candidates. It emits the original character slice, document ID, offsets, and score. The score is the chosen span logit sum minus that window's null score. Higher values indicate stronger evidence for answering.
- The reader writes raw predictions, the applied threshold, token EM/F1, and document-aware character F1. Use [predict_techqa.py](../experiments/adversarial/predict_techqa.py) on the clean and attacked inference exports with the **same saved checkpoint and settings**. Pass the reader's fixed threshold to the paired scorer.
- Local runner checks cover a synthetic fine-tune, an attacked candidate, and a small run using real TechQA records. These checks establish that the inputs and outputs interoperate. They do not support model-quality claims.

### Shared settings and Member 2 handoff

Both contributors should use the same TechQA training IDs, tuning and reporting questions, label budgets, seeds, candidate-document policy, QA training settings, and scoring. Freeze the answerability threshold policy before evaluating the public dev set. Record model-specific tokenizer revisions and any differences in settings or compute. TAPT and DAPT intentionally use different adaptation text.

The [Member 2 protocol for review](../configs/techqa_member2_qa_protocol.ready.json) records the proposed 492-question matched training pool, 60 tuning questions, public Dev reporting, and seeds 42–46. It pins the source model revisions and the exact split, QA inputs, and robustness files by checksum. It maps the DAPT condition to Member 2 and leaves baseline and TAPT assignments to the team.

| Draft cell group | Count | What it needs |
| --- | ---: | --- |
| DAPT with 16, 64, 128, or 256 TechQA labels | 60 | Approve the split and QA settings. The adapted checkpoints are available. |
| DAPT with zero TechQA labels | 15 | Source QA checkpoints trained under the agreed source protocol and a fixed source-calibrated threshold for the TechQA reader's score definition. |
| DAPT with 600 TechQA labels | 15 | Unavailable in the 492-question draft pool. Record these exclusions in the final inventory. |

The [draft inventory](../results/comparison/techqa/pilots/member2-assignment-draft/inventory.csv) is a local generated file. The first full BERT run took about 64 minutes on this laptop for fine-tuning, threshold selection, and clean Dev scoring. At that measured rate, 60 cells would take about 64 hours before robustness inference. Model, label budget, document length, and hardware affect the actual runtime. [Measured BERT run](../results/metrics/techqa/provisional/bert-dapt-qa-16-seed42/metrics.json)

The team-approved settings are saved as `configs/techqa_member2_qa_protocol.json`. The command below shows how to dispatch the first BERT DAPT QA cell on a fresh checkout. When a batch is already processing that cell, follow its `runner.log` in the official run folder. The batch launcher lists pending cells without `--execute`. [Approved protocol](../configs/techqa_member2_qa_protocol.json) · [Official run folder](../results/metrics/techqa/qa/)

```sh
.venv/bin/python -m experiments.data_scarcity.run_qa \
  --protocol configs/techqa_member2_qa_protocol.json \
  --splits data/processed/TechQA/few_shot/matched-seed42/splits.json \
  --output results/metrics/techqa/qa \
  --model bert --condition dapt --seed 42 --budget 16 \
  --run-id official-bert-dapt-qa-16-seed42 --checkpoint models/domain_adaptation/dapt/bert-dapt-seed42-1048576 \
  --runner .venv/bin/python -m experiments.data_scarcity.train_techqa_reader
```

The [shared split archive](../data/processed/TechQA/few_shot/matched-seed42/) stores IDs, seeds, and hashes so both laptops can reproduce the split from the same public TechQA release. Its [document-overlap audit](../data/processed/TechQA/few_shot/matched-seed42/document_overlap_audit.json) also records 3,758 distinct candidate documents and 26 gold document IDs shared between the proposed eligible training pool and public Dev. The split holds out question IDs and screens repeated question text. A document-disjoint split would be a separate evaluation condition. Use `scripts.techqa.restore_shared_qa_split` to reconstruct the tuning questions and split manifest at the local paths recorded in `provenance.json`.

The [batch launcher](../experiments/data_scarcity/run_assigned_dapt_qa.py) previews the next labelled DAPT cells assigned to Member 2. Its `--execute` mode runs the selected cells serially, verifies the clean artifacts, reproduces the fixed-threshold score with the release evaluator, and runs paired robustness scoring. Use `--limit` to bound the batch.

For zero-label runs, `experiments.data_scarcity.calibrate_source_qa` uses the TechQA reader's confidence calculation on the agreed held-out SQuAD questions. It writes a receipt with the threshold and checksums for the reader weights, tokenizer, and source tuning data. Pass the receipt using `--source-calibration` and the approved source protocol using `--source-protocol` when dispatching a zero-label cell. The source protocol records `team_approved`, `qa_protocol_sha256`, and `source_tuning_sha256` so the reader can verify the calibration before scoring TechQA.

A provisional full-dev run can test the complete workflow under a draft protocol. The corresponding output has stage `provisional`. Keep it separate from official results until the team adopts the same protocol.

### Run and resume in Colab

Open the [Colab resume notebook](../notebooks/08_member2_colab_resume.ipynb) with a GPU and the existing `techqa-member2-input.tar.gz` in `My Drive/TechQA-Member2`. It defaults to the short batch of 15 runs at 16 labels, with three models and five seeds each. It restores the saved results, dispatches any unfinished 16-label runs, and stops after verifying that comparison. The team should agree on the reduced scope before using it for the paper. Set `LABEL_BUDGET = None` to resume the full labelled matrix and `RUN_ZERO_LABEL = True` to continue to the zero-label assignments after verifying all 60 labelled runs.

Click the running cell's Stop button once and wait for **Paused safely** before disconnecting. Prediction rows are written to Drive after each question or robustness variant. Training saves the model and optimizer at epoch boundaries, periodically during the epoch, and when a pause is requested. In a new runtime, run the notebook again to restore the saved state. A sudden runtime termination can require repeating the active prediction or the training steps since the last checkpoint. Full source validation may also repeat if interrupted mid-pass.

The notebook writes ongoing state under `My Drive/TechQA-Member2/results/run-state`. It keeps the input archive and completed progress archive compatible with the previous notebook. Final weights are retained in Drive and can require tens of gigabytes across the full matrix.

### Reproduce the completed 16-label handoff

The [saved prediction archive](https://drive.google.com/file/d/1d1vPpgs3T2Y__gUeFZ2QNasbbiqIWeep/view) contains the 15 complete run folders. Extract it into a separate local directory and set `RUNS` to its `results/metrics/techqa/qa` subdirectory. Set `REPORT` to a new local output directory. The first command verifies the output receipts and rewrites the three summary files. The second computes answer coverage, scores by answerability, and paired seed and question uncertainty.

```sh
PROTOCOL=configs/techqa_member2_qa_protocol.json
.venv/bin/python -m experiments.data_scarcity.summarize_dapt_qa \
  --protocol "$PROTOCOL" --runs "$RUNS" --budget 16 --require-complete \
  --output "$REPORT/recomputed"
.venv/bin/python -m experiments.data_scarcity.analyze_member2_qa \
  --protocol "$PROTOCOL" --runs "$RUNS" --verified-summary "$REPORT/recomputed/summary.json" \
  --output "$REPORT/analysis"
```

## Technical robustness

```sh
"$PY" -m scripts.adversarial.create_techqa_perturbations \
  --questions "$TECHQA/training_and_dev/dev_Q_A.json" \
  --documents "$TECHQA/training_and_dev/training_dev_technotes.json" \
  --aliases configs/techqa_perturbation_aliases.example.json \
  --paraphrases "$AD/pilot_paraphrases.json" --output "$AD/pilots/attacks-new"

"$PY" -m scripts.adversarial.export_techqa_inference \
  --questions "$TECHQA/training_and_dev/dev_Q_A.json" \
  --patches "$AD/pilots/attacks-new/patches.jsonl" \
  --review "$AD/pilot_review.jsonl" --output "$AD/pilots/inference-new"
```

The exports include question text and candidate IDs. The [window-equivalence audit](../scripts/adversarial/audit_tokenization_equivalence.py) can identify variants whose entire reader input and character offsets are unchanged by tokenization. The inference runner can reuse their exact clean outputs with a verified checkpoint receipt and matching protocol and source hashes. Report the identical-input count to distinguish preprocessing invariance from changes the model actually saw. Apply any append operation when assembling that candidate's text, then feed all candidates through the same reader. Pending or rejected changes are excluded. The validation report lists source annotation issues. The pilot review contains examples of both approved and rejected edits. [Reviewed paraphrases](../data/adversarial/TechQA/reviewed_paraphrases.json) and [review decisions](../data/adversarial/TechQA/reviewed_variants.jsonl) provide a larger candidate set. Counts vary by attack, so report the size of each set. For the diagnostic-code extension, add `--extended-error-codes` when generating the patches and combine the two disjoint review files, [reviewed variants](../data/adversarial/TechQA/reviewed_variants.jsonl) and [message-code reviews](../data/adversarial/TechQA/reviewed_message_codes.jsonl), for the export. The candidate set contains nine error-code items and three version-swap items. Treat each small category separately when interpreting effects.

On a fresh checkout, rebuild the review protocol's 354-variant export from the local TechQA release and saved review decisions. The following produces byte-identical patches, reviews, and inference inputs when the source files match the protocol checksums. The output directories are local generated artifacts.

```sh
reviewed="$AD/pilots/reviewed-message-codes"
"$PY" -m scripts.adversarial.create_techqa_perturbations \
  --questions "$TECHQA/training_and_dev/dev_Q_A.json" \
  --documents "$TECHQA/training_and_dev/training_dev_technotes.json" \
  --aliases configs/techqa_perturbation_aliases.example.json \
  --paraphrases "$AD/reviewed_paraphrases.json" \
  --extended-error-codes --output "$reviewed" &&
cat "$AD/reviewed_variants.jsonl" "$AD/reviewed_message_codes.jsonl" > "$reviewed/combined_review.jsonl" &&
"$PY" -m scripts.adversarial.export_techqa_inference \
  --questions "$TECHQA/training_and_dev/dev_Q_A.json" \
  --patches "$reviewed/patches.jsonl" --review "$reviewed/combined_review.jsonl" \
  --output "$AD/pilots/reviewed-message-codes-inference"
```

Run `python -m experiments.adversarial.score_robustness --help` for scoring arguments. Clean predictions contain one row per evaluated question. Attacked predictions contain one row per accepted question and attack pair. Each JSONL prediction carries `question_id`, `answer`, `doc_id`, `start_offset`, `end_offset`, and `score`. Attacked rows also carry `attack`. Supply the best span and confidence before applying the fixed tuning-set threshold. A blank answer indicates an unavailable span.

The scorer computes strict whitespace-token EM/F1, document-aware character overlap F1, answerability accuracy, risk–coverage, and paired answer and decision flips. Each attack is compared against the same questions in the clean predictions. Use the official evaluator for benchmark submissions. Save metrics under `results/metrics/techqa/`. Run `python -m experiments.adversarial.compare_robustness --help` for matched-seed bootstrap intervals and a paired seed sign-flip test, and save comparisons under `results/comparison/techqa/`.

Pilot manifests, attack reviews, and fixture scores validate the tools. Official comparative results require the agreed protocol, shared baseline and TAPT artifacts, and verified model predictions.

## How the inputs and outputs connect

```mermaid
flowchart TD
    RAW[IBM TechQA release]
    RAW --> AUDIT[Labelled handoff and span validation]
    RAW --> CORPUS[Technote selection and held-out exclusions]
    AUDIT --> SPLITS[Nested labelled split manifests]
    CORPUS --> DAPT[DAPT checkpoint]
    DAPT --> QA[Shared downstream QA reader]
    SPLITS --> QA
    BASE[Baseline and TAPT checkpoints] --> QA
    AUDIT --> ATTACKS[Reviewed clean and perturbed inputs]
    QA --> PRED[Question-level predictions]
    ATTACKS --> PRED
    PRED --> SCORE[Paired robustness scores]
    SCORE --> COMPARE[Seed-level and question-level comparisons]
```

| Artifact | How to use it |
| --- | --- |
| [TechQA handoff metadata](../data/processed/TechQA/step15_metadata.json) | The original release text matches 450 training and 149 dev answer spans exactly. Keep the 150 unanswerable rows per split distinct from annotated spans with issues. Step 15 attaches gold document text for supervision. The candidate list in `DOC_IDS` is the input at inference time. |
| `corpus.json` and `documents.jsonl` | The corpus manifest records the release hash, exclusions, split sizes, and reference tokenizer counts. The record manifest lists selected document IDs, normalized-text hashes, membership, and token counts. Train and MLM validation documents are disjoint after exact normalized-text deduplication. |
| `splits.json` | For each seed, smaller labelled subsets are prefixes of larger ones, with answerability balanced by a rounded quota. A budget counts questions before sliding-window expansion. An unavailable budget has a reason and an empty ID list. Zero has an empty ID list and a ready status. |
| `request.json`, `runner.log`, and `execution.json` | The dispatcher passes the run request to the shared reader as its final argument. It records the runner's exit status, missing artifacts, duration, and hashes for produced artifacts. The inventory's verified status means the artifacts passed these checks. Benchmark correctness depends on the shared reader and scorer. |
| `patches.jsonl`, `review_template.jsonl`, and `inputs.json` | A patch records its question ID, attack, proposed edit, and review status. Review the proposals against the original evidence, then export only accepted variants. The export summary records accepted counts and source hashes. |
| `robustness.json`, `robustness.csv`, and `paired_scores.jsonl` | The JSON includes input hashes, coverage, and results by attack. The CSV is a summary for comparison. The per-question file is the input for matched-seed statistics. |

### What to agree before training

- **Dataset policy.** Define the eligible training IDs, the tuning questions used to choose thresholds and checkpoints, and the fixed reporting set. Document the policy for repeated train/dev pairs and invalid source annotations. The 600-question full-train pilot is for pipeline verification. It does not settle the official split.
- **Adaptation.** Direct QA fine-tuning, TAPT on task-related text, and DAPT on the broader technical corpus are separate conditions. Use matching downstream settings and record any differences. The configured DAPT input token budget includes special tokens and differs from the corpus's reference token count.
- **Comparison.** The draft matrix has 3 models, 3 conditions, 6 labelled budgets, and 5 seeds. A cell is a single model, condition, budget, and seed. Assign cells to the appropriate owner and record exclusions before interpreting results. The agreed protocol and split hashes must match for inventory reconciliation.
- **Threshold and metrics.** Fit the answerability threshold on tuning data. Keep it fixed for the corresponding clean and attacked reporting runs. Benchmark scoring and the local strict token metrics serve different purposes. Label both in tables when reporting them.

### Reader output and validation

Each prediction uses a half-open character interval `[start_offset, end_offset)` in the exact candidate text supplied to the reader. A nonempty answer should equal that raw slice. For attacks that append a distractor, the interval still starts at character zero of the original document. The original evidence and its offsets are preserved. Scores should have a consistent direction so a higher value means greater confidence that the candidate answers the question.

```json
{"question_id":"example-1","doc_id":"techdoc-42","start_offset":15,"end_offset":23,"answer":"fix pack","score":0.87}
```

Attacked rows additionally carry `attack`, such as `"version_swap"`. For an unavailable span, emit an empty answer with a finite score. Supply `--documents` to the robustness scorer to confirm that the predicted text exactly matches the original or appended candidate. Without that option, the scorer still checks candidate membership and interval ordering. The analysis fixtures verify scoring behavior independently of model quality.

To reproduce the local scoring check from this checkout's saved pilot artifacts, run:

```sh
"$PY" -m experiments.adversarial.score_robustness \
  --questions "$TECHQA/training_and_dev/dev_Q_A.json" \
  --documents "$TECHQA/training_and_dev/training_dev_technotes.json" \
  --patches "$AD/pilots/attacks-pilot-v3/patches.jsonl" \
  --review "$AD/pilot_review.jsonl" \
  --clean "$RESULTS/predictions/techqa/pilots/fixture-clean.jsonl" \
  --attacked "$RESULTS/predictions/techqa/pilots/fixture-attacked.jsonl" \
  --threshold 0.5 --output "$RESULTS/metrics/techqa/pilots/fixture-check-new"
```

These local artifacts are generated and ignored by Git. On a fresh checkout, the preparation commands above and the regression tests work without the prior pilot outputs. Dataset-dependent commands require the [IBM release files](../data/README.md).

### How to interpret robustness reports

- **Score drop** is the clean score minus the attacked score on the same questions. Positive values indicate degradation. Results are on a 0–1 scale. For example, a drop of 0.12 is 12 percentage points.
- **Decision flip** means the system changed between answering and abstaining. **Answer flip** means the normalized answer changed when the system answered both inputs. Both rates divide by all matched questions for the attack.
- **Risk–coverage** varies the confidence threshold on clean predictions. Coverage is the fraction of questions answered. Risk is the mean of one minus token F1 on the answered questions.
- **Paired uncertainty** compares the same seeds and the same questions across conditions. The seed interval reflects training-run variation. The question interval reflects variation across evaluation questions at the observed seeds. With five paired seeds, the smallest attainable two-sided exact sign-flip p-value is 0.0625. Report the effect size and the interval alongside the p-value.

## Checks and troubleshooting

Run `.venv/bin/python -m unittest discover -s tests -v` from the repository root. The tests cover nested sampling with an unavailable budget, strict span validation against an appended document, and recording a failed reader launch.

| Symptom | Check |
| --- | --- |
| TechQA files cannot be found | Confirm the archive is extracted under `data/raw/TechQA/`. Step 15 needs `training_dev_technotes.json` and the two processed input tables. |
| MLM checkpoint download stalls | Fetch the agreed pinned checkpoint through your team's available connection or supply it from an accessible local cache. A model-architecture smoke test can proceed with small local weights. |
| Corpus budget exceeds available tokens | Inspect the exact token counts for each model and the validation sample size. Use a larger approved sample or a smaller agreed budget. |
| The dispatcher refuses a run | Check the protocol approval, split hash, and assignment owner. Check `runner.log` and `execution.json` after a launch failure. |
| Attacked prediction IDs fail validation | Match the prediction keys to the approved inference export, including both question ID and attack. Check for extra, missing, or duplicate rows. |
| A predicted span is rejected | Use the exact candidate text and half-open character offsets. Review token-to-character conversion and any trimming or whitespace normalization. |
| A command reports that the output exists | Pick a new run ID or output directory. Use the existing output's metadata for comparisons and provenance. |
